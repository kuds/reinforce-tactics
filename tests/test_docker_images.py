"""The Docker images' CI workflow and the tournament image's install layers, read as text.

.github/workflows/docker.yml builds both images and runs a smoke command in
each, but only for pushes and pull requests that touch its path filters. The
filters used to name only the Dockerfiles and the dependency lists, so a
change to the code the smoke steps run (the Vertex wrapper, train_bootstrap.py,
configs/ppo/, the package) never ran the workflow (review reportinfra-4).
"""

import re
import shlex
import tomllib
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "docker.yml"
TRAINING_DOCKERFILE = REPO_ROOT / "Dockerfile"
TOURNAMENT_DOCKERFILE = REPO_ROOT / "docker" / "tournament" / "Dockerfile"


def _filters() -> dict[str, list[str]]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = workflow[True]  # YAML 1.1 reads the bare key `on` as True
    return {event: list(triggers[event]["paths"]) for event in ("push", "pull_request")}


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """GitHub's path-filter glob: ``**`` crosses directories, ``*`` does not."""
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def _triggers(paths: list[str], changed: str) -> bool:
    return any(_glob_regex(p).match(changed) for p in paths)


def _smoke_files() -> set[str]:
    """Repo files the workflow's run steps and the training image's ENTRYPOINT name."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    commands = [step.get("run", "") for job in workflow["jobs"].values() for step in job["steps"]]
    entrypoint = re.search(r"^ENTRYPOINT (\[.*\])$", TRAINING_DOCKERFILE.read_text(encoding="utf-8"), re.M)
    assert entrypoint is not None
    commands.append(" ".join(yaml.safe_load(entrypoint.group(1))))
    found = set()
    for command in commands:
        for token in shlex.split(command):
            if (REPO_ROOT / token).is_file():
                found.add(token)
    return found


def test_the_smoke_steps_name_the_files_this_test_checks():
    assert {
        "scripts/cloud/vertex_train.py",
        "scripts/train/train_bootstrap.py",
        "configs/ppo/bootstrap.yaml",
    } <= _smoke_files()


@pytest.mark.parametrize("event", ["push", "pull_request"])
def test_a_change_to_what_the_images_run_triggers_the_workflow(event):
    paths = _filters()[event]
    changed = [
        *sorted(_smoke_files()),
        "reinforcetactics/rl/bootstrap.py",
        "scripts/cloud/submit_vertex_job.sh",
        "configs/ppo/maskable_ppo.yaml",  # the training image's CMD
        "maps/1v1/starter.csv",  # read by train_bootstrap.py --check-only
        "docker/tournament/run_tournament.py",
        "Dockerfile",
        "pyproject.toml",
        "requirements.txt",
        ".dockerignore",
        ".github/workflows/docker.yml",
    ]
    missed = [path for path in changed if not _triggers(paths, path)]
    assert not missed, f"{event} path filters miss {missed}"


@pytest.mark.parametrize("event", ["push", "pull_request"])
def test_docs_notebooks_and_tests_alone_do_not_trigger_it(event):
    paths = _filters()[event]
    for changed in ("docs/vertex_training.md", "notebooks/ppo_bootstrap.ipynb", "tests/test_bootstrap.py", "README.md"):
        assert not _triggers(paths, changed), changed


def test_it_can_still_be_run_by_hand():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert "workflow_dispatch" in workflow[True]


def _requirement_name(spec: str) -> str:
    name = re.match(r"[A-Za-z0-9._-]+", spec.strip().strip("\"'"))
    assert name is not None, spec
    return re.sub(r"[-_.]+", "-", name.group(0)).lower()


def test_the_tournament_image_preinstalls_every_core_dependency():
    # Its comment says the layers before `COPY . .` already satisfy the
    # package's requirements, so the post-COPY `pip install -e .` downloads
    # nothing and a source-only change keeps the dependency layers cached.
    # matplotlib became a core dependency and was missing from them.
    text = TOURNAMENT_DOCKERFILE.read_text(encoding="utf-8")
    before_copy = text.split("\nCOPY . .", 1)[0]
    joined = re.sub(r"\\\n", " ", before_copy)
    installed = set()
    for line in joined.splitlines():
        if line.startswith("RUN "):
            for command in line[4:].split("&&"):
                words = shlex.split(command)
                if words[:2] == ["pip3", "install"]:
                    installed |= {_requirement_name(w) for w in words[2:] if not w.startswith("-") and "://" not in w}
    core = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    missing = sorted({_requirement_name(spec) for spec in core} - installed)
    assert not missing, f"not pre-installed before COPY: {missing}"
