"""Guards on the packaging metadata.

``requirements.txt`` (used by CI and both Dockerfiles) and the
``[project]`` table in ``pyproject.toml`` (used by anyone doing
``pip install reinforcetactics[...]``) list the same dependencies in two
places, so they drift silently. They did: ``imageio`` and
``imageio-ffmpeg`` were in requirements.txt but in no extra, so an
installed-from-metadata copy of the package could not export replay
videos even though CI could.
"""

import re
import tomllib
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = REPO_ROOT / "requirements.txt"
PYPROJECT = REPO_ROOT / "pyproject.toml"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
PRE_COMMIT_CONFIG = REPO_ROOT / ".pre-commit-config.yaml"


def _normalize(name: str) -> str:
    """PEP 503 normalization, so Pillow == pillow and imageio-ffmpeg == imageio_ffmpeg."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_names(lines: list[str]) -> set[str]:
    """Distribution names from requirement lines, ignoring markers/versions."""
    names = set()
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        # Strip extras, version specifiers and environment markers.
        name = re.split(r"[\[<>=!~;\s]", line, maxsplit=1)[0]
        if name:
            names.add(_normalize(name))
    return names


@pytest.fixture(scope="module")
def pyproject() -> dict:
    with PYPROJECT.open("rb") as handle:
        return tomllib.load(handle)


@pytest.fixture(scope="module")
def declared_packages(pyproject) -> set[str]:
    """Every distribution named by [project].dependencies or an extra."""
    project = pyproject["project"]
    names = _requirement_names(project.get("dependencies", []))
    for extra, requirements in project.get("optional-dependencies", {}).items():
        # The "all" extra just re-exports the others (reinforcetactics[gui] etc.).
        if extra == "all":
            continue
        names |= _requirement_names(requirements)
    return names


def test_requirements_are_declared_in_pyproject(declared_packages):
    """Anything CI and Docker install must also be installable from metadata."""
    required = _requirement_names(REQUIREMENTS.read_text(encoding="utf-8").splitlines())
    missing = sorted(required - declared_packages)
    assert not missing, (
        f"in requirements.txt but in no pyproject dependency or extra: {missing}. "
        "Add them to [project].dependencies or the matching extra so "
        "`pip install reinforcetactics[...]` gets the same set."
    )


def test_core_dependencies_are_a_subset_of_requirements(pyproject):
    """The runtime core must be installable from requirements.txt alone."""
    core = _requirement_names(pyproject["project"]["dependencies"])
    required = _requirement_names(REQUIREMENTS.read_text(encoding="utf-8").splitlines())
    missing = sorted(core - required)
    assert not missing, f"[project].dependencies not covered by requirements.txt: {missing}"


def test_all_extra_references_every_other_extra(pyproject):
    """`[all]` is the documented one-shot install; keep it complete."""
    extras = pyproject["project"]["optional-dependencies"]
    assert "all" in extras, "the README documents an [all] extra"

    referenced = {name.split("[", 1)[1].rstrip("]") for name in extras["all"] if "[" in name}
    expected = set(extras) - {"all"}
    assert referenced == expected, f"[all] should reference exactly {sorted(expected)}, got {sorted(referenced)}"


@pytest.mark.parametrize("tool", ["ruff", "mypy"])
def test_the_dev_extra_holds_the_only_pin_of_each_linter(pyproject, tool):
    """CI and the pre-commit hooks run the ruff and mypy the [dev] extra pins, and no other.

    ruff was pinned three times: here, in the workflow's own ``pip install`` and
    as ruff-pre-commit's ``rev:``. Each moved separately (Dependabot's pip
    updates reach only this file), so a bump left the linter CI ran and the
    one the hook ran apart. mypy was unpinned, and a new release broke CI.
    """
    project = pyproject["project"]
    pins = [dep for dep in project["optional-dependencies"]["dev"] if _requirement_names([dep]) == {tool}]
    assert len(pins) == 1 and re.fullmatch(rf"{tool}==\d+(\.\d+)+", pins[0]), f"[dev] should pin {tool} exactly: {pins}"
    elsewhere = [project["dependencies"], REQUIREMENTS.read_text(encoding="utf-8").splitlines()]
    elsewhere += [deps for extra, deps in project["optional-dependencies"].items() if extra != "dev"]
    assert not any(tool in _requirement_names(deps) for deps in elsewhere), f"{tool} is listed outside [dev]"
    for workflow in sorted(WORKFLOWS.glob("*.y*ml")):
        own_install = rf"pip3? install[^\n]*\b{tool}\b|\b{tool}\s*[=<>~!]="
        assert not re.search(own_install, workflow.read_text(encoding="utf-8")), f"{workflow.name} installs {tool} itself"
    ci = yaml.safe_load((WORKFLOWS / "python-package.yml").read_text(encoding="utf-8"))
    runs = [step.get("run", "") for job in ci["jobs"].values() for step in job["steps"]]
    assert any(re.search(r"""pip install -e ["']?\.\[dev\]""", run) for run in runs), "CI must install the [dev] extra"
    config = yaml.safe_load(PRE_COMMIT_CONFIG.read_text(encoding="utf-8"))
    remote = [repo["repo"] for repo in config["repos"] if repo["repo"] != "local" and tool in repo["repo"]]
    assert not remote, f"{remote} pins {tool} with its rev; run it from the environment (repo: local)"
    hooks = [hook for repo in config["repos"] if repo["repo"] == "local" for hook in repo["hooks"]]
    mine = [hook for hook in hooks if hook["entry"].split()[0] == tool]
    assert mine and all(hook["language"] == "system" for hook in mine), mine
