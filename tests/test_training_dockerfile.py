"""The training image's Dockerfile, read as text (no Docker daemon in the test suite).

The image did not build: ``pip3 install --upgrade pip setuptools`` ran against
Ubuntu 24.04's Debian-packaged pip, which has no RECORD file and cannot be
uninstalled ("Cannot uninstall pip 24.0, RECORD file not found. Hint: The
package was installed by debian."). Everything is now installed into a
virtual environment. .github/workflows/docker.yml builds the image for real
when the Dockerfile or the dependency files change; these checks keep the
rule visible on every run.
"""

import importlib.util
import json
import re
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# What an image run with no command, and a job submitted with none, trains: the
# starter curriculum (one stage, at most 500k steps, 1M with its retry). It
# used to be `main.py --mode train`, the removed legacy trainer: unmasked PPO
# with no seed, no run directory and no checkpoint on the SIGTERM the
# entrypoint forwards.
DEFAULT_COMMAND = ["python3", "scripts/train/train_bootstrap.py", "--config", "configs/ppo/maskable_ppo.yaml"]


def _load(relative: str, monkeypatch):
    monkeypatch.setattr(sys, "path", [*sys.path])  # both scripts prepend the repo root at import
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")  # train_bootstrap setdefaults these two at import
    monkeypatch.setenv("MPLBACKEND", "Agg")
    path = REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(f"{path.stem}_for_dockerfile_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _instructions(text: str) -> list[tuple[str, str]]:
    """``(INSTRUCTION, arguments)`` per Dockerfile instruction, continuation lines joined, comments dropped."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    joined = re.sub(r"\\\n", " ", "\n".join(lines))
    found = []
    for line in joined.splitlines():
        if line.strip():
            keyword, _, rest = line.strip().partition(" ")
            found.append((keyword.upper(), " ".join(rest.split())))
    return found


def test_pip_installs_go_into_a_virtual_environment():
    instructions = _instructions((REPO_ROOT / "Dockerfile").read_text(encoding="utf-8"))
    base = next(args for keyword, args in instructions if keyword == "FROM")
    assert "ubuntu" in base, "the rule below is about Ubuntu's Debian-packaged pip; revisit it for another base"
    runs = [args for keyword, args in instructions if keyword == "RUN"]
    venv = next((i for i, args in enumerate(runs) if re.search(r"python3 -m venv (\S+)", args)), None)
    assert venv is not None, "no `python3 -m venv`: pip would upgrade the Debian-installed pip and fail"
    venv_dir = re.search(r"python3 -m venv (\S+)", runs[venv]).group(1)  # type: ignore[union-attr]
    first_pip = next(i for i, args in enumerate(runs) if re.search(r"\bpip3? install\b", args))
    assert venv < first_pip, "the virtual environment must exist before the first pip install"
    assert any("python3-venv" in args for args in runs[:venv]), "Ubuntu needs python3-venv for `python3 -m venv`"
    env = " ".join(args for keyword, args in instructions if keyword == "ENV")
    assert re.search(rf"PATH=\"?{re.escape(venv_dir)}/bin:", env), "the venv's bin must come first on PATH"
    # The system-Python escape hatch is what let the failing upgrade be attempted.
    assert "PIP_BREAK_SYSTEM_PACKAGES" not in env and "--break-system-packages" not in " ".join(runs)


def test_the_entrypoint_runs_the_venv_python():
    """`python3` (PATH lookup) resolves to the venv; an absolute /usr/bin/python3 would not see the packages."""
    instructions = _instructions((REPO_ROOT / "Dockerfile").read_text(encoding="utf-8"))
    for keyword in ("ENTRYPOINT", "CMD"):
        (args,) = [a for k, a in instructions if k == keyword]
        assert args.startswith('["python3",'), args


def test_the_default_command_is_the_starter_curriculum_everywhere(monkeypatch):
    """The image's CMD, the entrypoint's fallback and the submit script's default are one command."""
    instructions = _instructions((REPO_ROOT / "Dockerfile").read_text(encoding="utf-8"))
    (cmd,) = [args for keyword, args in instructions if keyword == "CMD"]
    assert json.loads(cmd) == DEFAULT_COMMAND
    assert _load("scripts/cloud/vertex_train.py", monkeypatch)._default_command() == DEFAULT_COMMAND
    submit = (REPO_ROOT / "scripts" / "cloud" / "submit_vertex_job.sh").read_text(encoding="utf-8")
    (default,) = re.findall(r"^else\n\s*TRAIN_CMD=\((.*)\)$", submit, flags=re.MULTILINE)
    assert shlex.split(default) == DEFAULT_COMMAND


def test_the_default_command_runs_where_the_entrypoint_syncs(monkeypatch):
    """train_bootstrap.py accepts it, the image ships what it reads, and its run directory is a synced one."""
    from reinforcetactics.rl.config import load_config
    from tests.test_build_ignores import docker_excludes, parse_dockerignore

    train_bootstrap = _load(DEFAULT_COMMAND[1], monkeypatch)
    args = train_bootstrap.build_parser().parse_args(DEFAULT_COMMAND[2:])
    # No --output-dir: the run goes to benchmarks/bootstrap/<timestamp>/, which
    # the entrypoint uploads to <base>/<timestamp>/ on every sync
    # (tests/test_vertex_train_sync.py). Nothing to resume either: an
    # argument-less job has no GCS_RESTORE_DIRS.
    assert args.output_dir is None and not args.resume_if_exists and not args.no_gcs
    vertex_train = _load("scripts/cloud/vertex_train.py", monkeypatch)
    assert vertex_train.resolve_sync_dirs({})[vertex_train.BOOTSTRAP_RUNS_DIR] == ""

    cfg = load_config(REPO_ROOT / args.config)
    assert [stage.max_timesteps for stage in cfg.curriculum.stages] == [500_000]  # an argument-less job stays cheap
    needed = [DEFAULT_COMMAND[1], args.config, "configs/ppo/bootstrap.yaml", *(s.map_file for s in cfg.curriculum.stages)]
    rules = parse_dockerignore((REPO_ROOT / ".dockerignore").read_text(encoding="utf-8"))
    for path in needed:
        assert (REPO_ROOT / path).is_file(), path
        assert not docker_excludes(path, rules), f"{path} is not in the image, so its default command cannot run"


def _nvidia_packages(major: str, minor: str) -> set[str]:
    """What nvidia/cuda:<major>.<minor>.x-base installs from NVIDIA's apt repository.

    Read from the 13.2.1-base-ubuntu24.04 image's /var/lib/dpkg/status: the
    keyring, the CUDA runtime, the cuda-compat driver libraries and the three
    config packages the runtime depends on.
    """
    return {
        "cuda-keyring",
        f"cuda-cudart-{major}-{minor}",
        f"cuda-compat-{major}-{minor}",
        f"cuda-toolkit-{major}-{minor}-config-common",
        f"cuda-toolkit-{major}-config-common",
        "cuda-toolkit-config-common",
    }


def test_the_os_upgrade_runs_with_the_cuda_packages_held():
    """The base's OS packages date from its build, so the image upgrades them, but not NVIDIA's.

    NVIDIA publishes no newer 13.2.x image, so nothing but ``apt-get upgrade``
    brings in Ubuntu's security fixes. NVIDIA's apt repository carries newer
    cuda-compat drivers and later CUDA minors' config packages, which an
    unheld upgrade would install over the CUDA 13.2 runtime the FROM line picks.
    """
    instructions = _instructions((REPO_ROOT / "Dockerfile").read_text(encoding="utf-8"))
    base = next(args for keyword, args in instructions if keyword == "FROM")
    version = re.fullmatch(r"nvidia/cuda:(\d+)\.(\d+)\.\d+-base-ubuntu\S+", base)
    assert version, f"{base}: the held package names below are the nvidia/cuda base image's"
    (apt,) = [args for keyword, args in instructions if keyword == "RUN" and "apt-get" in args]
    steps = [step.strip() for step in apt.split("&&")]

    def step(pattern: str) -> int:
        found = [i for i, s in enumerate(steps) if re.fullmatch(pattern, s)]
        assert found, f"no `{pattern}` in the apt RUN: {apt}"
        return found[0]

    noninteractive = (
        steps[0] == "export DEBIAN_FRONTEND=noninteractive" or ("ARG", "DEBIAN_FRONTEND=noninteractive") in instructions
    )
    assert noninteractive, "an upgrade that asks a debconf question has no terminal to answer it"
    update, hold, upgrade, install = (
        step(p) for p in (r"apt-get update", r"apt-mark hold .+", r"apt-get upgrade -y", r"apt-get install .+")
    )
    assert update < hold < upgrade < install, "hold the CUDA packages after the update and before the upgrade"
    missing = _nvidia_packages(*version.groups()) - set(steps[hold].split()[2:])
    assert not missing, f"the upgrade would move these NVIDIA packages: {sorted(missing)}"
    assert steps[-1] == "rm -rf /var/lib/apt/lists/*", "the package lists stay out of the layer"
