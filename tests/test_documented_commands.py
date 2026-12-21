"""Every ``python scripts/...`` command the docs and notebooks show parses against the script's own argparse.

Both training notebooks told the reader to run ``scripts/eval/bot_ladder.py
... --games-per-pair 20 --output-dir ...``; neither flag exists, and the
cells sit behind ``RUN_BOT_LADDER = False``, so no notebook test saw them.
Nothing compared a documented command with the parser it is for.

The commands (``python scripts/...``, ``python docker/...`` and
``python main.py``, which is checked against reinforcetactics/cli/main.py,
the parser the shim runs) are collected from README.md, docs/*.md (the
dated REVIEW_* documents quote commands as they were), configs/README.md,
scripts/cloud/README.md, examples/README.md, the README.md files under
docker/ and benchmarks/, the docs-site pages (docs-site/docs/**/*.md and
*.mdx) and the notebooks, and handed to tests/helpers/parse_only.py, which
runs each script's real parser and stops there: no training, no files. One
subprocess for all of them. A command that parses is also checked the way
``--check-only`` would see it: its ``--config`` file exists and its
``--set`` items apply to that config (and are fields the script takes:
train_alphazero.py refuses the ones it does not read).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.helpers import parse_only

REPO_ROOT = Path(__file__).resolve().parent.parent

COMMAND = re.compile(r"python3?\s+((?:scripts|docker)/[\w./-]+\.py|main\.py)")
# Where a shell command line ends for our purposes: a pipe, a redirect, the next command.
_SHELL_STOPS = ("|", "||", "&&", ";", "&", ">", ">>", "<", "2>&1")
# A usage synopsis's stand-in for the options: python scripts/x.py [OPTIONS]
_SYNOPSIS = re.compile(r"\[[A-Z][A-Z_-]+\]")
# run_seeds.py passes what follows `--` to every seed's train_bootstrap.py.
_PASSTHROUGH = {"scripts/train/run_seeds.py": "scripts/train/train_bootstrap.py"}
# main.py is a shim with no parser of its own: its arguments are the CLI's.
_RUN_AS = {"main.py": "reinforcetactics/cli/main.py"}
_BOOTSTRAP = "configs/ppo/bootstrap.yaml"


@dataclass(frozen=True)
class Command:
    where: str  # "docs/x.md:12"
    script: str
    argv: tuple[str, ...]
    elided: bool = False  # the text wrote "..." for the rest of the command


def documents() -> list[Path]:
    docs = [p for p in sorted((REPO_ROOT / "docs").glob("*.md")) if not p.name.startswith("REVIEW_")]
    readmes = [REPO_ROOT / "README.md", REPO_ROOT / "configs" / "README.md", REPO_ROOT / "scripts" / "cloud" / "README.md"]
    readmes += [REPO_ROOT / "examples" / "README.md"]
    readmes += [*sorted((REPO_ROOT / "docker").rglob("README.md")), *sorted((REPO_ROOT / "benchmarks").rglob("README.md"))]
    site = sorted(p for p in (REPO_ROOT / "docs-site" / "docs").rglob("*") if p.suffix in (".md", ".mdx"))
    return [*readmes, *docs, *site, *sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))]


def tokenize(text: str) -> tuple[list[str], bool]:
    """``(the arguments, whether "..." or a synopsis's ``[OPTIONS]`` stood for more)`` of the text after the script's path."""
    try:
        tokens = shlex.split(text, comments=True)
    except ValueError:
        # Inside a string of the cell: print(f"... python scripts/x.py --flag {value}")
        tokens = shlex.split(re.split(r"""["']\)""", text, maxsplit=1)[0], comments=True)
    for i, token in enumerate(tokens):
        if token in _SHELL_STOPS or token.startswith((">", "2>")):
            tokens = tokens[:i]
            break
        if token.count(")") > token.count("("):
            # "(python scripts/x.py --config c.yaml)": the parenthesis it sits in closes, and the command with it.
            depth = 0
            for end, char in enumerate(token):
                depth += {"(": 1, ")": -1}.get(char, 0)
                if depth < 0:
                    break
            tokens = [*tokens[:i], *([token[:end]] if end else [])]
            break
    elided = [t for t in tokens if t == "..." or _SYNOPSIS.fullmatch(t)]
    return [t for t in tokens if t not in elided], bool(elided)


def _commands_in(lines: list[str], where: str, *, markdown: bool) -> list[Command]:
    """The commands in a text: a line of a code block (with its ``\\`` continuations), or an inline code span."""
    found: list[Command] = []
    fenced = not markdown  # a notebook code cell is all code
    i = 0
    while i < len(lines):
        line = lines[i]
        if markdown and line.lstrip().startswith("```"):
            fenced = not fenced
            i += 1
            continue
        match = COMMAND.search(line)
        if match is None:
            i += 1
            continue
        first = i
        rest = line[match.end() :]
        if fenced:
            while rest.rstrip().endswith("\\") and i + 1 < len(lines):
                i += 1
                rest = rest.rstrip()[:-1] + " " + lines[i].strip()
        elif line[: match.start()].count("`") % 2 == 1:
            # Inline code: up to its closing backtick, which may be on a later line of the paragraph.
            while "`" not in rest and i + 1 < len(lines) and lines[i + 1].strip():
                i += 1
                rest += " " + lines[i].strip()
            rest = rest.split("`", 1)[0]
        else:
            rest = ""  # named in prose: only the script itself is checked
        try:
            argv, elided = tokenize(rest)
        except ValueError as exc:
            raise AssertionError(f"{where}:{first + 1}: cannot read the command line ({exc}): {rest!r}") from None
        found.append(Command(f"{where}:{first + 1}", match.group(1), tuple(argv), elided))
        i += 1
    return found


def collect(path: Path) -> list[Command]:
    name = path.relative_to(REPO_ROOT).as_posix()
    if path.suffix != ".ipynb":
        return _commands_in(path.read_text(encoding="utf-8").splitlines(), name, markdown=True)
    found: list[Command] = []
    for index, cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"]):
        lines = "".join(cell["source"]).splitlines()
        found += _commands_in(lines, f"{name}[cell {index}]", markdown=cell["cell_type"] == "markdown")
    return found


def with_passthrough(commands: list[Command]) -> list[Command]:
    """Each command, plus the command its ``--`` arguments are for (run_seeds.py -> train_bootstrap.py)."""
    expanded: list[Command] = []
    for command in commands:
        target = _PASSTHROUGH.get(command.script)
        if target is None or "--" not in command.argv:
            expanded.append(command)
            continue
        split = command.argv.index("--")
        launcher = command.argv[:split]
        expanded.append(Command(command.where, command.script, launcher, command.elided))
        # The launcher adds its --config (and the seed, the output dir) itself.
        given = [launcher[i + 1] for i, arg in enumerate(launcher[:-1]) if arg == "--config"]
        passed = ("--config", given[-1] if given else _BOOTSTRAP, *command.argv[split + 1 :])
        expanded.append(Command(f"{command.where} (after --)", target, passed, command.elided))
    return expanded


def check(commands: list[Command]) -> list[str | None]:
    """Per command: None if its script's parser accepts it, else what is wrong (one subprocess for all)."""
    payload = json.dumps(
        [{"script": _RUN_AS.get(c.script, c.script), "argv": list(c.argv), "elided": c.elided} for c in commands]
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "SDL_VIDEODRIVER": "dummy", "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [sys.executable, str(Path(parse_only.__file__))],
        input=payload,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=env,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# The documented commands
# ---------------------------------------------------------------------------


def test_documented_commands_parse():
    commands = with_passthrough([command for path in documents() for command in collect(path)])
    # The sources this guards must actually be read: the notebooks' cells and the runbooks.
    sources = {c.where.split(":")[0].split("[")[0] for c in commands}
    assert {"README.md", "docs/validation_run.md", "docs/vertex_training.md", "notebooks/ppo_bootstrap.ipynb"} <= sources
    assert {"notebooks/ppo_training.ipynb", "configs/README.md"} <= sources and len(commands) > 50
    assert {"docs-site/docs/intro.md", "benchmarks/ppo_advanced_bridge/README.md"} <= sources
    problems = [
        f"{c.where}: python {c.script} {shlex.join(c.argv)}\n    -> {problem}"
        for c, problem in zip(commands, check(commands), strict=True)
        if problem is not None
    ]
    assert not problems, "documented commands their scripts would reject:\n" + "\n".join(problems)


def test_the_bot_ladder_cells_use_the_scripts_flags():
    """The two cells this test exists for (the checkpoint is ``model:path=<zip>``, opponents are separate words)."""
    for notebook in ("ppo_bootstrap.ipynb", "ppo_training.ipynb"):
        (command,) = [c for c in collect(REPO_ROOT / "notebooks" / notebook) if c.script == "scripts/eval/bot_ladder.py"]
        argv = list(command.argv)
        opponents = argv[argv.index("--opponents") + 1 : argv.index("--seeds")]
        assert opponents[:4] == ["random", "simple", "medium", "advanced"], command
        assert re.fullmatch(r"model:path=\{\w+\}", opponents[4]), command
        assert "--out-dir" in argv and "--maps" in argv


# ---------------------------------------------------------------------------
# The checker itself
# ---------------------------------------------------------------------------


def test_the_checker_rejects_what_the_scripts_reject():
    old_cell = "--maps {m} --opponents random,simple,model:{ckpt} --games-per-pair 20 --output-dir {out}"
    commands = [
        Command("old notebook cell", "scripts/eval/bot_ladder.py", tuple(shlex.split(old_cell))),
        Command("fixed cell", "scripts/eval/bot_ladder.py", ("--maps", "{m}", "--opponents", "random", "--seeds", "10")),
        Command("bad choice", "scripts/train/run_seeds.py", ("--config", "c.yaml", "--tag", "t", "--backend", "aws")),
        Command("unknown subcommand flag", "scripts/train/run_seeds.py", ("status", "--group", "<group>", "--watch")),
        Command("subcommand", "scripts/train/run_seeds.py", ("status", "--group", "<group>", "--jobs")),
        Command("missing required", "scripts/eval/evaluate_checkpoint.py", ("--run-dir", "RUN", "--stage", "s")),
        Command("elided", "scripts/eval/evaluate_checkpoint.py", ("--run-dir", "RUN", "--stage", "s"), True),
        Command("exclusive", "scripts/eval/evaluate_checkpoint.py", ("--run-dir", "RUN", "--config", "c.yaml"), True),
        Command("a placeholder for a number", "scripts/train/train_bootstrap.py", ("--config", _BOOTSTRAP, "--seed", "S")),
        Command("not a number", "scripts/train/train_bootstrap.py", ("--config", "c.yaml", "--seed", "forty-two")),
        Command(
            "a placeholder for a choice",
            "scripts/train/run_seeds.py",
            ("--config", _BOOTSTRAP, "--tag", "t", "--device", "$DEVICE"),
        ),
        Command("help", "scripts/train/train_bootstrap.py", ("--help",)),
        Command("no such script", "scripts/train/train_everything.py", ()),
        # No argparse: running it would redraw tracked PNGs, so it is refused unrun.
        Command("no parser", "scripts/generate_map_previews.py", ("--help",)),
        Command("no parser, no arguments", "scripts/generate_map_previews.py", ()),
    ]
    verdicts = dict(zip([c.where for c in commands], check(commands), strict=True))
    assert "unrecognized arguments: --games-per-pair 20 --output-dir {out}" in (verdicts["old notebook cell"] or "")
    assert "invalid choice: 'aws'" in (verdicts["bad choice"] or "")
    assert "unrecognized arguments: --watch" in (verdicts["unknown subcommand flag"] or "")
    assert "required: --output" in (verdicts["missing required"] or "")
    assert "not allowed with argument --run-dir" in (verdicts["exclusive"] or "")
    assert "invalid int value: 'forty-two'" in (verdicts["not a number"] or "")
    assert verdicts["no such script"] == "no such script"
    assert verdicts["no parser"] == "the script takes no arguments (it never calls parse_args)"
    accepted = ("fixed cell", "subcommand", "elided", "a placeholder for a number", "a placeholder for a choice", "help")
    accepted += ("no parser, no arguments",)
    assert {name: verdicts[name] for name in accepted} == dict.fromkeys(accepted)


def test_the_checker_rejects_what_check_only_rejects():
    """A command that parses can still name a config that is not there, or a ``--set`` key the config does not have.

    The parse alone accepted both; ``train_bootstrap.py --check-only`` rejects
    them (``Config file not found``, ``Unknown config key``).
    """
    bootstrap, alphazero = "scripts/train/train_bootstrap.py", "scripts/train/train_alphazero.py"
    commands = [
        Command("no such config", bootstrap, ("--config", "configs/ppo/no_such.yaml")),
        Command("launcher's config", "scripts/train/run_seeds.py", ("--config", "configs/ppo/no_such.yaml", "--tag", "t")),
        Command("unknown key", bootstrap, ("--config", _BOOTSTRAP, "--set", "ppo.no_such_key=1")),
        Command("unknown key, default config", bootstrap, ("--set", "ppo.no_such_key=1")),
        Command("bad value", bootstrap, ("--set", "ppo.gamma=2")),
        Command("no =", bootstrap, ("--set", "ppo.gamma")),
        Command("another trainer's --set", alphazero, ("--set", "alphazero.no_such=1")),
        Command("good items", bootstrap, ("--config", _BOOTSTRAP, "--set", "ppo.gamma=0.99", "--set", "env.n_envs=2")),
        Command("stage items", bootstrap, ("--set", "curriculum.stages[*].patience=1")),
        Command("another trainer's good item", alphazero, ("--set", "alphazero.eval_interval=1")),
        # A config field, but not one train_alphazero.py reads: the script refuses it, so the checker does.
        Command(
            "a field the trainer does not read", alphazero, ("--set", "alphazero.eval_interval=1", "--set", "ppo.gamma=0.9")
        ),
        # ... whatever its value: the script refuses the key before it reads the value.
        Command("a field the trainer does not read, placeholder value", alphazero, ("--set", "ppo.gamma=<gamma>")),
        Command("a field the trainer does not read, elided value", alphazero, ("--set", "ppo.gamma=...")),
        Command("placeholder value of a field the trainer reads", alphazero, ("--set", "alphazero.eval_interval=<n>")),
        Command("placeholder config", bootstrap, ("--config", "<your config>", "--set", "ppo.gamma=0.99")),
        Command("placeholder items", bootstrap, ("--set", "ppo.learning_rate=<lr>", "--set", "KEY=VALUE", "--set", "x=$Y")),
        Command("placeholder in a path", bootstrap, ("--set", "warm_start_path=runs/<run>/bc.zip", "--set", "seed=...")),
        Command("main.py's parser", "main.py", ("--mode", "evaluate", "--model", "runs/x/final_model.zip")),
        Command("main.py, a removed mode", "main.py", ("--mode", "train")),
    ]
    verdicts = dict(zip([c.where for c in commands], check(commands), strict=True))
    assert verdicts["no such config"] == "--config configs/ppo/no_such.yaml: no such file"
    assert verdicts["launcher's config"] == "--config configs/ppo/no_such.yaml: no such file"
    assert "Unknown config key: 'ppo.no_such_key'" in (verdicts["unknown key"] or "")
    assert "Unknown config key: 'ppo.no_such_key'" in (verdicts["unknown key, default config"] or "")
    assert verdicts["bad value"] == "--set: ppo.gamma must be in [0, 1]"
    assert "--set expects KEY=VALUE" in (verdicts["no ="] or "")
    assert "Unknown config key: 'alphazero.no_such'" in (verdicts["another trainer's --set"] or "")
    assert verdicts["a field the trainer does not read"] == "--set ppo.gamma: train_alphazero.py does not read this field"
    for name in ("a field the trainer does not read, placeholder value", "a field the trainer does not read, elided value"):
        assert verdicts[name] == "--set ppo.gamma: train_alphazero.py does not read this field"
    assert "invalid choice: 'train'" in (verdicts["main.py, a removed mode"] or "")
    accepted = ("good items", "stage items", "another trainer's good item", "placeholder config", "placeholder items")
    accepted += ("placeholder value of a field the trainer reads",)
    accepted += ("placeholder in a path", "main.py's parser")
    assert {name: verdicts[name] for name in accepted} == dict.fromkeys(accepted)


def test_collecting_commands_from_markdown_and_notebook_cells():
    text = """
Run `python3 scripts/train/train_bootstrap.py --config
configs/ppo/bootstrap.yaml --seed S` for each seed, or see scripts/eval/bot_ladder.py.
Plain prose naming python scripts/tournament.py --not-checked here.

```bash
for t in a b; do
  python scripts/eval/bot_ladder.py --config c.yaml \\
      --opponents "difficulty_$t" simple --seeds 4 2>&1 | tee log   # comment
done
python scripts/train/train_bootstrap.py --log-level DEBUG ...
# (python3 scripts/train/train_bootstrap.py --config configs/ppo/maskable_ppo.yaml)
python3 scripts/tournament.py [OPTIONS]
python main.py --mode play && echo done
python docker/tournament/run_tournament.py --resume <dir>
```
"""
    found = _commands_in(text.splitlines(), "doc.md", markdown=True)
    assert [(c.where, c.script, c.argv, c.elided) for c in found] == [
        ("doc.md:2", "scripts/train/train_bootstrap.py", ("--config", "configs/ppo/bootstrap.yaml", "--seed", "S"), False),
        ("doc.md:4", "scripts/tournament.py", (), False),
        (
            "doc.md:8",
            "scripts/eval/bot_ladder.py",
            ("--config", "c.yaml", "--opponents", "difficulty_$t", "simple", "--seeds", "4"),
            False,
        ),
        ("doc.md:11", "scripts/train/train_bootstrap.py", ("--log-level", "DEBUG"), True),
        ("doc.md:12", "scripts/train/train_bootstrap.py", ("--config", "configs/ppo/maskable_ppo.yaml"), False),
        ("doc.md:13", "scripts/tournament.py", (), True),
        ("doc.md:14", "main.py", ("--mode", "play"), False),
        ("doc.md:15", "docker/tournament/run_tournament.py", ("--resume", "<dir>"), False),
    ]
    cell = [
        "if RUN:",
        '    !python scripts/eval/bot_ladder.py --maps {m} --opponents random "model:path={ckpt}" --out-dir {out}',
        '    print(f"  python scripts/train/train_self_play.py --resume-from {ckpt}")',
    ]
    found = _commands_in(cell, "nb[cell 3]", markdown=False)
    assert [c.argv for c in found] == [
        ("--maps", "{m}", "--opponents", "random", "model:path={ckpt}", "--out-dir", "{out}"),
        ("--resume-from", "{ckpt}"),
    ]
    # Each seed's train_bootstrap.py gets the launcher's --config, or (continuing a group) the default one.
    launch = Command("d:1", "scripts/train/run_seeds.py", ("--config", "c.yaml", "--tag", "t", "--", "--strict"))
    resume = Command("d:2", "scripts/train/run_seeds.py", ("--group", "g", "--", "--set", "seed=1"))
    assert with_passthrough([launch, resume]) == [
        Command("d:1", "scripts/train/run_seeds.py", ("--config", "c.yaml", "--tag", "t")),
        Command("d:1 (after --)", "scripts/train/train_bootstrap.py", ("--config", "c.yaml", "--strict")),
        Command("d:2", "scripts/train/run_seeds.py", ("--group", "g")),
        Command("d:2 (after --)", "scripts/train/train_bootstrap.py", ("--config", _BOOTSTRAP, "--set", "seed=1")),
    ]


@pytest.mark.parametrize("token", ["<run dir>", "$SEEDS", "${RUN}", "{ckpt}", "N", "DIR"])
def test_placeholders(token):
    assert parse_only.PLACEHOLDER.match(token)
    assert not parse_only.PLACEHOLDER.match("forty-two") and not parse_only.PLACEHOLDER.match("runs/<run>")


@pytest.mark.parametrize("value", ["<run dir>", "runs/<run>/bc.zip", "$OUT/pilot", "${RUN}", "{ckpt}.zip", "N", "..."])
def test_values_that_hold_a_placeholder(value):
    assert parse_only.is_placeholder(value)


@pytest.mark.parametrize("value", ["configs/ppo/bootstrap.yaml", "0.99", "[W,M,C,A,K]", "auto", "null"])
def test_values_that_hold_no_placeholder(value):
    assert not parse_only.is_placeholder(value)


# ---------------------------------------------------------------------------
# README badges
# ---------------------------------------------------------------------------


def test_readme_badges_name_workflows_that_exist():
    """The Lint badge pointed at lint.yml; there is no such workflow, so it always read "not found"."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    named = set(re.findall(r"actions/workflows?/(?:status/[\w.-]+/[\w.-]+/)?([\w.-]+\.ya?ml)", readme))
    assert "python-package.yml" in named
    missing = sorted(name for name in named if not (REPO_ROOT / ".github" / "workflows" / name).is_file())
    assert not missing, f"README.md badges name workflows that do not exist: {missing}"
