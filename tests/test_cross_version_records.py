"""Run directories and seed groups written by an earlier version of the code can still be compared and continued.

``resolved_config.yaml`` is a full dump of the one config schema, the
sections of the other trainers included, and ``seed_group.json`` held a
digest of that dump. Three comparisons worked on the whole dump: the resume
guard, the seed group's digest and the replicate check. So a default changed
in ``feudal`` or ``self_play``, or a field added to ``alphazero``, counted as
"a different config" for a curriculum run that reads none of them, and a run
interrupted before such a change could not be continued after it with the
command that had started it (review prod-1, prod-3, cfgrun-1, cfgrun-2).

``tests/data/base_8d9b90e_group/`` is real output of commit 8d9b90e, the last
one before those changes:

    source.yaml            the group's config (written for this fixture)
    seed_group.json        the group manifest its launcher wrote
    resolved_config.yaml   the record its trainer wrote in seed 5's run directory

How it was made: from an export of that commit (``git archive 8d9b90e | tar
-x -C <base>``), in an empty directory holding only
``tests/data/base_8d9b90e_group/source.yaml`` and a ``maps`` link to
``<base>/maps``, with ``PYTHONPATH=<base>``::

    python <base>/scripts/train/run_seeds.py launch --config tests/data/base_8d9b90e_group/source.yaml \\
        --seeds 5,1005 --tag val --root benchmarks/bootstrap --device cpu --no-pin -- \\
        --skip-plots --skip-videos --no-gcs

interrupted with SIGINT once seed 5 had saved its first ``latest.zip`` (seed
1005 had not started). The two files are as written, except that the
machine's absolute paths in the manifest's session record (``cmd``, ``log``)
were shortened to ``/work/...``. Do not regenerate them with current code:
what the old code wrote is their point.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from reinforcetactics.experiments import run_summary as rs
from reinforcetactics.experiments import seed_runs as sr
from reinforcetactics.experiments.artifacts import diff_paths
from reinforcetactics.rl import bootstrap
from reinforcetactics.rl.config import TrainingConfig, apply_overrides, config_field_values, load_config, select_config_fields

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "tests" / "data" / "base_8d9b90e_group"
SOURCE = FIXTURE / "source.yaml"
GROUP = "20261219_082537_val"
SEED = 5


def _launched_config(seed: int = SEED) -> TrainingConfig:
    """What the group's launcher gives a seed's trainer: the config, ``--seed`` and ``--device cpu``."""
    return apply_overrides(load_config(SOURCE), {"seed": seed, "ppo.device": "cpu"})


def _base_run(root: Path, name: str = f"{GROUP}_s{SEED}") -> Path:
    """A run directory holding the record the base commit wrote (and no run_status.json: it was interrupted)."""
    run = root / name
    run.mkdir(parents=True)
    shutil.copy(FIXTURE / "resolved_config.yaml", run / "resolved_config.yaml")
    return run


def _new_run(root: Path, name: str, seed: int, overrides: dict | None = None) -> Path:
    """A run directory whose record this code writes, for the same config (with ``overrides``) and another seed."""
    run = root / name
    run.mkdir(parents=True)
    bootstrap.write_run_record(bootstrap.resolve_config(apply_overrides(_launched_config(seed), overrides or {})), run)
    return run


# Fields the curriculum runner does not read, set away from the group's config.
UNREAD = {
    "feudal.manager_horizon": 3,
    "self_play.pool_size": 3,
    "alphazero.c_puct": 2.0,
    "total_timesteps": 7,
    "logging.log_dir": "elsewhere",
    "env.map_file": "maps/1v1/beginner.csv",
    "env.opponent": "random",
    "env.opponent_kwargs": {"max_actions": 3},
    "ppo.device": "cuda",
}


class TestTheFixture:
    def test_the_full_dumps_differ_between_the_two_versions(self, tmp_path):
        """Otherwise the tests below would pass without the code they test."""
        old = yaml.safe_load((FIXTURE / "resolved_config.yaml").read_text(encoding="utf-8"))
        new = yaml.safe_load((_new_run(tmp_path, "new", SEED) / "resolved_config.yaml").read_text(encoding="utf-8"))
        differing = {path.split(".", 1)[0] for path in diff_paths(old, new)}
        assert differing & set(rs.REPLICATE_UNREAD_SECTIONS)

    def test_the_manifest_is_unversioned_and_its_digest_cannot_be_recomputed(self):
        manifest = json.loads((FIXTURE / "seed_group.json").read_text(encoding="utf-8"))
        assert "config_digest_scheme" not in manifest and sr.digest_scheme(manifest) == 1
        cfg = load_config(SOURCE)
        assert manifest["config_digest"] not in (sr.config_digest(cfg), sr.config_digest(bootstrap.consumed_config(cfg)))


class TestConsumedConfig:
    def test_it_holds_what_the_runner_reads_and_nothing_else(self):
        cfg = load_config(SOURCE)
        view = bootstrap.consumed_config(cfg)
        paths = {f"{section}.{key}" for section, body in view.items() if isinstance(body, dict) for key in body}
        paths |= {name for name, body in view.items() if not isinstance(body, dict)}
        consumed = bootstrap.CONSUMED_CONFIG_FIELDS
        expected = {path for path in config_field_values(cfg) if path in consumed or f"{path.split('.', 1)[0]}.*" in consumed}
        assert paths == expected
        assert {"seed", "env.reward_config", "ppo.gamma", "curriculum.stages", "eval.eval_freq"} <= paths
        assert not paths & {"algorithm", "total_timesteps", "env.map_file", "env.opponent"}
        assert not {"feudal", "self_play", "alphazero", "logging"} & set(view)
        # A mapping (a record read from disk) is projected like a config.
        assert bootstrap.consumed_config(cfg.to_dict()) == view

    def test_select_config_fields(self):
        data = {"seed": 1, "algorithm": "ppo", "env": {"n_envs": 2, "map_file": "m"}, "feudal": {"reward_scale": 1.0}}
        assert select_config_fields(data, ["seed", "env.n_envs"]) == {"seed": 1, "env": {"n_envs": 2}}
        assert select_config_fields(data, ["feudal.*", "algorithm"]) == {"algorithm": "ppo", "feudal": {"reward_scale": 1.0}}
        assert select_config_fields(data, []) == {}

    def test_the_replicate_checks_unread_sections_are_the_runners(self):
        """run_summary cannot import rl, so it names the sections; this holds the names to what the runner reads."""
        sections = {path.split(".", 1)[0] for path in config_field_values(TrainingConfig()) if "." in path}
        unread = {s for s in sections if not any(p.startswith(f"{s}.") for p in bootstrap.CONSUMED_CONFIG_FIELDS)}
        # logging is unread too; REPLICATE_IGNORED has always covered it.
        assert unread == set(rs.REPLICATE_UNREAD_SECTIONS) | {"logging"}
        assert "logging" in rs.REPLICATE_IGNORED

    def test_the_replicate_check_ignores_what_the_runner_does_not_read_field_by_field(self):
        """Review records-1: env.map_file / env.opponent / env.opponent_kwargs were compared, though nothing reads them.

        The resume guard and the group digest compare consumed_config, so a
        continuation the launcher accepted then failed the report.
        """

        def consumed(path: str) -> bool:
            return path in bootstrap.CONSUMED_CONFIG_FIELDS or f"{path.split('.', 1)[0]}.*" in bootstrap.CONSUMED_CONFIG_FIELDS

        def ignored_by(path: str) -> set[str]:
            entries = rs.REPLICATE_IGNORED + rs.REPLICATE_UNREAD_SECTIONS
            return {p for p in entries if path == p or path.startswith(p + ".") or path.startswith(p + "[")}

        paths = config_field_values(TrainingConfig())
        assert [p for p in paths if not consumed(p) and not ignored_by(p)] == []
        # What is read and still not compared: the seed replicates vary, and the
        # device, which a resume may change as well.
        assert {p for p in paths if consumed(p) and ignored_by(p)} == {"seed", *bootstrap.RESUME_NONMATERIAL_PATHS}
        # Every entry names a field (none is stale).
        for entry in rs.REPLICATE_IGNORED + rs.REPLICATE_UNREAD_SECTIONS:
            assert any(entry in ignored_by(p) for p in paths), entry


class TestResumeGuard:
    def test_the_same_config_continues_a_run_the_base_commit_recorded(self, tmp_path):
        """It differed at feudal.reward_scale, feudal.intrinsic_reward_scale and self_play.min_win_rate_for_pool."""
        assert bootstrap.resume_config_differences(_launched_config(), _base_run(tmp_path)) == []

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            ({"ppo.gamma": 0.9}, ["ppo.gamma"]),
            ({"eval.n_eval_episodes": 4}, ["eval.n_eval_episodes"]),
            ({"seed": 6}, ["seed"]),
            ({"env.max_steps": 200}, ["env.max_steps"]),
            ({"curriculum.max_retries": 0}, ["curriculum.max_retries"]),
        ],
    )
    def test_a_difference_in_what_the_runner_reads_is_still_refused(self, tmp_path, overrides, expected):
        cfg = apply_overrides(_launched_config(), overrides)
        assert bootstrap.resume_config_differences(cfg, _base_run(tmp_path)) == expected

    def test_a_changed_stage_or_reward_is_still_refused(self, tmp_path):
        cfg = _launched_config()
        cfg.curriculum.stages[1].max_timesteps = 8192
        assert cfg.env.reward_config is not None
        cfg.env.reward_config["win"] = 1.0
        assert bootstrap.resume_config_differences(cfg, _base_run(tmp_path)) == [
            "curriculum.stages[1].max_timesteps",
            "env.reward_config.win",
        ]

    def test_what_the_runner_does_not_read_is_not_compared(self, tmp_path):
        cfg = apply_overrides(_launched_config(), UNREAD)
        assert bootstrap.resume_config_differences(cfg, _base_run(tmp_path)) == []


class TestReplicateCheck:
    def _records(self, tmp_path):
        return [rs.read_run(_base_run(tmp_path)), rs.read_run(_new_run(tmp_path, f"{GROUP}_s1005", 1005))]

    def test_a_group_finished_by_newer_code_is_still_one_configuration(self, tmp_path):
        """Seed 5 recorded by the base commit, seed 1005 by this code: 13 differences, all in unread sections."""
        records = self._records(tmp_path)
        assert [r.config_source for r in records] == ["resolved_config.yaml"] * 2
        assert rs.replicate_differences(records) == ([], [])

    @pytest.mark.parametrize(
        ("section", "key", "value"),
        [("ppo", "gamma", 0.9), ("env", "max_steps", 200), ("eval", "n_eval_episodes", 4), ("curriculum", "max_retries", 0)],
    )
    def test_a_difference_in_a_section_the_runner_reads_is_still_reported(self, tmp_path, section, key, value):
        records = self._records(tmp_path)
        assert records[1].config is not None
        records[1].config[section][key] = value
        differences, _ = rs.replicate_differences(records)
        assert differences == [f"s5 vs s1005: {section}.{key}"]

    def test_a_changed_stage_is_still_reported(self, tmp_path):
        records = self._records(tmp_path)
        assert records[1].config is not None
        records[1].config["curriculum"]["stages"][0]["opponent"] = "random"
        assert rs.replicate_differences(records)[0] == ["s5 vs s1005: curriculum.stages[0].opponent"]

    def test_what_the_resume_guard_does_not_compare_is_not_a_difference(self, tmp_path):
        """Review records-1: env.map_file / env.opponent / env.opponent_kwargs were still compared here.

        The resume guard and the group's digest accept a change to them, so
        a continued group whose next seed recorded one then failed the report.
        """
        records = [rs.read_run(_base_run(tmp_path)), rs.read_run(_new_run(tmp_path, f"{GROUP}_s1005", 1005, UNREAD))]
        assert rs.replicate_differences(records) == ([], [])
        # A field next to them that the runner reads still differs.
        assert records[1].config is not None
        records[1].config["env"]["max_turns"] = 7
        assert rs.replicate_differences(records)[0] == ["s5 vs s1005: env.max_turns"]
