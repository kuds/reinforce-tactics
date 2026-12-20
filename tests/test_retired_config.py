"""Retired config keys: old records keep loading after a field leaves the schema."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from reinforcetactics.experiments import retired_config as rc
from reinforcetactics.experiments import run_summary as rs
from reinforcetactics.rl.config import config_from_dict


@pytest.fixture
def retired(monkeypatch):
    """A table with one key per scope, so the mechanism is tested apart from what is retired today."""
    table = {
        "ppo": {"gone_flag": rc.RetiredKey(inert=(0.0, None), removed="test", hint="Remove it.")},
        "logging": {"gone_label": rc.RetiredKey(inert=rc.ANY_VALUE, removed="test", hint="Remove it.")},
        "curriculum": {"gone_curriculum": rc.RetiredKey(inert=(None,), removed="test", hint="Remove it.")},
        rc.STAGE_SCOPE: {"gone_stage": rc.RetiredKey(inert=(None, 0.0), removed="test", hint="Remove it.")},
        rc.TOP_LEVEL_SCOPE: {"gone_top": rc.RetiredKey(inert=(None,), removed="test", hint="Remove it.")},
    }
    monkeypatch.setattr(rc, "RETIRED_CONFIG_KEYS", table)
    return table


def _stage(**extra):
    return {"name": "s1", "map_file": "maps/1v1/beginner.csv", "opponent": "random", "max_timesteps": 1000, **extra}


class TestLoading:
    def test_inert_values_load_as_if_absent(self, retired):
        cfg = config_from_dict(
            {
                "gone_top": None,
                "ppo": {"gone_flag": 0.0, "gamma": 0.9},
                "logging": {"gone_label": "anything at all"},
                "curriculum": {
                    "gone_curriculum": None,
                    "stage_defaults": {"gone_stage": 0.0},
                    "stages": [_stage(gone_stage=None)],
                },
            }
        )
        assert cfg.ppo.gamma == 0.9
        assert [s.name for s in cfg.curriculum.stages] == ["s1"]
        dumped = cfg.to_dict()
        assert "gone_flag" not in dumped["ppo"]
        assert "gone_stage" not in dumped["curriculum"]["stages"][0]

    @pytest.mark.parametrize(
        ("data", "where"),
        [
            ({"ppo": {"gone_flag": 0.2}}, "ppo.gone_flag"),
            ({"curriculum": {"stages": [_stage(gone_stage=0.5)]}}, "curriculum.stages[0].gone_stage"),
            (
                {"curriculum": {"stage_defaults": {"gone_stage": 0.5}, "stages": [_stage()]}},
                "curriculum.stage_defaults.gone_stage",
            ),
            ({"gone_top": "x"}, "config.gone_top"),
        ],
    )
    def test_a_value_that_asked_for_the_removed_behaviour_is_an_error(self, retired, data, where):
        with pytest.raises(ValueError, match="this option was removed") as err:
            config_from_dict(data)
        assert where in str(err.value)
        assert "Remove it." in str(err.value)

    def test_false_is_not_inert_where_only_zero_is(self, retired):
        with pytest.raises(ValueError, match="this option was removed"):
            config_from_dict({"ppo": {"gone_flag": False}})

    def test_an_unknown_key_is_still_rejected(self, retired):
        with pytest.raises(ValueError, match="Unknown keys in section 'ppo'"):
            config_from_dict({"ppo": {"never_existed": 1}})

    def test_a_retired_key_is_only_retired_in_its_own_scope(self, retired):
        with pytest.raises(ValueError, match="Unknown keys in section 'eval'"):
            config_from_dict({"eval": {"gone_flag": 0.0}})


class TestTodaysTable:
    def test_every_retired_key_has_really_left_the_schema(self):
        """An entry for a key the dataclass still has would silently drop a live setting."""
        from dataclasses import fields

        from reinforcetactics.rl import config as cfg_mod

        for scope, keys in rc.RETIRED_CONFIG_KEYS.items():
            if scope == rc.STAGE_SCOPE:
                live = {f.name for f in fields(cfg_mod.CurriculumStage)}
            elif scope == rc.TOP_LEVEL_SCOPE:
                live = {f.name for f in fields(cfg_mod.TrainingConfig)}
            else:
                live = {f.name for f in fields(cfg_mod._SECTION_TYPES[scope])}
            assert not (set(keys) & live), f"{scope}: {sorted(set(keys) & live)} are retired and still in the schema"

    def test_a_record_carrying_every_retired_key_at_an_inert_value_loads(self):
        data: dict = {"curriculum": {"stages": [_stage()]}}
        for scope, keys in rc.RETIRED_CONFIG_KEYS.items():
            for key, entry in keys.items():
                value = None if isinstance(entry.inert, rc._AnyValue) else entry.inert[0]
                if scope == rc.STAGE_SCOPE:
                    data["curriculum"]["stages"][0][key] = value
                elif scope == rc.TOP_LEVEL_SCOPE:
                    data[key] = value
                else:
                    data.setdefault(scope, {})[key] = value
        config_from_dict(data)

    @pytest.mark.parametrize("recorded", [True, False])
    def test_a_recorded_logging_tensorboard_loads_whatever_it_said(self, recorded):
        """Every resolved_config.yaml written before the removal carries it; no entry point ever read it."""
        cfg = config_from_dict({"logging": {"log_dir": "./logs", "tensorboard": recorded}})
        assert cfg.to_dict()["logging"] == {"log_dir": "./logs"}

    @pytest.mark.parametrize("recorded", [True, False])
    def test_a_recorded_feudal_autoregressive_worker_loads_whatever_it_said(self, recorded):
        """Every resolved_config.yaml written before the removal carries the old default ``False``,
        bootstrap runs included, so resume and checkpoint evaluation must keep reading it."""
        cfg = config_from_dict({"feudal": {"manager_horizon": 7, "autoregressive_worker": recorded}})
        assert cfg.feudal.manager_horizon == 7
        assert "autoregressive_worker" not in cfg.to_dict()["feudal"]

    @pytest.mark.parametrize("recorded", [True, False])
    def test_a_recorded_ppo_use_action_masking_loads_whatever_it_said(self, recorded):
        """Every resolved_config.yaml written before the removal carries it (``true`` by default); only the removed
        flat baseline of train_feudal_rl.py read it, so resume and checkpoint evaluation must keep loading it."""
        cfg = config_from_dict({"ppo": {"gamma": 0.9, "use_action_masking": recorded}})
        assert cfg.ppo.gamma == 0.9
        assert "use_action_masking" not in cfg.to_dict()["ppo"]


class TestReplicateDifferences:
    def _record(self, label, config):
        return SimpleNamespace(run_id=label, label=label, config_source="resolved_config.yaml", config=config)

    def test_runs_recorded_before_and_after_a_removal_are_replicates(self, retired):
        before = {
            "seed": 1,
            "ppo": {"gamma": 0.99, "gone_flag": 0.0},
            "curriculum": {"stages": [_stage(gone_stage=None)], "stage_defaults": {"gone_stage": None}},
        }
        after = {"seed": 2, "ppo": {"gamma": 0.99}, "curriculum": {"stages": [_stage()], "stage_defaults": {}}}
        diffs, notes = rs.replicate_differences([self._record("a", before), self._record("b", after)])
        assert diffs == []
        assert notes == []

    def test_a_real_difference_is_still_reported(self, retired):
        before = {"ppo": {"gamma": 0.99, "gone_flag": 0.0}}
        after = {"ppo": {"gamma": 0.95}}
        diffs, _ = rs.replicate_differences([self._record("a", before), self._record("b", after)])
        assert diffs == ["a vs b: ppo.gamma"]

    def test_strip_retired_leaves_non_mappings_alone(self, retired):
        assert rc.strip_retired({"seed": 3, "curriculum": {"stages": ["odd", {"name": "s", "gone_stage": 1}]}}) == {
            "seed": 3,
            "curriculum": {"stages": ["odd", {"name": "s"}]},
        }


def test_the_module_imports_without_torch_or_numpy():
    code = (
        "import sys, reinforcetactics.experiments.retired_config\n"
        "bad = [m for m in ('torch', 'numpy', 'pandas', 'matplotlib') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
