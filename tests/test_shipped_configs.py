"""Every config file under ``configs/`` loads, validates, and is read by its entry point.

The config layer now coerces and range-checks every value, checks reward
keys and opponents against the env and the bot registry, and entry points
report config fields they do not read (review rltrain-9 / rltrain-10). This
walks every shipped YAML/JSON file:

* training configs load through ``load_config`` (which validates), and every
  curriculum resolves (its maps exist, the padding is consistent);
* behaviour-cloning scenario files load through ``load_scenarios_from_yaml``;
* each training config is checked against the fields its entry point
  declares it reads: none sets a field its entry point ignores, so every one
  runs under ``--strict``;
* a config whose ``warm_start_path`` is a placeholder loads, and fails the
  pre-run file check.
"""

import dataclasses
import functools
import importlib.util
import itertools
import json
import math
from pathlib import Path

import pytest
import yaml

from reinforcetactics.rl import bootstrap
from reinforcetactics.rl.config import TrainingConfig, config_field_values, ignored_config_fields, load_config
from reinforcetactics.rl.evaluation import wilson_lower_bound, z_for_confidence
from reinforcetactics.rl.imitation import (
    check_bc_scenarios_for_config,
    load_bc_scenarios_for_config,
    load_scenarios_from_yaml,
)
from reinforcetactics.rl.pointer_policy import policy_requires_action_descriptors

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
CONFIG_FILES = sorted(p for p in CONFIGS.rglob("*") if p.suffix.lower() in {".yaml", ".yml", ".json"})

# Shipped configs whose warm_start_path must be supplied before a run: a
# placeholder for the BC checkpoint scripts/build_bc_warmstart.py builds.
NEEDS_WARM_START_FILE = {"ppo/skirmish_bc_selfplay.yaml", "ppo/bootstrap_bc_finetune.yaml"}


def _rel(path: Path) -> str:
    return path.relative_to(CONFIGS).as_posix()


@functools.cache
def _raw(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return (json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)) or {}


@functools.cache
def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_shipped_configs", REPO_ROOT / "scripts" / "train" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _consumed(path: Path, cfg: TrainingConfig):
    """``(entry point, consumed fields, accepted algorithms)`` for a shipped training config."""
    rel = _rel(path)
    if cfg.curriculum.stages:
        return "train_bootstrap.py", bootstrap.CONSUMED_CONFIG_FIELDS, bootstrap.CONSUMED_ALGORITHMS
    if rel.startswith("self_play/"):
        # What the run itself reads: its mode and whether the pool is on.
        sp = _script("train_self_play")
        mode = "mixed" if cfg.self_play.mixed_training else "self-play"
        consumed = sp.consumed_config_fields(mode, cfg.self_play.use_opponent_pool)
        return f"train_self_play.py --mode {mode}", consumed, sp.consumed_algorithms(mode)
    if rel.startswith("feudal/"):
        fd = _script("train_feudal_rl")
        consumed = fd.consumed_config_fields(cfg.env.opponent)
        return "train_feudal_rl.py", consumed, fd.CONSUMED_ALGORITHMS
    if rel.startswith("alphazero/"):
        az = _script("train_alphazero")
        return "train_alphazero.py", az.CONSUMED_CONFIG_FIELDS, az.CONSUMED_ALGORITHMS
    pytest.fail(f"{rel}: no entry point known for this config; add it to _consumed()")


def test_configs_are_found():
    assert len(CONFIG_FILES) >= 14


@pytest.mark.parametrize("path", CONFIG_FILES, ids=_rel)
def test_shipped_config_loads_validates_and_is_read(path):
    if "scenarios" in _raw(path):  # behaviour-cloning scenario list, not a TrainingConfig
        assert load_scenarios_from_yaml(str(path))
        return
    cfg = load_config(path)
    cfg.validate()

    entry_point, consumed, algorithms = _consumed(path, cfg)
    ignored = ignored_config_fields(cfg, consumed, algorithms=algorithms)
    assert ignored == [], f"{entry_point} ignores {ignored} in {_rel(path)}"

    if _rel(path) in NEEDS_WARM_START_FILE:
        with pytest.raises(FileNotFoundError, match="warm_start_path"):
            cfg.validate(check_files=True)
        return
    cfg.validate(check_files=True)
    if cfg.curriculum.stages:
        resolved = bootstrap.resolve_config(cfg)
        assert resolved.env.flat_action_version is not None


_ENTRY_POINT_ARGV: dict[str, tuple[str, list[str]]] = {
    "self_play/self_play.yaml": ("train_self_play", []),
    "self_play/self_play_phase_b.yaml": ("train_self_play", []),
    "feudal/feudal_rl.yaml": ("train_feudal_rl", []),
    "feudal/feudal_rl_20x20.yaml": ("train_feudal_rl", []),
    "alphazero/alphazero.yaml": ("train_alphazero", []),
    "alphazero/alphazero_small.yaml": ("train_alphazero", []),
}


@pytest.mark.parametrize("rel", sorted(_ENTRY_POINT_ARGV))
def test_non_curriculum_config_parses_strict_through_its_entry_point(rel):
    """The script itself: its mode-aware report and the validation of the values the run uses."""
    script, extra = _ENTRY_POINT_ARGV[rel]
    args = _script(script).parse_args(["--config", str(CONFIGS / rel), "--strict", *extra])
    assert args.strict


def test_canonical_bootstrap_config_is_strict_clean():
    cfg = load_config(CONFIGS / "ppo" / "bootstrap.yaml")
    assert ignored_config_fields(cfg, bootstrap.CONSUMED_CONFIG_FIELDS, algorithms=bootstrap.CONSUMED_ALGORITHMS) == []


def test_starter_config_is_the_curriculums_first_stage_on_its_own():
    """``ppo/maskable_ppo.yaml`` (the documented first run) says it differs from bootstrap.yaml only in its size.

    It replaces the ``curriculum`` section, so it restates the first stage
    and the gate settings; this keeps the copies from drifting. The same env
    and policy settings also make its checkpoint a valid ``warm_start_path``
    for the full curriculum.
    """
    starter = load_config(CONFIGS / "ppo" / "maskable_ppo.yaml")
    full = load_config(CONFIGS / "ppo" / "bootstrap.yaml")
    assert starter.curriculum.stages == full.curriculum.stages[:1]
    assert starter.env.action_space_type == "flat_discrete"
    starter_values, full_values = config_field_values(starter), config_field_values(full)
    different = {path for path, value in starter_values.items() if value != full_values[path]}
    assert different == {"seed", "env.n_envs", "eval.n_eval_envs", "curriculum.stages"}


def test_pointer_config_changes_only_the_policy():
    """``ppo/bootstrap_pointer.yaml`` compares the two policies alone, so nothing else may drift from bootstrap.yaml."""
    pointer = load_config(CONFIGS / "ppo" / "bootstrap_pointer.yaml")
    full = load_config(CONFIGS / "ppo" / "bootstrap.yaml")
    changed = {"ppo.policy", "ppo.policy_kwargs", "env.include_action_descriptors"}
    for mine, theirs in ((pointer, full), (bootstrap.resolve_config(pointer), bootstrap.resolve_config(full))):
        values, full_values = config_field_values(mine), config_field_values(theirs)
        assert {path for path, value in values.items() if value != full_values[path]} == changed
    # The canonical file keeps the flat head, and the pointer policy is the one Phase B trains.
    assert full.ppo.policy == "MultiInputPolicy" and not full.env.include_action_descriptors
    phase_b = load_config(CONFIGS / "ppo" / "bootstrap_phase_b.yaml")
    assert (pointer.ppo.policy, pointer.ppo.policy_kwargs) == (phase_b.ppo.policy, phase_b.ppo.policy_kwargs)
    assert pointer.env.include_action_descriptors and policy_requires_action_descriptors(pointer.ppo.policy)


def test_master_warm_start_scenarios_cover_the_pointer_curriculum():
    """``bc_master_warmstart.yaml``: the strongest bot, on every map and clock of the curriculum, in both seats."""
    cfg = load_config(CONFIGS / "ppo" / "bootstrap_pointer.yaml")
    path = CONFIGS / "imitation" / "bc_master_warmstart.yaml"
    scenarios = load_bc_scenarios_for_config(cfg, path)
    check_bc_scenarios_for_config(cfg, scenarios, seed=0)  # the builder's own check: maps, roster, fog
    assert {sc.demonstrator for sc in scenarios} == {"difficulty_master"}
    clocks = {stage.map_file: stage.resolve_max_turns(cfg.env) for stage in cfg.curriculum.stages}
    assert {(sc.map_file, sc.opponent) for sc in scenarios} == set(
        itertools.product(clocks, ("medium", "advanced", "difficulty_advanced", "random"))
    )
    assert len(scenarios) == len({sc.name for sc in scenarios}) == 4 * len(clocks)
    for sc in scenarios:
        assert sc.max_turns == clocks[sc.map_file], sc.name
        assert sc.demonstrator_player == "both" and sc.n_episodes % 2 == 0, sc.name
        assert sc.stochastic_tiebreak, sc.name  # two deterministic bots replay one game without it
    # The seat and the roster are the curriculum's, so the file states neither.
    assert not any({"demonstrator_player", "enabled_units"} & set(entry) for entry in _raw(path)["scenarios"])


# ---------------------------------------------------------------------------
# The validation-run configs (docs/validation_run_config.md)
# ---------------------------------------------------------------------------

BOOTSTRAP = CONFIGS / "ppo" / "bootstrap.yaml"
BOOTSTRAP_SLICE = CONFIGS / "ppo" / "bootstrap_validation.yaml"
BOOTSTRAP_PHASE_B = CONFIGS / "ppo" / "bootstrap_phase_b.yaml"
BC_FINETUNE = CONFIGS / "ppo" / "bootstrap_bc_finetune.yaml"
SELF_PLAY = CONFIGS / "self_play" / "self_play.yaml"
SELF_PLAY_PHASE_B = CONFIGS / "self_play" / "self_play_phase_b.yaml"


def _max_steps_floor(max_turns: int, max_actions_per_turn: int) -> int:
    """The most steps a mask-following policy can spend before the max_turns clock ends the game.

    Each game turn it takes at most ``max_actions_per_turn`` actions (the mask
    then offers end_turn alone) plus the end_turn.
    """
    return max_turns * (max_actions_per_turn + 1) + max_actions_per_turn


@pytest.mark.parametrize("path", [BOOTSTRAP, BOOTSTRAP_SLICE, BC_FINETUNE], ids=_rel)
def test_curriculum_max_steps_never_truncates_before_the_clock(path):
    """Truncation pays 0 plus the bootstrapped value: it must not be a cheaper exit than a max-turns draw."""
    cfg = load_config(path)
    cap = cfg.env.max_actions_per_turn
    assert cap is not None, "the bound needs env.max_actions_per_turn"
    for stage in cfg.curriculum.stages:
        max_turns = stage.resolve_max_turns(cfg.env)
        assert max_turns is not None, stage.name
        floor = _max_steps_floor(max_turns, cap)
        max_steps = stage.resolve_max_steps(cfg.env)
        # At or above the bound, rounded up to the next 100 (no slack beyond it).
        assert floor <= max_steps < floor + 100, f"{stage.name}: max_steps {max_steps}, bound {floor}"


def test_self_play_max_steps_never_truncates_before_the_clock():
    cfg = load_config(SELF_PLAY)
    assert cfg.env.max_turns is not None and cfg.env.max_actions_per_turn is not None
    floor = _max_steps_floor(cfg.env.max_turns, cfg.env.max_actions_per_turn)
    assert floor <= cfg.env.max_steps < floor + 100


def _without(obj, *names: str) -> dict:
    out = dataclasses.asdict(obj)
    for name in names:
        out.pop(name)
    return out


def test_public_advanced_bridge_replaces_only_the_two_beginner_stages():
    base = load_config(BOOTSTRAP)
    trial = load_config(CONFIGS / "ppo/bootstrap_advanced_bridge.yaml")
    assert _without(base, "curriculum") == _without(trial, "curriculum")
    assert _without(base.curriculum, "stages") == _without(trial.curriculum, "stages")
    expected = list(base.curriculum.stages)
    start = next(i for i, s in enumerate(expected) if s.name == "beginner_mixed_med_adv_50")
    expected[start] = dataclasses.replace(
        expected[start],
        name="beginner_public_advanced_bridge_25",
        opponent_kwargs={"easy": "difficulty_medium", "hard": "difficulty_advanced", "p_hard": 0.25},
        eval_opponent="difficulty_advanced",
        eval_seat_aggregate="min",
        promotion_win_rate=0.10,
    )
    expected[start + 1] = dataclasses.replace(
        expected[start + 1], name="beginner_public_advanced", opponent="difficulty_advanced"
    )
    assert trial.curriculum.stages == expected
    assert trial.eval.eval_seats == [1, 2]
    assert trial.eval.n_eval_episodes == trial.eval.confirmation_episodes == 60
    for stage, games, required_wins in [(expected[start], 60, 10), (expected[start + 1], 120, 61)]:
        gate = stage.resolve_promotion(trial.curriculum)
        assert (gate["criterion"], gate["score"], gate["patience"]) == ("wilson", "win_rate", 2)
        z = z_for_confidence(gate["confidence"])
        assert (
            wilson_lower_bound(required_wins - 1, games, z) < gate["threshold"] <= wilson_lower_bound(required_wins, games, z)
        )

    handoff = load_config(CONFIGS / "ppo/advanced_bridge_handoff.yaml")
    assert handoff.curriculum.stages == trial.curriculum.stages[start:]
    assert _without(handoff, "curriculum") == _without(trial, "curriculum")

    pilot = load_config(CONFIGS / "ppo/advanced_bridge_pilot.yaml")
    rollout = pilot.env.n_envs * pilot.ppo.n_steps
    assert pilot.curriculum.stages == [
        dataclasses.replace(
            expected[start], max_timesteps=4 * rollout, min_timesteps_before_promotion=4 * rollout, max_retries=0
        )
    ]


def test_bc_finetune_is_phase_b_with_the_clone_protected():
    """bootstrap_bc_finetune.yaml changes the stages, the entropy and the settings that protect the clone only."""
    base, tune = load_config(CONFIGS / "ppo" / "bootstrap_phase_b.yaml"), load_config(BC_FINETUNE)
    before, after = config_field_values(base), config_field_values(tune)
    assert {path for path, value in after.items() if value != before[path]} == {
        "warm_start_path",
        "warm_start_critic_steps",
        "ppo.target_kl",
        "ppo.ent_coef",
        "curriculum.stages",
    }
    # The phase covers whole rollouts, and is short next to the first stage.
    assert tune.warm_start_critic_steps % (tune.env.n_envs * tune.ppo.n_steps) == 0
    assert 0 < tune.warm_start_critic_steps < 0.1 * tune.curriculum.stages[0].max_timesteps
    # Thresholds by the rule bootstrap.yaml documents: intended win rate t to T, for the 120 pooled episodes.
    games = tune.eval.n_eval_episodes * len(tune.eval.eval_seats)
    assert games == 120
    intended = [0.70, 0.50, 0.50, 0.50, 0.60, 0.50]
    for stage, t in zip(tune.curriculum.stages, intended, strict=True):
        bound = wilson_lower_bound(math.ceil(round(games * t, 6)), games, z_for_confidence(0.95))
        assert stage.promotion_win_rate == round(bound, 2), stage.name


def test_only_the_bc_finetune_config_sets_the_protective_settings():
    """target_kl and the critic-only phase are opt-in: no config a recorded run used has them switched on."""
    for path in CONFIG_FILES:
        if "scenarios" in _raw(path) or path == BC_FINETUNE:
            continue
        cfg = load_config(path)
        assert (cfg.ppo.target_kl, cfg.warm_start_critic_steps) == (None, 0), _rel(path)


def test_validation_slice_mirrors_the_canonical_curriculum():
    """bootstrap_validation.yaml is bootstrap.yaml's first stages with shorter budgets, and nothing else.

    Allowed differences: per-stage max_timesteps / anneal_horizon (no larger
    than the canonical ones), eval.eval_freq, and curriculum.max_retries.
    Compared as the runner resolves them (``bootstrap.resolve_config``): the
    padding is derived from the stage maps, and the slice's maps are all 6x6,
    so two identical env blocks could still train on different observations.
    """
    canonical = bootstrap.resolve_config(load_config(BOOTSTRAP))
    probe = bootstrap.resolve_config(load_config(BOOTSTRAP_SLICE))
    assert (probe.algorithm, probe.seed) == (canonical.algorithm, canonical.seed)
    assert dataclasses.asdict(probe.env) == dataclasses.asdict(canonical.env)
    assert probe.env.pad_to_size == canonical.env.pad_to_size == (10, 12)
    assert dataclasses.asdict(probe.ppo) == dataclasses.asdict(canonical.ppo)
    assert _without(probe.eval, "eval_freq") == _without(canonical.eval, "eval_freq")
    assert probe.eval.eval_freq <= canonical.eval.eval_freq
    assert _without(probe.curriculum, "stages", "max_retries") == _without(canonical.curriculum, "stages", "max_retries")
    n = len(probe.curriculum.stages)
    assert 0 < n < len(canonical.curriculum.stages)
    for mine, theirs in zip(probe.curriculum.stages, canonical.curriculum.stages[:n], strict=True):
        budget = ("max_timesteps", "anneal_horizon")
        assert _without(mine, *budget) == _without(theirs, *budget), mine.name
        assert mine.max_timesteps <= theirs.max_timesteps, mine.name
        assert mine.resolve_horizon() <= theirs.resolve_horizon(), mine.name


@pytest.mark.parametrize(
    ("self_play", "curriculum"),
    [(SELF_PLAY, BOOTSTRAP), (SELF_PLAY_PHASE_B, BOOTSTRAP_PHASE_B)],
    ids=["self_play", "self_play_phase_b"],
)
def test_self_play_trains_the_bootstrap_mdp(self_play, curriculum):
    """Each self-play config's env and policy match its curriculum's, so that curriculum's checkpoint continues there."""
    sp, boot = load_config(self_play), load_config(curriculum)
    for name in (
        "reward_config",
        "action_space_type",
        "max_flat_actions",
        "flat_action_version",
        "max_actions_per_turn",
        "enabled_units",
        "fog_of_war",
        "engine_overrides",
        "gold_scale",
        "turn_scale",
        "unit_count_scale",
        "per_turn_potential",
        "include_action_descriptors",
    ):
        assert getattr(sp.env, name) == getattr(boot.env, name), f"env.{name}"
    assert sp.env.pad_to_size == bootstrap._resolve_curriculum_pad_size(boot)
    assert (sp.ppo.policy, sp.ppo.policy_kwargs) == (boot.ppo.policy, boot.ppo.policy_kwargs)
    # The checkpoint's critic was trained for these returns.
    assert sp.ppo.turn_discounting == boot.ppo.turn_discounting
    # Potential shaping is policy-invariant only for the trainer's own gamma.
    assert sp.ppo.gamma == boot.ppo.gamma
    # The map and its game clock are the curriculum's.
    clocks = {s.map_file: s.resolve_max_turns(boot.env) for s in boot.curriculum.stages}
    assert sp.env.map_file in clocks and sp.env.max_turns == clocks[sp.env.map_file]
    # The pool actually fills: a snapshot's gate counts wins against a near copy of itself.
    assert sp.self_play.use_opponent_pool and 0.0 < sp.self_play.latest_opponent_prob < 1.0
    assert sp.self_play.min_win_rate_for_pool < 0.5


def test_self_play_phase_b_changes_only_what_phase_b_changes():
    base, phase_b = config_field_values(load_config(SELF_PLAY)), config_field_values(load_config(SELF_PLAY_PHASE_B))
    assert {path for path, value in phase_b.items() if value != base[path]} == {
        "env.per_turn_potential",
        "env.include_action_descriptors",
        "env.reward_config",
        "ppo.policy",
        "ppo.policy_kwargs",
        "ppo.turn_discounting",
    }
