"""
Reinforcement Learning module for the strategy game.

This module provides:
- StrategyGameEnv: Gymnasium environment for the tactical strategy game
- Action masking utilities for efficient training with MaskablePPO
- Self-play utilities for training agents against themselves
- AlphaZero: dual-head network + MCTS for planning-based RL
- Helper functions for creating single and vectorized environments
"""

from reinforcetactics.rl.alphazero_net import AlphaZeroNet
from reinforcetactics.rl.alphazero_trainer import AlphaZeroTrainer, ReplayBuffer
from reinforcetactics.rl.bootstrap import (
    load_curriculum_train_records,
    make_stage_env,
    record_curriculum_replays,
    run_final_sanity_eval,
    snapshot_stage_checkpoints,
)
from reinforcetactics.rl.evaluation import evaluate_model
from reinforcetactics.rl.gym_env import StrategyGameEnv
from reinforcetactics.rl.imitation import (
    BC_PENDING_MARKER,
    BCStats,
    Demonstration,
    DemonstrationDataset,
    DemonstrationScenario,
    EpisodeOutcome,
    ScenarioStats,
    behavior_clone,
    build_bc_warmstart_for_config,
    collect_demonstrations,
    collect_demonstrations_multi,
    evaluate_bc_against_bot_ladder,
    format_scenario_stats_table,
    load_scenarios_from_yaml,
    make_warm_started_model,
    record_episode,
    run_bc_sanity_eval,
    save_bc_diagnostics,
)
from reinforcetactics.rl.masking import (
    ActionMaskedEnv,
    make_maskable_env,
    make_maskable_vec_env,
    validate_action_mask,
)
from reinforcetactics.rl.mcts import MCTS
from reinforcetactics.rl.runtime import resolve_policy_kwargs
from reinforcetactics.rl.saved_policy import (
    checkpoint_has_action_descriptors,
    load_saved_policy,
)
from reinforcetactics.rl.self_play import (
    OpponentPool,
    SelfPlayCallback,
    SelfPlayEnv,
    make_self_play_env,
    make_self_play_vec_env,
)

__all__ = [
    # Core environment
    "StrategyGameEnv",
    # Action masking
    "ActionMaskedEnv",
    "make_maskable_env",
    "make_maskable_vec_env",
    "validate_action_mask",
    # Evaluation
    "evaluate_model",
    # Saved policy loading
    "checkpoint_has_action_descriptors",
    "load_saved_policy",
    # Self-play
    "SelfPlayEnv",
    "OpponentPool",
    "SelfPlayCallback",
    "make_self_play_env",
    "make_self_play_vec_env",
    # AlphaZero
    "AlphaZeroNet",
    "MCTS",
    "AlphaZeroTrainer",
    "ReplayBuffer",
    # Imitation / BC warm-start
    "BC_PENDING_MARKER",
    "BCStats",
    "Demonstration",
    "DemonstrationDataset",
    "DemonstrationScenario",
    "EpisodeOutcome",
    "ScenarioStats",
    "behavior_clone",
    "build_bc_warmstart_for_config",
    "collect_demonstrations",
    "collect_demonstrations_multi",
    "evaluate_bc_against_bot_ladder",
    "format_scenario_stats_table",
    "load_scenarios_from_yaml",
    "make_warm_started_model",
    "record_episode",
    "run_bc_sanity_eval",
    "save_bc_diagnostics",
    # Curriculum stage helpers
    "load_curriculum_train_records",
    "make_stage_env",
    "record_curriculum_replays",
    "resolve_policy_kwargs",
    "run_final_sanity_eval",
    "snapshot_stage_checkpoints",
]
