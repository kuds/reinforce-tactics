"""Application runtime: pygame game session, input handling, bot wiring."""

from reinforcetactics.app.action_executor import (
    ActionExecutionResult,
    finish_unit_action,
    resolve_action_menu_result,
    run_unit_action,
)
from reinforcetactics.app.bot_factory import create_bot, create_bots_from_config
from reinforcetactics.app.game_loop import (
    GameSession,
    load_saved_game,
    managed_display_session,
    start_new_game,
    watch_replay,
)
from reinforcetactics.app.input_handler import InputHandler

__all__ = [
    "ActionExecutionResult",
    "create_bot",
    "create_bots_from_config",
    "finish_unit_action",
    "resolve_action_menu_result",
    "run_unit_action",
    "InputHandler",
    "GameSession",
    "managed_display_session",
    "start_new_game",
    "load_saved_game",
    "watch_replay",
]
