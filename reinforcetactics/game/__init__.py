"""
Game mechanics module.
"""

# GameMechanics moved to reinforcetactics.core.mechanics (the engine layer);
# re-exported here so existing `from reinforcetactics.game import GameMechanics`
# imports keep working.
from reinforcetactics.core.mechanics import GameMechanics
from reinforcetactics.game.bot import NoopBot, RandomBot, SimpleBot
from reinforcetactics.game.bot_base import ABILITY_PROVIDERS, BaseBot, BotUnitMixin
from reinforcetactics.game.model_bot import ModelBot

__all__ = [
    "GameMechanics",
    "BaseBot",
    "BotUnitMixin",
    "ABILITY_PROVIDERS",
    "NoopBot",
    "RandomBot",
    "SimpleBot",
    "ModelBot",
]
