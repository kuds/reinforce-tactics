"""Difficulty levels for human opponents, independent of historical training bots."""

from reinforcetactics.core.legal_actions import can_afford
from reinforcetactics.game.bot import AdvancedBot, MasterBot, MediumBot, SimpleBot
from reinforcetactics.rules import DEFENCE_REDUCTION_PER_POINT


class BeginnerDifficultyBot(SimpleBot):
    """Recruit and capture using the basic scripted strategy."""


class MediumDifficultyBot(MediumBot):
    """Coordinate attacks, assign capture targets, and protect friendly structures."""


class AdvancedDifficultyBot(AdvancedBot):
    """Maintain a frontline and recruit again after units vacate production buildings."""

    FRONTLINE_TARGET = 2

    def _purchase_targets(self, unit_counts: dict[str, int]) -> dict[str, float]:
        targets = super()._purchase_targets(unit_counts)
        if "W" in targets and unit_counts["W"] < self.FRONTLINE_TARGET:
            # Raise the Warrior purchase priority for this recruitment pass.
            targets["W"] = 1.0
        return targets

    def move_and_act_units_enhanced(self):
        super().move_and_act_units_enhanced()
        if not self.game_state.game_over:
            # Units can vacate or capture a building after the normal recruitment phase.
            self.purchase_units_enhanced()


class MasterDifficultyBot(AdvancedDifficultyBot, MasterBot):
    """Field a larger frontline and use Master's threat and support tactics."""

    FRONTLINE_TARGET = 5

    def _purchase_targets(self, unit_counts: dict[str, int]) -> dict[str, float]:
        targets = super()._purchase_targets(unit_counts)
        if "W" in targets:
            return targets

        # Estimate how much damage a recruit can absorb per gold at this
        # game's prices. Let the normal support policy choose Clerics and Sorcerers.
        def durability_per_gold(unit_type: str) -> float:
            stats = self.game_state.unit_data[unit_type]
            damage_fraction = max(0.1, 1 - stats["defence"] * DEFENCE_REDUCTION_PER_POINT)
            return stats["health"] / damage_fraction / max(1, stats["cost"])

        candidates = [ut for ut in targets if ut not in ("C", "S") and can_afford(self.game_state, self.bot_player, ut)]
        if candidates:
            frontline = max(candidates, key=durability_per_gold)
            if unit_counts[frontline] < self.FRONTLINE_TARGET:
                targets[frontline] = 1.0
        return targets
