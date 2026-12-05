"""Difficulty levels for human opponents, independent of historical training bots."""

from reinforcetactics.game.bot import AdvancedBot, MasterBot, MediumBot, SimpleBot


class BeginnerDifficultyBot(SimpleBot):
    """Recruit and capture using the basic scripted strategy."""


class MediumDifficultyBot(MediumBot):
    """Coordinate attacks, assign capture targets, and protect friendly structures."""


class AdvancedDifficultyBot(AdvancedBot):
    """Maintain a frontline and recruit again after units vacate production buildings."""

    FRONTLINE_WARRIOR_TARGET = 2

    def _purchase_targets(self, unit_counts: dict[str, int]) -> dict[str, float]:
        targets = super()._purchase_targets(unit_counts)
        if "W" in targets and unit_counts["W"] < self.FRONTLINE_WARRIOR_TARGET:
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

    FRONTLINE_WARRIOR_TARGET = 5
