"""Tests for LLM prompt system."""

import pytest

from reinforcetactics.game.llm_prompts import (
    DEFAULT_PROMPT,
    PROMPT_BASIC,
    PROMPT_REGISTRY,
    PROMPT_STRATEGIC,
    PROMPT_TWO_PHASE_EXECUTE,
    PROMPT_TWO_PHASE_PLAN,
    get_prompt,
    list_prompts,
    register_prompt,
)


class TestPromptRegistry:
    """Tests for prompt registry functions."""

    def test_get_prompt_basic(self):
        """get_prompt('basic') returns PROMPT_BASIC."""
        assert get_prompt("basic") is PROMPT_BASIC

    def test_get_prompt_strategic(self):
        """get_prompt('strategic') returns PROMPT_STRATEGIC."""
        assert get_prompt("strategic") is PROMPT_STRATEGIC

    def test_get_prompt_two_phase_plan(self):
        """get_prompt returns two-phase plan prompt."""
        assert get_prompt("two_phase_plan") is PROMPT_TWO_PHASE_PLAN

    def test_get_prompt_two_phase_execute(self):
        """get_prompt returns two-phase execute prompt."""
        assert get_prompt("two_phase_execute") is PROMPT_TWO_PHASE_EXECUTE

    def test_get_prompt_unknown_raises(self):
        """get_prompt raises ValueError for unknown prompt name."""
        with pytest.raises(ValueError, match="Unknown prompt"):
            get_prompt("nonexistent")

    def test_list_prompts(self):
        """list_prompts returns all registered prompt names."""
        names = list_prompts()
        assert "basic" in names
        assert "strategic" in names
        assert "two_phase_plan" in names
        assert "two_phase_execute" in names

    def test_register_prompt(self):
        """register_prompt adds a custom prompt."""
        register_prompt("test_custom", "Custom prompt text")
        assert get_prompt("test_custom") == "Custom prompt text"
        # Cleanup
        del PROMPT_REGISTRY["test_custom"]

    def test_default_prompt_is_basic(self):
        """DEFAULT_PROMPT should be PROMPT_BASIC."""
        assert DEFAULT_PROMPT is PROMPT_BASIC


class TestPromptContent:
    """Tests for prompt content correctness."""

    def test_basic_prompt_contains_game_rules(self):
        """Basic prompt should contain key game information."""
        assert "GAME OBJECTIVE" in PROMPT_BASIC
        assert "UNIT TYPES" in PROMPT_BASIC
        assert "AVAILABLE ACTIONS" in PROMPT_BASIC
        assert "COMBAT RULES" in PROMPT_BASIC

    def test_strategic_prompt_contains_tactical_planning(self):
        """Strategic prompt should contain multi-step tactical planning."""
        assert "MULTI-STEP TACTICAL PLANNING" in PROMPT_STRATEGIC
        assert "ELIMINATION" in PROMPT_STRATEGIC
        assert "ACTION ORDERING" in PROMPT_STRATEGIC

    def test_two_phase_plan_contains_planning_sections(self):
        """Two-phase plan prompt should contain planning-specific sections."""
        assert "STRATEGIC PLANNING" in PROMPT_TWO_PHASE_PLAN
        assert "IMMEDIATE OPPORTUNITIES" in PROMPT_TWO_PHASE_PLAN
        assert "situation_assessment" in PROMPT_TWO_PHASE_PLAN

    def test_two_phase_execute_contains_plan_placeholder(self):
        """Two-phase execute prompt should contain {plan} placeholder."""
        assert "{plan}" in PROMPT_TWO_PHASE_EXECUTE
