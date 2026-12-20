"""rl.evaluation writes eval rows under the schema names experiments.artifacts holds for the readers."""

from pathlib import Path

from reinforcetactics.experiments import artifacts
from reinforcetactics.rl import evaluation


def test_the_writer_uses_the_readers_names():
    """evaluation.py kept its own copy of the capture types; run_summary reads artifacts.CAPTURE_TYPES.

    A structure type added to one copy only would have been written under a
    key the summary never reads, or read from a key nothing writes.
    """
    assert evaluation.CAPTURE_TYPES is artifacts.CAPTURE_TYPES
    assert evaluation.END_REASONS is artifacts.END_REASONS
    assert evaluation.REWARD_COMPONENTS is artifacts.REWARD_COMPONENTS
    assert repr(artifacts.CAPTURE_TYPES) not in Path(evaluation.__file__).read_text(encoding="utf-8")
