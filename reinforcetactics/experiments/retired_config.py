"""Config keys that were removed from the schema but still appear in old records (stdlib only).

``resolved_config.yaml`` is a full dump of the config a run started with, and
the loaders reject unknown keys. Removing a field from a config dataclass
would therefore make every existing run directory unreadable: resume,
checkpoint evaluation and saved-policy loading all re-read that file. This
table is the one place a removed key is listed, so that

* ``reinforcetactics.rl.config`` drops it when loading (silently when the
  recorded value was inert, with an error that says what to do otherwise), and
* ``run_summary.replicate_differences`` does not report a run recorded before
  the removal and one recorded after it as different configurations.

It lives under ``experiments`` (not ``rl``) because the aggregator must stay
importable without torch, and ``rl`` may import ``experiments`` but not the
other way round.

Adding an entry: ``scope`` is the section name (``"ppo"``, ``"logging"``, ...),
``STAGE_SCOPE`` for a key of a curriculum stage (and of
``curriculum.stage_defaults``), or ``TOP_LEVEL_SCOPE``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

STAGE_SCOPE = "curriculum.stages[]"
TOP_LEVEL_SCOPE = ""


class _AnyValue:
    """Marker for ``RetiredKey.inert``: every recorded value is dropped silently."""

    def __repr__(self) -> str:
        return "ANY_VALUE"


ANY_VALUE = _AnyValue()


@dataclass(frozen=True)
class RetiredKey:
    """A key that left the schema.

    ``inert`` holds the values that changed nothing when the key existed
    (its default, or "feature off"): a record carrying one of them loads as
    if the key were absent. ``ANY_VALUE`` accepts whatever was recorded, for
    a key that no reader ever acted on. Any other value is an error whose
    message ends with ``hint``.
    """

    inert: tuple[Any, ...] | _AnyValue
    removed: str
    hint: str

    def is_inert(self, value: Any) -> bool:
        if isinstance(self.inert, _AnyValue):
            return True
        # ``0`` and ``0.0`` and ``False`` compare equal; keep bools apart so
        # ``False`` is not accepted where only ``0.0`` is inert.
        return any(value == v and isinstance(value, bool) == isinstance(v, bool) for v in self.inert)


# scope -> key -> RetiredKey. Keep entries for as long as run directories
# written before the removal may still be resumed, evaluated or summarized.
RETIRED_CONFIG_KEYS: dict[str, dict[str, RetiredKey]] = {}


def retired_keys(scope: str) -> Mapping[str, RetiredKey]:
    """The retired keys of one scope (empty when it has none)."""
    return RETIRED_CONFIG_KEYS.get(scope, {})


def drop_retired(scope: str, raw: Mapping[str, Any], *, where: str) -> dict[str, Any]:
    """``raw`` without the retired keys of ``scope``.

    Raises ``ValueError`` for a retired key whose value is not inert: the
    record asks for behaviour that no longer exists, and loading it as if the
    key were absent would silently run something else.
    """
    retired = retired_keys(scope)
    if not retired:
        return dict(raw)
    out: dict[str, Any] = {}
    for key, value in raw.items():
        entry = retired.get(key) if isinstance(key, str) else None
        if entry is None:
            out[key] = value
        elif not entry.is_inert(value):
            raise ValueError(f"{where}.{key} = {value!r}: this option was removed ({entry.removed}). {entry.hint}")
    return out


def strip_retired(config: Mapping[str, Any]) -> dict[str, Any]:
    """A resolved-config dict without any retired key, whatever its value.

    For comparing records, not for loading them: nothing is validated and
    nothing raises. Sections, ``curriculum.stage_defaults`` and every stage
    are covered; anything that is not a mapping is returned as it is.
    """
    out: dict[str, Any] = {}
    top = retired_keys(TOP_LEVEL_SCOPE)
    stage_retired = retired_keys(STAGE_SCOPE)
    for name, section in config.items():
        if name in top:
            continue
        if not isinstance(section, Mapping):
            out[name] = section
            continue
        retired = retired_keys(name) if isinstance(name, str) else {}
        cleaned = {k: v for k, v in section.items() if k not in retired}
        if name == "curriculum":
            defaults = cleaned.get("stage_defaults")
            if isinstance(defaults, Mapping):
                cleaned["stage_defaults"] = {k: v for k, v in defaults.items() if k not in stage_retired}
            stages = cleaned.get("stages")
            if isinstance(stages, list):
                cleaned["stages"] = [
                    {k: v for k, v in s.items() if k not in stage_retired} if isinstance(s, Mapping) else s for s in stages
                ]
        out[name] = cleaned
    return out
