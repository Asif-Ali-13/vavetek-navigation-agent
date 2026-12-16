"""Strict conversion of immutable contract values to standard JSON values."""

from collections.abc import Mapping, Sequence
import json
import math

from infrastructure.llm.errors import LLMRequestError


def to_json_compatible(
    value: object, _ancestors: set[int] | None = None
) -> object:
    """Recursively thaw immutable mappings and sequences without mutating them."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LLMRequestError("JSON payload numbers must be finite.")
        return value

    if _ancestors is None:
        _ancestors = set()
    if isinstance(value, Mapping):
        identity = id(value)
        if identity in _ancestors:
            raise LLMRequestError("JSON payloads cannot contain cycles.")
        if any(not isinstance(key, str) for key in value):
            raise LLMRequestError("JSON object keys must be strings.")
        _ancestors.add(identity)
        try:
            return {
                key: to_json_compatible(item, _ancestors)
                for key, item in value.items()
            }
        finally:
            _ancestors.remove(identity)

    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        identity = id(value)
        if identity in _ancestors:
            raise LLMRequestError("JSON payloads cannot contain cycles.")
        _ancestors.add(identity)
        try:
            return [to_json_compatible(item, _ancestors) for item in value]
        finally:
            _ancestors.remove(identity)

    raise LLMRequestError(
        "Payload contains a value that is not JSON-compatible."
    )


def strict_json_dumps(value: object) -> str:
    """Convert and serialize a value using strict JSON number handling."""
    compatible = to_json_compatible(value)
    try:
        return json.dumps(compatible, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise LLMRequestError("Payload cannot be serialized as strict JSON.") from exc


def strict_json_loads(value: str) -> object:
    """Parse JSON while rejecting JavaScript NaN and infinity extensions."""
    def reject_constant(constant: str) -> object:
        raise ValueError(f"Invalid JSON numeric constant: {constant}.")

    return json.loads(value, parse_constant=reject_constant)
