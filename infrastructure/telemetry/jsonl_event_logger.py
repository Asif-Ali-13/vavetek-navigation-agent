"""Append-only strict JSON Lines event logger."""

from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path

_SENSITIVE_DETAIL_KEYS = ("api_key", "authorization", "password", "secret", "token")


def _validate_detail_keys(value: object, ancestors: set[int]) -> None:
    if isinstance(value, Mapping):
        identity = id(value)
        if identity in ancestors:
            raise ValueError("details cannot contain circular references.")
        ancestors.add(identity)
        try:
            for key, nested in value.items():
                if not isinstance(key, str):
                    raise ValueError("detail keys must be strings.")
                if any(sensitive in key.casefold() for sensitive in _SENSITIVE_DETAIL_KEYS):
                    raise ValueError("Sensitive detail keys cannot be logged.")
                _validate_detail_keys(nested, ancestors)
        finally:
            ancestors.remove(identity)
    elif isinstance(value, (list, tuple)):
        identity = id(value)
        if identity in ancestors:
            raise ValueError("details cannot contain circular references.")
        ancestors.add(identity)
        try:
            for nested in value:
                _validate_detail_keys(nested, ancestors)
        finally:
            ancestors.remove(identity)


class JsonlEventLogger:
    """Append compact, UTC-stamped structured events to a JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def emit(
        self,
        event: str,
        *,
        correlation_id: str,
        scene_id: str | None = None,
        attempt_number: int | None = None,
        tool_name: str | None = None,
        success: bool | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        if not isinstance(event, str) or not event.strip():
            raise ValueError("event must be a non-empty string.")
        if not isinstance(correlation_id, str) or not correlation_id.strip():
            raise ValueError("correlation_id must be a non-empty string.")
        if details is not None:
            if not isinstance(details, Mapping):
                raise ValueError("details must be a mapping or None.")
            _validate_detail_keys(details, set())
        record: dict[str, object] = {
            "timestamp_utc": datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "event": event,
            "correlation_id": correlation_id,
        }
        if scene_id is not None:
            record["scene_id"] = scene_id
        if attempt_number is not None:
            record["attempt_number"] = attempt_number
        if tool_name is not None:
            record["tool_name"] = tool_name
        if success is not None:
            record["success"] = success
        if details is not None:
            record["details"] = dict(details)

        encoded = json.dumps(
            record, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
            stream.write("\n")
