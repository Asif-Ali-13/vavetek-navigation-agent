"""Provider-neutral contract for structured application events."""

from collections.abc import Mapping
from typing import Protocol


class EventSink(Protocol):
    """Receive safe structured events without owning application behavior."""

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
        """Append one event; implementations should not mutate supplied details."""
        ...
