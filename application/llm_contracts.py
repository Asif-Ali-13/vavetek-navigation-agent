"""Provider-neutral, immutable contracts for LLM and tool interactions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import math
from numbers import Real
from types import MappingProxyType

from domain.exceptions import DomainValidationError
from domain.models.obstacle import Obstacle


class LLMRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


def _non_empty_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DomainValidationError(f"{field_name} must be a non-empty string.")
    return value


def _freeze_json(value: object, ancestors: set[int] | None = None) -> object:
    """Copy JSON-compatible values into recursively immutable containers."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise DomainValidationError("JSON numbers must be finite.")
        return value

    if ancestors is None:
        ancestors = set()
    if isinstance(value, Mapping):
        identity = id(value)
        if identity in ancestors:
            raise DomainValidationError("JSON payloads cannot contain cycles.")
        if any(not isinstance(key, str) for key in value):
            raise DomainValidationError("JSON object keys must be strings.")
        ancestors.add(identity)
        try:
            return MappingProxyType(
                {key: _freeze_json(item, ancestors) for key, item in value.items()}
            )
        finally:
            ancestors.remove(identity)

    if isinstance(value, (list, tuple)):
        identity = id(value)
        if identity in ancestors:
            raise DomainValidationError("JSON payloads cannot contain cycles.")
        ancestors.add(identity)
        try:
            return tuple(_freeze_json(item, ancestors) for item in value)
        finally:
            ancestors.remove(identity)

    raise DomainValidationError(
        "Tool payloads must contain only JSON-compatible values."
    )


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Provider-independent description of an allow-listed tool."""

    name: str
    description: str
    parameters_schema: Mapping[str, object]

    def __post_init__(self) -> None:
        _non_empty_string(self.name, "Tool name")
        if not isinstance(self.description, str):
            raise DomainValidationError("Tool description must be a string.")
        if not isinstance(self.parameters_schema, Mapping):
            raise DomainValidationError("Tool parameters_schema must be a mapping.")
        frozen_schema = _freeze_json(self.parameters_schema)
        object.__setattr__(self, "parameters_schema", frozen_schema)


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One LLM-requested tool invocation with frozen JSON arguments."""

    call_id: str
    name: str
    arguments: Mapping[str, object]

    def __post_init__(self) -> None:
        _non_empty_string(self.call_id, "Tool call ID")
        _non_empty_string(self.name, "Tool name")
        if not isinstance(self.arguments, Mapping):
            raise DomainValidationError("Tool arguments must be a mapping.")
        frozen_arguments = _freeze_json(self.arguments)
        object.__setattr__(self, "arguments", frozen_arguments)


@dataclass(frozen=True, slots=True)
class ToolResult:
    """A tool response correlated to its request and explicitly marked on failure."""

    call_id: str
    content: object
    is_error: bool = False

    def __post_init__(self) -> None:
        _non_empty_string(self.call_id, "Tool result call ID")
        if not isinstance(self.is_error, bool):
            raise DomainValidationError("Tool result is_error must be a boolean.")
        object.__setattr__(self, "content", _freeze_json(self.content))


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """Provider-neutral conversation message, including optional tool calls."""

    role: LLMRole
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.role, LLMRole):
            raise DomainValidationError("LLM message role is invalid.")
        if self.content is not None and not isinstance(self.content, str):
            raise DomainValidationError("LLM message content must be a string or None.")
        if isinstance(self.tool_calls, (str, bytes, bytearray)) or not isinstance(
            self.tool_calls, Sequence
        ):
            raise DomainValidationError("LLM message tool_calls must be a sequence.")
        calls = tuple(self.tool_calls)
        if any(not isinstance(call, ToolCall) for call in calls):
            raise DomainValidationError("LLM message calls must be ToolCall instances.")
        object.__setattr__(self, "tool_calls", calls)

        if calls and self.role is not LLMRole.ASSISTANT:
            raise DomainValidationError("Only assistant messages may contain tool calls.")
        if self.role is LLMRole.TOOL:
            _non_empty_string(self.tool_call_id, "Tool message call ID")
        elif self.tool_call_id is not None:
            raise DomainValidationError(
                "Only tool messages may contain a tool_call_id."
            )


@dataclass(frozen=True, slots=True)
class ConstraintUpdate:
    """Explicit changes to a scene; None means retain the current value."""

    preference: str | None = None
    max_altitude: float | None = None
    max_distance: float | None = None
    clearance: float | None = None
    obstacles: tuple[Obstacle, ...] | None = None

    def __post_init__(self) -> None:
        if self.preference is not None and self.preference not in (
            "shortest",
            "clearance",
        ):
            raise DomainValidationError(
                "preference must be shortest, clearance, or None."
            )
        for field_name in ("max_altitude", "max_distance", "clearance"):
            value = getattr(self, field_name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise DomainValidationError(
                    f"{field_name} must be a finite number or None."
                )
            try:
                finite = math.isfinite(float(value))
            except OverflowError:
                finite = False
            if not finite:
                raise DomainValidationError(
                    f"{field_name} must be a finite number or None."
                )
        if self.obstacles is not None:
            if isinstance(self.obstacles, (str, bytes, bytearray)) or not isinstance(
                self.obstacles, Sequence
            ):
                raise DomainValidationError("obstacles must be a sequence or None.")
            obstacles = tuple(self.obstacles)
            if any(not isinstance(item, Obstacle) for item in obstacles):
                raise DomainValidationError(
                    "obstacles must contain only Obstacle instances."
                )
            object.__setattr__(self, "obstacles", obstacles)


@dataclass(frozen=True, slots=True)
class RequestInterpretation:
    """Structured goal, route count, and requested constraint changes."""

    goal: str
    requested_route_count: int
    constraints: ConstraintUpdate

    def __post_init__(self) -> None:
        _non_empty_string(self.goal, "Request goal")
        if (
            isinstance(self.requested_route_count, bool)
            or not isinstance(self.requested_route_count, int)
            or not 1 <= self.requested_route_count <= 3
        ):
            raise DomainValidationError(
                "requested_route_count must be an integer from one to three."
            )
        if not isinstance(self.constraints, ConstraintUpdate):
            raise DomainValidationError("constraints must be a ConstraintUpdate.")
