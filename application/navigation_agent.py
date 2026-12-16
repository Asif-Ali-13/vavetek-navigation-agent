"""Bounded LLM coordination for deterministic navigation tools."""

from collections.abc import Mapping
import json
import uuid

from application.interfaces.event_sink import EventSink
from application.interfaces.llm_client import LLMClient
from application.llm_contracts import LLMMessage, LLMRole, ToolResult
from application.navigation_orchestrator import NavigationOrchestrator
from application.navigation_tool_executor import (
    NAVIGATION_TOOLS,
    NavigationToolExecutor,
)
from application.planning_limits import (
    DEFAULT_LLM_INTERACTION_LIMIT,
    MAX_LLM_INTERACTION_LIMIT,
    MAX_TOOL_CALL_RETRIES,
)
from application.result_builder import ResultBuilder
from application.result_models import (
    FinalNavigationResult,
    RequestContext,
    ResultErrorCode,
)
from domain.exceptions import DomainValidationError
from domain.models.scene import Scene

_SYSTEM_PROMPT = """You coordinate a 3D navigation request using only the supplied tools.
First call interpret_request. Then use request_next_batch to obtain candidates and
validation evidence, and inspect_planning when useful. Ask for more batches only
when the evidence warrants it. Call finish_planning to finalize through deterministic
selection. Never invent coordinates, geometry, metrics, route rankings, or a
recommendation. The scene already defines the start and destination coordinates.
The requested route count is intent; the result contract may return up to three
routes. An empty batch is not proof of infeasibility."""


class NavigationAgent:
    """Run a bounded tool-calling conversation and return a deterministic result."""

    def __init__(
        self,
        llm_client: LLMClient,
        navigation_orchestrator: NavigationOrchestrator,
        *,
        result_builder: ResultBuilder | None = None,
        interaction_limit: int = DEFAULT_LLM_INTERACTION_LIMIT,
        event_sink: EventSink | None = None,
        scene_references: Mapping[str, Scene] | None = None,
    ) -> None:
        if llm_client is None:
            raise DomainValidationError("An LLMClient is required.")
        if navigation_orchestrator is None:
            raise DomainValidationError("A NavigationOrchestrator is required.")
        if (
            isinstance(interaction_limit, bool)
            or not isinstance(interaction_limit, int)
            or not 1 <= interaction_limit <= MAX_LLM_INTERACTION_LIMIT
        ):
            raise DomainValidationError(
                f"interaction_limit must be between 1 and "
                f"{MAX_LLM_INTERACTION_LIMIT}."
            )
        self._llm_client = llm_client
        self._navigation_orchestrator = navigation_orchestrator
        self._result_builder = (
            result_builder if result_builder is not None else ResultBuilder()
        )
        self._interaction_limit = interaction_limit
        self._event_sink = event_sink
        self._scene_references = self._validated_references(scene_references)
        self._effective_scene: Scene | None = None

    @property
    def effective_scene(self) -> Scene | None:
        """Return the validated scene with accepted updates from the last run."""
        return self._effective_scene

    def run(
        self,
        request: str,
        scene: Scene,
        *,
        correlation_id: str | None = None,
    ) -> FinalNavigationResult:
        """Interpret, plan, and finalize one request within explicit limits."""
        if not isinstance(scene, Scene):
            raise DomainValidationError("NavigationAgent requires a validated Scene.")
        if correlation_id is None:
            correlation_id = uuid.uuid4().hex
        elif not isinstance(correlation_id, str) or not correlation_id.strip():
            raise DomainValidationError("correlation_id must be a non-empty string.")
        self._effective_scene = scene
        safe_request = request if isinstance(request, str) else ""
        context = RequestContext(safe_request, scene.id, scene.preference)
        executor = NavigationToolExecutor(
            scene,
            self._navigation_orchestrator,
            context,
            self._result_builder,
            event_sink=self._event_sink,
            correlation_id=correlation_id,
        )
        if not isinstance(request, str) or not request.strip():
            return executor.fail(
                ResultErrorCode.MALFORMED_INPUT,
                "The navigation request must be a non-empty string.",
            )

        messages = [
            LLMMessage(LLMRole.SYSTEM, self._system_prompt()),
            LLMMessage(LLMRole.USER, request),
        ]
        seen_call_ids: set[str] = set()
        failed_tool_calls = 0

        for _ in range(self._interaction_limit):
            interaction_number = len(
                [
                    message
                    for message in messages
                    if message.role is LLMRole.ASSISTANT
                ]
            ) + 1
            self._emit(
                "llm_request_started",
                correlation_id,
                scene.id,
                details={"interaction_number": interaction_number},
            )
            try:
                assistant_message = self._llm_client.complete(
                    tuple(messages), NAVIGATION_TOOLS
                )
            except RuntimeError:
                self._emit(
                    "llm_request_failed",
                    correlation_id,
                    scene.id,
                    success=False,
                )
                return executor.fail(
                    ResultErrorCode.LLM_FAILURE,
                    "The LLM provider request failed.",
                )

            if (
                not isinstance(assistant_message, LLMMessage)
                or assistant_message.role is not LLMRole.ASSISTANT
            ):
                self._emit(
                    "llm_response_invalid",
                    correlation_id,
                    scene.id,
                    success=False,
                )
                return executor.fail(
                    ResultErrorCode.LLM_FAILURE,
                    "The LLM returned an invalid assistant message.",
                )
            if not assistant_message.tool_calls:
                self._emit(
                    "llm_response_received",
                    correlation_id,
                    scene.id,
                    success=True,
                    details={"tool_call_count": 0, "has_text": bool(assistant_message.content)},
                )
                if (
                    assistant_message.content is None
                    or not assistant_message.content.strip()
                ):
                    return executor.fail(
                        ResultErrorCode.LLM_FAILURE,
                        "The LLM returned an empty assistant response.",
                    )
                if executor.attempts_used == 0:
                    return executor.fail(
                        ResultErrorCode.LLM_FAILURE,
                        "The LLM returned without completing a planning attempt.",
                    )
                return executor.finalize()

            messages.append(assistant_message)
            self._emit(
                "llm_response_received",
                correlation_id,
                scene.id,
                success=True,
                details={
                    "tool_call_count": len(assistant_message.tool_calls),
                    "has_text": bool(assistant_message.content),
                },
            )
            for call in assistant_message.tool_calls:
                if call.call_id in seen_call_ids:
                    return executor.fail(
                        ResultErrorCode.LLM_FAILURE,
                        "The LLM repeated a tool-call ID; the duplicate was not run.",
                    )
                seen_call_ids.add(call.call_id)
                tool_result = executor.execute(call)
                self._effective_scene = executor.effective_scene
                messages.append(
                    LLMMessage(
                        LLMRole.TOOL,
                        self._tool_result_content(tool_result),
                        tool_call_id=call.call_id,
                    )
                )
                if tool_result.is_error:
                    failed_tool_calls += 1
                    if failed_tool_calls > MAX_TOOL_CALL_RETRIES:
                        self._emit(
                            "tool_retry_limit_reached",
                            correlation_id,
                            scene.id,
                            tool_name=self._safe_tool_name(call.name),
                            success=False,
                            details={
                                "max_retries": MAX_TOOL_CALL_RETRIES,
                            },
                        )
                        return executor.fail(
                            ResultErrorCode.TOOL_FAILURE,
                            "The bounded tool-retry limit was reached.",
                        )
                    self._emit(
                        "tool_retry",
                        correlation_id,
                        scene.id,
                        tool_name=self._safe_tool_name(call.name),
                        success=False,
                        details={
                            "retry_number": failed_tool_calls,
                            "max_retries": MAX_TOOL_CALL_RETRIES,
                        },
                    )

            if executor.final_result is not None:
                return executor.final_result
            if executor.planning_budget_exhausted:
                if executor.attempts_used == 0:
                    return executor.fail(
                        ResultErrorCode.LLM_FAILURE,
                        "The LLM interaction limit was reached before planning completed.",
                    )
                return executor.finalize()

        return executor.finalize()

    def _system_prompt(self) -> str:
        if not self._scene_references:
            return _SYSTEM_PROMPT
        references = {
            name: {
                "max_altitude": scene.max_altitude,
                "max_distance": scene.max_distance,
                "clearance": scene.clearance,
                "preference": scene.preference,
                "obstacles": [
                    {
                        "id": obstacle.obstacle_id,
                        "min": obstacle.min_point.to_json_array(),
                        "max": obstacle.max_point.to_json_array(),
                    }
                    for obstacle in scene.obstacles
                ],
            }
            for name, scene in self._scene_references.items()
        }
        catalog = json.dumps(
            references, ensure_ascii=False, allow_nan=False, sort_keys=True
        )
        return (
            f"{_SYSTEM_PROMPT}\n\n"
            "When the user explicitly names a reference case, use only the "
            "requested constraint values from this catalogue. Do not copy its "
            "start, goal, or bounds into the active scene. For obstacle changes, "
            "provide the complete obstacle array to interpret_request.\n"
            f"Reference cases: {catalog}"
        )

    @staticmethod
    def _validated_references(
        references: Mapping[str, Scene] | None,
    ) -> dict[str, Scene]:
        if references is None:
            return {}
        if not isinstance(references, Mapping):
            raise DomainValidationError("scene_references must be a mapping.")
        copied = dict(references)
        if any(
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(scene, Scene)
            for name, scene in copied.items()
        ):
            raise DomainValidationError(
                "scene_references must map non-empty names to validated Scenes."
            )
        return copied

    def _emit(
        self,
        event: str,
        correlation_id: str,
        scene_id: str | None,
        *,
        tool_name: str | None = None,
        success: bool | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        if self._event_sink is not None:
            self._event_sink.emit(
                event,
                correlation_id=correlation_id,
                scene_id=scene_id,
                tool_name=tool_name,
                success=success,
                details=details,
            )

    @staticmethod
    def _safe_tool_name(name: str) -> str:
        if any(tool.name == name for tool in NAVIGATION_TOOLS):
            return name
        return "unknown"

    @staticmethod
    def _tool_result_content(result: ToolResult) -> str:
        """Encode frozen JSON mappings as tool-message text without mutating them."""
        content = result.content
        return json.dumps(
            content,
            default=NavigationAgent._json_default,
            allow_nan=False,
            separators=(",", ":"),
        )

    @staticmethod
    def _json_default(value: object) -> object:
        if isinstance(value, Mapping):
            return dict(value)
        raise TypeError("Tool result content is not JSON-compatible.")
