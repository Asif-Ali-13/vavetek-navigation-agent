"""Bounded LLM coordination for deterministic navigation tools."""

from collections.abc import Mapping
import json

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

    def run(self, request: str, scene: Scene) -> FinalNavigationResult:
        """Interpret, plan, and finalize one request within explicit limits."""
        if not isinstance(scene, Scene):
            raise DomainValidationError("NavigationAgent requires a validated Scene.")
        safe_request = request if isinstance(request, str) else ""
        context = RequestContext(safe_request, scene.id, scene.preference)
        executor = NavigationToolExecutor(
            scene,
            self._navigation_orchestrator,
            context,
            self._result_builder,
        )
        if not isinstance(request, str) or not request.strip():
            return executor.fail(
                ResultErrorCode.MALFORMED_INPUT,
                "The navigation request must be a non-empty string.",
            )

        messages = [
            LLMMessage(LLMRole.SYSTEM, _SYSTEM_PROMPT),
            LLMMessage(LLMRole.USER, request),
        ]
        seen_call_ids: set[str] = set()
        failed_tool_calls = 0

        for _ in range(self._interaction_limit):
            try:
                assistant_message = self._llm_client.complete(
                    tuple(messages), NAVIGATION_TOOLS
                )
            except RuntimeError:
                return executor.fail(
                    ResultErrorCode.LLM_FAILURE,
                    "The LLM provider request failed.",
                )

            if (
                not isinstance(assistant_message, LLMMessage)
                or assistant_message.role is not LLMRole.ASSISTANT
            ):
                return executor.fail(
                    ResultErrorCode.LLM_FAILURE,
                    "The LLM returned an invalid assistant message.",
                )
            if not assistant_message.tool_calls:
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
            for call in assistant_message.tool_calls:
                if call.call_id in seen_call_ids:
                    return executor.fail(
                        ResultErrorCode.LLM_FAILURE,
                        "The LLM repeated a tool-call ID; the duplicate was not run.",
                    )
                seen_call_ids.add(call.call_id)
                tool_result = executor.execute(call)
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
                        return executor.fail(
                            ResultErrorCode.TOOL_FAILURE,
                            "The bounded tool-retry limit was reached.",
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
