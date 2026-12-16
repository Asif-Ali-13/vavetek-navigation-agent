"""Tests for immutable provider-neutral LLM and tool contracts."""

import pytest

from application.llm_contracts import (
    ConstraintUpdate,
    LLMMessage,
    LLMRole,
    RequestInterpretation,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from domain.exceptions import DomainValidationError


def test_tool_contracts_defensively_freeze_nested_payloads() -> None:
    arguments = {"route": {"waypoints": [[1, 2, 3]]}}
    schema = {"properties": {"route": {"type": "object"}}}
    result_content = {"batch": [{"candidate_id": "route-1"}]}
    call = ToolCall("call-1", "request_batch", arguments)
    definition = ToolDefinition("request_batch", "Request one batch.", schema)
    result = ToolResult("call-1", result_content)

    arguments["route"]["waypoints"][0][0] = 9
    schema["properties"]["route"]["type"] = "string"
    result_content["batch"][0]["candidate_id"] = "changed"

    assert call.arguments["route"]["waypoints"] == ((1, 2, 3),)
    assert definition.parameters_schema["properties"]["route"]["type"] == "object"
    assert result.content["batch"][0]["candidate_id"] == "route-1"
    with pytest.raises(TypeError):
        call.arguments["route"]["new"] = "value"


def test_messages_freeze_tool_call_sequences_and_require_tool_correlation() -> None:
    call = ToolCall("call-1", "request_batch", {})
    calls = [call]

    message = LLMMessage(LLMRole.ASSISTANT, tool_calls=calls)
    calls.clear()

    assert message.tool_calls == (call,)
    with pytest.raises(DomainValidationError, match="call ID"):
        LLMMessage(LLMRole.TOOL, content="done")
    with pytest.raises(DomainValidationError, match="Only assistant"):
        LLMMessage(LLMRole.USER, tool_calls=(call,))


def test_constraint_updates_and_interpretations_are_validated_and_immutable() -> None:
    update = ConstraintUpdate(
        preference="clearance",
        max_altitude=4,
        obstacles=[],
    )
    interpretation = RequestInterpretation(
        "Find three routes.", 3, update
    )

    assert update.obstacles == ()
    assert interpretation.constraints is update
    with pytest.raises(DomainValidationError, match="requested_route_count"):
        RequestInterpretation("Find routes.", 4, update)
    with pytest.raises(DomainValidationError, match="preference"):
        ConstraintUpdate(preference="fastest")


@pytest.mark.parametrize(
    "payload",
    [
        {"number": float("inf")},
        {"not-json": object()},
    ],
)
def test_tool_payloads_reject_non_json_values(payload: object) -> None:
    with pytest.raises(DomainValidationError):
        ToolResult("call-1", payload)


def test_tool_payloads_reject_cycles() -> None:
    payload: dict[str, object] = {}
    payload["self"] = payload

    with pytest.raises(DomainValidationError, match="cycles"):
        ToolCall("call-1", "request_batch", payload)
