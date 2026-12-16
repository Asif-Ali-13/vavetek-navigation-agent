"""Tests for strict conversion of immutable LLM contract values."""

import json

import pytest

from application.llm_contracts import ToolCall, ToolDefinition, ToolResult
from infrastructure.llm.errors import LLMRequestError
from infrastructure.llm.json_conversion import (
    strict_json_dumps,
    to_json_compatible,
)


def test_thaws_nested_immutable_mappings_and_sequences_without_mutation() -> None:
    arguments = {
        "outer": {
            "items": ({"coordinates": (1, 2, 3)}, [True, None, "text"]),
        }
    }
    call = ToolCall("call-1", "plan", arguments)
    definition = ToolDefinition("plan", "Plan routes.", arguments)
    result = ToolResult("call-1", arguments)

    converted = to_json_compatible(call.arguments)
    encoded = strict_json_dumps(definition.parameters_schema)

    assert converted == {
        "outer": {
            "items": [{"coordinates": [1, 2, 3]}, [True, None, "text"]],
        }
    }
    assert json.loads(encoded) == converted
    assert call.arguments["outer"]["items"][0]["coordinates"] == (1, 2, 3)
    assert result.content["outer"]["items"][1] == (True, None, "text")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_numbers(value: float) -> None:
    with pytest.raises(LLMRequestError, match="finite"):
        strict_json_dumps({"value": value})


def test_rejects_unsupported_values_and_non_string_mapping_keys() -> None:
    with pytest.raises(LLMRequestError, match="not JSON-compatible"):
        to_json_compatible({"value": object()})
    with pytest.raises(LLMRequestError, match="keys must be strings"):
        to_json_compatible({1: "not a JSON object key"})


@pytest.mark.parametrize("container", ["mapping", "sequence"])
def test_rejects_cycles(container: str) -> None:
    if container == "mapping":
        value: dict[str, object] | list[object] = {}
        value["self"] = value  # type: ignore[index]
    else:
        value = []
        value.append(value)

    with pytest.raises(LLMRequestError, match="cycles"):
        to_json_compatible(value)


def test_strict_serialization_converts_tuples_to_json_arrays() -> None:
    assert strict_json_dumps({"coordinates": (1, (2, 3))}) == (
        '{"coordinates":[1,[2,3]]}'
    )
