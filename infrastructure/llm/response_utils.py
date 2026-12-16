"""Validation helpers for provider response objects and tool calls."""

from collections.abc import Mapping, Sequence
import uuid

from application.llm_contracts import ToolCall
from infrastructure.llm.errors import LLMRequestError, LLMResponseError
from infrastructure.llm.json_conversion import strict_json_loads, to_json_compatible


def require_mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise LLMResponseError(
            f"Provider response field '{field_name}' must be an object."
        )
    if any(not isinstance(key, str) for key in value):
        raise LLMResponseError(
            f"Provider response field '{field_name}' has invalid keys."
        )
    return value


def assistant_content(
    message: Mapping[str, object], provider: str, *, required: bool
) -> str | None:
    if message.get("role") != "assistant":
        raise LLMResponseError(f"{provider} response message role must be 'assistant'.")
    if "content" not in message and required:
        raise LLMResponseError(f"{provider} response message is missing content.")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise LLMResponseError(f"{provider} assistant content must be a string or null.")
    return content


def parse_tool_calls(
    value: object,
    provider: str,
    *,
    arguments_are_json_strings: bool,
) -> tuple[ToolCall, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise LLMResponseError(f"{provider} tool_calls must be an array.")

    parsed_calls: list[ToolCall] = []
    for index, raw_call in enumerate(value):
        call = require_mapping(raw_call, f"tool_calls[{index}]")
        function = require_mapping(
            call.get("function"), f"tool_calls[{index}].function"
        )
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise LLMResponseError(
                f"{provider} tool_calls[{index}] is missing a function name."
            )

        call_id = call.get("id")
        if call_id is None:
            call_id = f"{provider.lower()}-{uuid.uuid4().hex}"
        if not isinstance(call_id, str) or not call_id.strip():
            raise LLMResponseError(
                f"{provider} tool_calls[{index}] has an invalid call ID."
            )

        arguments = function.get("arguments")
        if arguments_are_json_strings and isinstance(arguments, str):
            try:
                arguments = strict_json_loads(arguments)
            except ValueError as exc:
                raise LLMResponseError(
                    f"{provider} tool_calls[{index}] has malformed JSON arguments."
                ) from exc
        if not isinstance(arguments, Mapping):
            raise LLMResponseError(
                f"{provider} tool_calls[{index}] arguments must be a JSON object."
            )
        try:
            frozen_arguments = to_json_compatible(arguments)
            parsed_calls.append(ToolCall(call_id, name, frozen_arguments))
        except (LLMRequestError, TypeError, ValueError) as exc:
            raise LLMResponseError(
                f"{provider} tool_calls[{index}] has invalid arguments."
            ) from exc
    return tuple(parsed_calls)
