"""Adapter for OpenAI-compatible chat-completions endpoints."""

from collections.abc import Sequence

import httpx

from application.interfaces.llm_client import LLMClient
from application.llm_contracts import LLMMessage, LLMRole, ToolDefinition
from infrastructure.llm.configuration import LLMConfiguration
from infrastructure.llm.errors import LLMRequestError, LLMResponseError
from infrastructure.llm.http_transport import post_json
from infrastructure.llm.json_conversion import strict_json_dumps, to_json_compatible
from infrastructure.llm.response_utils import (
    assistant_content,
    parse_tool_calls,
    require_mapping,
)


class OpenAICompatibleClient(LLMClient):
    """Synchronous client for APIs implementing OpenAI chat completions."""

    def __init__(
        self,
        configuration: LLMConfiguration,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if configuration.provider != "openai":
            raise ValueError("OpenAICompatibleClient requires openai configuration.")
        self._configuration = configuration
        self._client = httpx.Client(transport=transport)

    def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition],
    ) -> LLMMessage:
        if any(not isinstance(message, LLMMessage) for message in messages):
            raise LLMRequestError("messages must contain LLMMessage instances.")
        if any(not isinstance(tool, ToolDefinition) for tool in tools):
            raise LLMRequestError("tools must contain ToolDefinition instances.")

        payload: dict[str, object] = {
            "model": self._configuration.model,
            "messages": [self._message_payload(message) for message in messages],
            "stream": False,
        }
        if tools:
            payload["tools"] = [self._tool_payload(tool) for tool in tools]

        response = post_json(
            self._client,
            f"{self._configuration.base_url}/chat/completions",
            payload,
            "OpenAI-compatible",
            self._configuration.timeout_seconds,
            headers={
                "Authorization": f"Bearer {self._configuration.api_key}"
            },
        )
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMResponseError(
                "OpenAI-compatible response must contain at least one choice."
            )
        choice = require_mapping(choices[0], "choices[0]")
        message = require_mapping(choice.get("message"), "choices[0].message")
        content = assistant_content(message, "OpenAI-compatible", required=False)
        calls = parse_tool_calls(
            message.get("tool_calls"),
            "OpenAI-compatible",
            arguments_are_json_strings=True,
        )
        if content is None and not calls:
            raise LLMResponseError(
                "OpenAI-compatible assistant message has neither content nor tool calls."
            )
        return LLMMessage(LLMRole.ASSISTANT, content, calls)

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> OpenAICompatibleClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _message_payload(self, message: LLMMessage) -> dict[str, object]:
        if message.role in (LLMRole.SYSTEM, LLMRole.USER, LLMRole.TOOL):
            if message.content is None:
                raise LLMRequestError(
                    f"{message.role.value} messages require text content."
                )
        elif message.content is None and not message.tool_calls:
            raise LLMRequestError(
                "Assistant messages require content or at least one tool call."
            )

        payload: dict[str, object] = {"role": message.role.value}
        if message.content is not None or message.role is LLMRole.ASSISTANT:
            payload["content"] = message.content
        if message.tool_call_id is not None:
            payload["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": strict_json_dumps(call.arguments),
                    },
                }
                for call in message.tool_calls
            ]
        return payload

    @staticmethod
    def _tool_payload(tool: ToolDefinition) -> dict[str, object]:
        parameters = to_json_compatible(tool.parameters_schema)
        if not isinstance(parameters, dict):
            raise LLMRequestError("Tool parameters_schema must be a JSON object.")
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": parameters,
            },
        }
