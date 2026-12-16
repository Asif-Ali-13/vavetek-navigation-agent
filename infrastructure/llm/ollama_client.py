"""Adapter for Ollama's documented /api/chat tool-calling format."""

from collections.abc import Sequence

import httpx

from application.interfaces.llm_client import LLMClient
from application.llm_contracts import LLMMessage, LLMRole, ToolDefinition
from infrastructure.llm.configuration import LLMConfiguration
from infrastructure.llm.errors import LLMRequestError, LLMResponseError
from infrastructure.llm.http_transport import post_json
from infrastructure.llm.json_conversion import to_json_compatible
from infrastructure.llm.response_utils import (
    assistant_content,
    parse_tool_calls,
    require_mapping,
)


class OllamaClient(LLMClient):
    """Synchronous client for Ollama's native non-streaming chat API."""

    def __init__(
        self,
        configuration: LLMConfiguration,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if configuration.provider != "ollama":
            raise ValueError("OllamaClient requires ollama configuration.")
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

        tool_names: dict[str, str] = {}
        serialized_messages: list[dict[str, object]] = []
        for message in messages:
            serialized_message = self._message_payload(message)
            if message.role is LLMRole.TOOL:
                call_id = message.tool_call_id
                if call_id is None or call_id not in tool_names:
                    raise LLMRequestError(
                        f"Tool result call ID '{call_id}' has no preceding "
                        "assistant tool call."
                    )
                serialized_message["tool_name"] = tool_names[call_id]
            serialized_messages.append(serialized_message)

            if message.role is LLMRole.ASSISTANT:
                tool_names.update(
                    (call.call_id, call.name) for call in message.tool_calls
                )

        payload: dict[str, object] = {
            "model": self._configuration.model,
            "messages": serialized_messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = [self._tool_payload(tool) for tool in tools]

        response = post_json(
            self._client,
            f"{self._configuration.base_url}/api/chat",
            payload,
            "Ollama",
            self._configuration.timeout_seconds,
        )
        message = require_mapping(response.get("message"), "message")
        content = assistant_content(message, "Ollama", required=False)
        calls = parse_tool_calls(
            message.get("tool_calls"),
            "Ollama",
            arguments_are_json_strings=False,
        )
        if content is None and not calls:
            raise LLMResponseError(
                "Ollama assistant message has neither content nor tool calls."
            )
        return LLMMessage(LLMRole.ASSISTANT, content, calls)

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _message_payload(self, message: LLMMessage) -> dict[str, object]:
        if message.content is None and not message.tool_calls:
            raise LLMRequestError(
                f"{message.role.value} messages require content or tool calls."
            )
        payload: dict[str, object] = {
            "role": message.role.value,
            "content": message.content or "",
        }
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "function": {
                        "name": call.name,
                        "arguments": to_json_compatible(call.arguments),
                    }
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
