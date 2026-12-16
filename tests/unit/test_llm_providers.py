"""Offline tests for OpenAI-compatible and Ollama provider adapters."""

import json

import httpx
import pytest

from application.llm_contracts import (
    LLMMessage,
    LLMRole,
    ToolCall,
    ToolDefinition,
)
from infrastructure.llm.configuration import LLMConfiguration
from infrastructure.llm.errors import (
    LLMAPIError,
    LLMProviderError,
    LLMRequestError,
    LLMResponseError,
    LLMTimeoutError,
)
from infrastructure.llm.ollama_client import OllamaClient
from infrastructure.llm.openai_compatible_client import OpenAICompatibleClient


def _openai_config(timeout: float = 4) -> LLMConfiguration:
    return LLMConfiguration(
        "openai",
        "https://api.example.test/v1",
        "openai-test-model",
        timeout_seconds=timeout,
        api_key="test-api-key",
    )


def _ollama_config(timeout: float = 4) -> LLMConfiguration:
    return LLMConfiguration(
        "ollama",
        "http://localhost:11434",
        "ollama-test-model",
        timeout_seconds=timeout,
    )


def _response(body: object, status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code, json=body)


def _tool() -> ToolDefinition:
    return ToolDefinition(
        "request_batch",
        "Request one deterministic planning batch.",
        {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"],
        },
    )


def test_openai_compatible_builds_request_and_preserves_messages_and_tool_ids() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _response(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Batch requested.",
                            "tool_calls": [
                                {
                                    "id": "call-request-1",
                                    "type": "function",
                                    "function": {
                                        "name": "request_batch",
                                        "arguments": '{"count":1}',
                                    },
                                },
                            ],
                        }
                    }
                ]
            }
        )

    call = ToolCall("prior-call", "request_batch", {"count": 2})
    messages = (
        LLMMessage(LLMRole.SYSTEM, "Use deterministic tools."),
        LLMMessage(LLMRole.ASSISTANT, tool_calls=(call,)),
        LLMMessage(LLMRole.TOOL, "batch ready", tool_call_id="prior-call"),
        LLMMessage(LLMRole.USER, "Plan a route."),
    )
    with OpenAICompatibleClient(
        _openai_config(),
        transport=httpx.MockTransport(handler),
    ) as client:
        result = client.complete(messages, (_tool(),))

    assert len(requests) == 1
    request = requests[0]
    payload = json.loads(request.content)
    assert str(request.url) == "https://api.example.test/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-api-key"
    assert payload["model"] == "openai-test-model"
    assert payload["stream"] is False
    assert payload["messages"][1]["tool_calls"][0]["id"] == "prior-call"
    assert json.loads(payload["messages"][1]["tool_calls"][0]["function"]["arguments"]) == {
        "count": 2
    }
    assert payload["messages"][2]["tool_call_id"] == "prior-call"
    assert payload["tools"][0]["function"]["parameters"]["required"] == ["count"]
    assert result.content == "Batch requested."
    assert result.tool_calls[0].call_id == "call-request-1"
    assert result.tool_calls[0].arguments == {"count": 1}


def test_openai_compatible_parses_plain_assistant_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.extensions["timeout"]["read"] == 4
        return _response(
            {
                "choices": [
                    {"message": {"role": "assistant", "content": "Ready."}}
                ]
            }
        )

    with OpenAICompatibleClient(
        _openai_config(), transport=httpx.MockTransport(handler)
    ) as client:
        result = client.complete((LLMMessage(LLMRole.USER, "Hello"),), ())

    assert result == LLMMessage(LLMRole.ASSISTANT, "Ready.")


def test_openai_compatible_parses_multiple_tool_calls_and_json_arguments() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return _response(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "function": {
                                        "name": "first",
                                        "arguments": '{"index":1}',
                                    },
                                },
                                {
                                    "id": "call-2",
                                    "function": {
                                        "name": "second",
                                        "arguments": '{"index":2}',
                                    },
                                },
                            ],
                        }
                    }
                ]
            }
        )

    with OpenAICompatibleClient(
        _openai_config(), transport=httpx.MockTransport(handler)
    ) as client:
        result = client.complete((LLMMessage(LLMRole.USER, "Use tools"),), ())

    assert tuple(call.call_id for call in result.tool_calls) == ("call-1", "call-2")
    assert tuple(call.arguments["index"] for call in result.tool_calls) == (1, 2)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {"content": "missing role"}}]},
        {"choices": [{"message": {"role": "assistant", "content": 7}}]},
        {"choices": [{"message": {"role": "assistant"}}]},
    ],
)
def test_openai_compatible_rejects_malformed_responses(body: object) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return _response(body)

    with OpenAICompatibleClient(
        _openai_config(), transport=httpx.MockTransport(handler)
    ) as client:
        with pytest.raises(LLMResponseError):
            client.complete((LLMMessage(LLMRole.USER, "Hello"),), ())


def test_openai_compatible_rejects_malformed_tool_argument_json() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return _response(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "function": {
                                        "name": "tool",
                                        "arguments": "{not-json",
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        )

    with OpenAICompatibleClient(
        _openai_config(), transport=httpx.MockTransport(handler)
    ) as client:
        with pytest.raises(LLMResponseError, match="malformed JSON arguments"):
            client.complete((LLMMessage(LLMRole.USER, "Use tool"),), ())


def test_openai_compatible_rejects_invalid_json_response_body() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"choices": NaN}')

    with OpenAICompatibleClient(
        _openai_config(), transport=httpx.MockTransport(handler)
    ) as client:
        with pytest.raises(LLMResponseError, match="invalid JSON"):
            client.complete((LLMMessage(LLMRole.USER, "Hello"),), ())


def test_ollama_uses_native_chat_tool_format_and_handles_missing_ids() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _response(
            {
                "message": {
                    "role": "assistant",
                    "content": "Calling tools.",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "request_batch",
                                "arguments": {"count": 1},
                            }
                        },
                        {
                            "id": "provided-id",
                            "function": {
                                "name": "request_batch",
                                "arguments": {"count": 2},
                            },
                        },
                    ],
                },
                "done": True,
            }
        )

    messages = (
        LLMMessage(LLMRole.SYSTEM, "System rules."),
        LLMMessage(
            LLMRole.ASSISTANT,
            tool_calls=(ToolCall("local-call-id", "request_batch", {"count": 3}),),
        ),
        LLMMessage(LLMRole.TOOL, "batch result", tool_call_id="local-call-id"),
        LLMMessage(LLMRole.USER, "Continue."),
    )
    with OllamaClient(
        _ollama_config(),
        transport=httpx.MockTransport(handler),
    ) as client:
        result = client.complete(messages, (_tool(),))

    request = requests[0]
    payload = json.loads(request.content)
    assert str(request.url) == "http://localhost:11434/api/chat"
    assert payload["stream"] is False
    assert payload["messages"][1]["tool_calls"][0]["function"] == {
        "name": "request_batch",
        "arguments": {"count": 3},
    }
    assert payload["messages"][2] == {
        "role": "tool",
        "content": "batch result",
        "tool_name": "request_batch",
    }
    assert payload["tools"][0]["function"]["parameters"]["required"] == ["count"]
    assert result.content == "Calling tools."
    assert result.tool_calls[0].call_id.startswith("ollama-")
    assert result.tool_calls[1].call_id == "provided-id"
    assert tuple(call.arguments["count"] for call in result.tool_calls) == (1, 2)


def test_ollama_associates_multiple_tool_results_by_call_id_in_message_order() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _response({"message": {"role": "assistant", "content": "Done."}})

    messages = (
        LLMMessage(LLMRole.USER, "Use both tools."),
        LLMMessage(
            LLMRole.ASSISTANT,
            tool_calls=(
                ToolCall("first-call", "first_tool", {"index": 1}),
                ToolCall("second-call", "second_tool", {"index": 2}),
            ),
        ),
        LLMMessage(LLMRole.TOOL, "Second result.", tool_call_id="second-call"),
        LLMMessage(LLMRole.TOOL, "First result.", tool_call_id="first-call"),
        LLMMessage(LLMRole.USER, "Continue."),
    )
    with OllamaClient(
        _ollama_config(), transport=httpx.MockTransport(handler)
    ) as client:
        result = client.complete(messages, ())

    payload = json.loads(requests[0].content)
    assert payload["messages"] == [
        {"role": "user", "content": "Use both tools."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "first_tool",
                        "arguments": {"index": 1},
                    }
                },
                {
                    "function": {
                        "name": "second_tool",
                        "arguments": {"index": 2},
                    }
                },
            ],
        },
        {
            "role": "tool",
            "content": "Second result.",
            "tool_name": "second_tool",
        },
        {
            "role": "tool",
            "content": "First result.",
            "tool_name": "first_tool",
        },
        {"role": "user", "content": "Continue."},
    ]
    assert result.content == "Done."


def test_ollama_rejects_unmatched_tool_result_call_id_before_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _response({"message": {"role": "assistant", "content": "Done."}})

    messages = (
        LLMMessage(
            LLMRole.ASSISTANT,
            tool_calls=(ToolCall("known-call", "request_batch", {}),),
        ),
        LLMMessage(LLMRole.TOOL, "Result.", tool_call_id="unknown-call"),
    )
    with OllamaClient(
        _ollama_config(), transport=httpx.MockTransport(handler)
    ) as client:
        with pytest.raises(LLMRequestError, match="no preceding assistant tool call"):
            client.complete(messages, ())

    assert requests == []


def test_ollama_rejects_tool_result_before_corresponding_assistant_call() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _response({"message": {"role": "assistant", "content": "Done."}})

    messages = (
        LLMMessage(LLMRole.TOOL, "Premature result.", tool_call_id="later-call"),
        LLMMessage(
            LLMRole.ASSISTANT,
            tool_calls=(ToolCall("later-call", "request_batch", {}),),
        ),
    )
    with OllamaClient(
        _ollama_config(), transport=httpx.MockTransport(handler)
    ) as client:
        with pytest.raises(LLMRequestError, match="no preceding assistant tool call"):
            client.complete(messages, ())

    assert requests == []


def test_ollama_parses_ordinary_assistant_text() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return _response({"message": {"role": "assistant", "content": "Ready."}})

    with OllamaClient(
        _ollama_config(), transport=httpx.MockTransport(handler)
    ) as client:
        result = client.complete((LLMMessage(LLMRole.USER, "Hello"),), ())

    assert result == LLMMessage(LLMRole.ASSISTANT, "Ready.")


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"message": {"role": "assistant"}},
        {"message": {"role": "user", "content": "wrong role"}},
        {
            "message": {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "tool", "arguments": "{bad"}}],
            }
        },
    ],
)
def test_ollama_rejects_malformed_responses(body: object) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return _response(body)

    with OllamaClient(
        _ollama_config(), transport=httpx.MockTransport(handler)
    ) as client:
        with pytest.raises(LLMResponseError):
            client.complete((LLMMessage(LLMRole.USER, "Hello"),), ())


@pytest.mark.parametrize(
    "client_type,config",
    [
        (OpenAICompatibleClient, _openai_config()),
        (OllamaClient, _ollama_config()),
    ],
)
def test_provider_adapters_report_http_errors_and_timeouts(
    client_type: type[OpenAICompatibleClient] | type[OllamaClient],
    config: LLMConfiguration,
) -> None:
    def unauthorized(_: httpx.Request) -> httpx.Response:
        return _response({"error": "unauthorized"}, 401)

    with client_type(config, transport=httpx.MockTransport(unauthorized)) as client:
        with pytest.raises(LLMAPIError, match="HTTP 401") as error:
            client.complete((LLMMessage(LLMRole.USER, "Hello"),), ())
    assert error.value.status_code == 401

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("mock timeout", request=request)

    with client_type(config, transport=httpx.MockTransport(timeout)) as client:
        with pytest.raises(LLMTimeoutError, match="timed out"):
            client.complete((LLMMessage(LLMRole.USER, "Hello"),), ())


def test_provider_adapters_map_connection_errors() -> None:
    def failure(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("mock connection error", request=request)

    with OpenAICompatibleClient(
        _openai_config(), transport=httpx.MockTransport(failure)
    ) as client:
        with pytest.raises(LLMProviderError, match="request failed"):
            client.complete((LLMMessage(LLMRole.USER, "Hello"),), ())
