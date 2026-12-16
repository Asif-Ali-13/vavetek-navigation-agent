"""Tests for configured LLM provider construction."""

import httpx
import pytest

from infrastructure.llm.errors import LLMConfigurationError
from infrastructure.llm.ollama_client import OllamaClient
from infrastructure.llm.openai_compatible_client import OpenAICompatibleClient
from infrastructure.llm.provider_factory import create_llm_client


def test_factory_selects_openai_adapter_without_connecting() -> None:
    requests: list[httpx.Request] = []
    transport = httpx.MockTransport(
        lambda request: requests.append(request) or httpx.Response(200, json={})
    )

    client = create_llm_client(
        {
            "LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "offline-test-key",
            "OPENAI_BASE_URL": "https://api.example.test/v1",
            "OPENAI_MODEL": "test-model",
        },
        transport=transport,
    )

    assert isinstance(client, OpenAICompatibleClient)
    assert requests == []
    client.close()


def test_factory_selects_ollama_adapter_without_connecting() -> None:
    requests: list[httpx.Request] = []
    transport = httpx.MockTransport(
        lambda request: requests.append(request) or httpx.Response(200, json={})
    )

    client = create_llm_client(
        {
            "LLM_PROVIDER": "ollama",
            "OLLAMA_MODEL": "local-test-model",
        },
        transport=transport,
    )

    assert isinstance(client, OllamaClient)
    assert requests == []
    client.close()


def test_factory_rejects_unsupported_provider() -> None:
    with pytest.raises(LLMConfigurationError, match="Unsupported LLM_PROVIDER"):
        create_llm_client({"LLM_PROVIDER": "unknown"})


def test_importing_provider_modules_does_not_create_http_clients(monkeypatch) -> None:
    import importlib
    import httpx as httpx_module

    def unexpected_client(*args: object, **kwargs: object) -> None:
        raise AssertionError("Importing provider modules must not create clients.")

    monkeypatch.setattr(httpx_module, "Client", unexpected_client)
    for module_name in (
        "infrastructure.llm.openai_compatible_client",
        "infrastructure.llm.ollama_client",
        "infrastructure.llm.provider_factory",
    ):
        importlib.reload(importlib.import_module(module_name))
