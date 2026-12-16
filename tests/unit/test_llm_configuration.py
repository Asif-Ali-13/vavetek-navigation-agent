"""Tests for centralized provider configuration."""

import pytest

from infrastructure.llm.configuration import (
    LLMConfiguration,
    load_llm_configuration,
)
from infrastructure.llm.errors import LLMConfigurationError

_OPENAI_ENV = {
    "LLM_PROVIDER": "openai",
    "OPENAI_API_KEY": "test-key-not-a-secret",
    "OPENAI_BASE_URL": "https://api.example.test/v1/",
    "OPENAI_MODEL": "test-model",
}


def test_loads_openai_configuration_and_hides_api_key_from_repr() -> None:
    config = load_llm_configuration(_OPENAI_ENV)

    assert config.provider == "openai"
    assert config.base_url == "https://api.example.test/v1"
    assert config.model == "test-model"
    assert config.api_key == "test-key-not-a-secret"
    assert config.timeout_seconds == 30
    assert "test-key-not-a-secret" not in repr(config)


def test_loads_ollama_configuration_with_local_base_url_default() -> None:
    config = load_llm_configuration(
        {"LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "local-test-model"}
    )

    assert config.provider == "ollama"
    assert config.base_url == "http://localhost:11434"
    assert config.model == "local-test-model"
    assert config.api_key is None


def test_loads_explicit_ollama_url_and_timeout() -> None:
    config = load_llm_configuration(
        {
            "LLM_PROVIDER": "OLLAMA",
            "OLLAMA_BASE_URL": "http://ollama.example.test:11434/",
            "OLLAMA_MODEL": "local-test-model",
            "LLM_TIMEOUT_SECONDS": "7.5",
        }
    )

    assert config.base_url == "http://ollama.example.test:11434"
    assert config.timeout_seconds == 7.5


def test_loads_configuration_from_dotenv_file(tmp_path, monkeypatch) -> None:
    for name in (
        "LLM_PROVIDER",
        "LLM_TIMEOUT_SECONDS",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        "LLM_PROVIDER=ollama\nOLLAMA_MODEL=dotenv-model\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    config = load_llm_configuration()

    assert config.provider == "ollama"
    assert config.model == "dotenv-model"


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("OPENAI_API_KEY", "OPENAI_API_KEY"),
        ("OPENAI_BASE_URL", "OPENAI_BASE_URL"),
        ("OPENAI_MODEL", "OPENAI_MODEL"),
    ],
)
def test_openai_configuration_requires_credentials_url_and_model(
    field: str, message: str
) -> None:
    environment = dict(_OPENAI_ENV)
    environment[field] = ""

    with pytest.raises(LLMConfigurationError, match=message):
        load_llm_configuration(environment)


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({"LLM_PROVIDER": "ollama"}, "OLLAMA_MODEL"),
        (
            {"LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "model", "OLLAMA_BASE_URL": ""},
            "base URL",
        ),
    ],
)
def test_ollama_configuration_requires_model_and_valid_url(
    environment: dict[str, str], message: str
) -> None:
    with pytest.raises(LLMConfigurationError, match=message):
        load_llm_configuration(environment)


def test_rejects_unsupported_provider() -> None:
    with pytest.raises(LLMConfigurationError, match="Unsupported LLM_PROVIDER"):
        load_llm_configuration({"LLM_PROVIDER": "unknown"})


@pytest.mark.parametrize("timeout", ["not-a-number", "0", "-1", "nan", "inf"])
def test_rejects_invalid_timeout(timeout: str) -> None:
    environment = {**_OPENAI_ENV, "LLM_TIMEOUT_SECONDS": timeout}

    with pytest.raises(LLMConfigurationError, match="LLM_TIMEOUT_SECONDS"):
        load_llm_configuration(environment)


@pytest.mark.parametrize(
    "base_url",
    [
        "ftp://api.example.test",
        "https://",
        "https://user:password@api.example.test/v1",
        "https://api.example.test/v1?query=value",
        "https://api.example.test:bad/v1",
    ],
)
def test_rejects_malformed_or_unsafe_base_urls(base_url: str) -> None:
    environment = {**_OPENAI_ENV, "OPENAI_BASE_URL": base_url}

    with pytest.raises(LLMConfigurationError, match="OPENAI_BASE_URL"):
        load_llm_configuration(environment)


def test_direct_configuration_construction_is_validated() -> None:
    with pytest.raises(LLMConfigurationError, match="positive finite"):
        LLMConfiguration(
            "openai",
            "https://api.example.test/v1",
            "test-model",
            timeout_seconds=10**10000,
            api_key="test-key",
        )
