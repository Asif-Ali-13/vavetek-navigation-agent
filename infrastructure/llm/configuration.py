"""Centralized loading and validation of LLM provider configuration."""

from dataclasses import dataclass, field
import math
import os
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

from infrastructure.llm.errors import LLMConfigurationError

_DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
_DEFAULT_TIMEOUT_SECONDS = 30.0
_SUPPORTED_PROVIDERS = frozenset({"openai", "ollama"})


def _required_value(environ: Mapping[str, str], name: str) -> str:
    value = environ.get(name, "").strip()
    if not value:
        raise LLMConfigurationError(f"{name} must be set and non-empty.")
    return value


def _validated_base_url(value: str, name: str) -> str:
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        parsed.port
    except ValueError as exc:
        raise LLMConfigurationError(f"{name} is not a valid URL.") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not hostname
        or any(character.isspace() for character in value)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or "?" in value
        or "#" in value
    ):
        raise LLMConfigurationError(
            f"{name} must be an HTTP(S) base URL without credentials, "
            "query, or fragment."
        )
    return value.rstrip("/")


@dataclass(frozen=True, slots=True)
class LLMConfiguration:
    """Validated settings required to construct one provider adapter."""

    provider: str
    base_url: str
    model: str
    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str):
            raise LLMConfigurationError("LLM_PROVIDER must be a string.")
        provider = self.provider.strip().lower()
        if provider not in _SUPPORTED_PROVIDERS:
            raise LLMConfigurationError(
                f"Unsupported LLM_PROVIDER '{self.provider}'. "
                "Supported providers are: openai, ollama."
            )
        object.__setattr__(self, "provider", provider)

        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise LLMConfigurationError("Provider base URL must be non-empty.")
        env_name = "OPENAI_BASE_URL" if provider == "openai" else "OLLAMA_BASE_URL"
        object.__setattr__(
            self, "base_url", _validated_base_url(self.base_url.strip(), env_name)
        )
        if not isinstance(self.model, str) or not self.model.strip():
            raise LLMConfigurationError("Provider model must be non-empty.")
        object.__setattr__(self, "model", self.model.strip())

        timeout = self.timeout_seconds
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise LLMConfigurationError(
                "LLM_TIMEOUT_SECONDS must be a positive finite number."
            )
        try:
            timeout = float(timeout)
        except OverflowError as exc:
            raise LLMConfigurationError(
                "LLM_TIMEOUT_SECONDS must be a positive finite number."
            ) from exc
        if not math.isfinite(timeout) or timeout <= 0:
            raise LLMConfigurationError(
                "LLM_TIMEOUT_SECONDS must be a positive finite number."
            )
        object.__setattr__(self, "timeout_seconds", timeout)

        if provider == "openai":
            if not isinstance(self.api_key, str) or not self.api_key.strip():
                raise LLMConfigurationError("OPENAI_API_KEY must be set and non-empty.")
            object.__setattr__(self, "api_key", self.api_key.strip())
        elif self.api_key is not None:
            raise LLMConfigurationError("OLLAMA does not use OPENAI_API_KEY.")


def load_llm_configuration(
    environ: Mapping[str, str] | None = None,
) -> LLMConfiguration:
    """Load settings from a supplied mapping or process environment and .env."""
    if environ is None:
        load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)
        environ = os.environ

    provider = environ.get("LLM_PROVIDER", "openai").strip().lower()
    if provider not in _SUPPORTED_PROVIDERS:
        raise LLMConfigurationError(
            f"Unsupported LLM_PROVIDER '{provider}'. "
            "Supported providers are: openai, ollama."
        )

    timeout_text = environ.get(
        "LLM_TIMEOUT_SECONDS", str(_DEFAULT_TIMEOUT_SECONDS)
    ).strip()
    try:
        timeout_seconds = float(timeout_text)
    except ValueError as exc:
        raise LLMConfigurationError(
            "LLM_TIMEOUT_SECONDS must be a positive finite number."
        ) from exc

    if provider == "openai":
        return LLMConfiguration(
            provider=provider,
            api_key=_required_value(environ, "OPENAI_API_KEY"),
            base_url=_required_value(environ, "OPENAI_BASE_URL"),
            model=_required_value(environ, "OPENAI_MODEL"),
            timeout_seconds=timeout_seconds,
        )

    return LLMConfiguration(
        provider=provider,
        base_url=environ.get("OLLAMA_BASE_URL", _DEFAULT_OLLAMA_BASE_URL).strip(),
        model=_required_value(environ, "OLLAMA_MODEL"),
        timeout_seconds=timeout_seconds,
    )
