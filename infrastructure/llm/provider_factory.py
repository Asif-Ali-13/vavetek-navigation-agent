"""Construction of configured LLM provider adapters."""

from collections.abc import Mapping

import httpx

from application.interfaces.llm_client import LLMClient
from infrastructure.llm.configuration import (
    LLMConfiguration,
    load_llm_configuration,
)
from infrastructure.llm.ollama_client import OllamaClient
from infrastructure.llm.openai_compatible_client import OpenAICompatibleClient


def create_llm_client(
    environ: Mapping[str, str] | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
) -> LLMClient:
    """Load provider settings and construct an adapter without making a request."""
    configuration: LLMConfiguration = load_llm_configuration(environ)
    if configuration.provider == "openai":
        return OpenAICompatibleClient(configuration, transport=transport)
    if configuration.provider == "ollama":
        return OllamaClient(configuration, transport=transport)
    raise AssertionError("Validated configuration contained an unsupported provider.")
