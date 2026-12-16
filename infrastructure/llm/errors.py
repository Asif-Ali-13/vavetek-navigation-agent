"""Typed errors raised by LLM configuration and provider adapters."""


class LLMConfigurationError(ValueError):
    """Raised when provider configuration is missing or invalid."""


class LLMIntegrationError(RuntimeError):
    """Base class for provider integration failures."""


class LLMProviderError(LLMIntegrationError):
    """Raised when an HTTP provider request fails outside an HTTP status response."""


class LLMRequestError(LLMIntegrationError):
    """Raised when a request cannot be represented for a provider."""


class LLMResponseError(LLMProviderError):
    """Raised when a provider returns a malformed or unsupported response."""


class LLMTimeoutError(LLMProviderError):
    """Raised when a provider request times out."""


class LLMAPIError(LLMProviderError):
    """Raised when a provider responds with an unsuccessful HTTP status."""

    def __init__(self, provider: str, status_code: int) -> None:
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"{provider} endpoint returned HTTP {status_code}.")
