"""Shared synchronous HTTP and strict JSON response handling."""

from collections.abc import Mapping

import httpx

from infrastructure.llm.errors import (
    LLMAPIError,
    LLMProviderError,
    LLMResponseError,
    LLMTimeoutError,
)
from infrastructure.llm.json_conversion import strict_json_dumps, strict_json_loads


def post_json(
    client: httpx.Client,
    url: str,
    payload: Mapping[str, object],
    provider: str,
    timeout_seconds: float,
    headers: Mapping[str, str] | None = None,
) -> Mapping[str, object]:
    """Send one strict JSON request and return a validated JSON object response."""
    body = strict_json_dumps(payload)
    try:
        request_headers = {"Content-Type": "application/json"}
        if headers is not None:
            request_headers.update(headers)
        response = client.post(
            url,
            content=body,
            headers=request_headers,
            timeout=timeout_seconds,
        )
    except httpx.TimeoutException as exc:
        raise LLMTimeoutError(f"{provider} request timed out.") from exc
    except httpx.RequestError as exc:
        raise LLMProviderError(f"{provider} request failed.") from exc

    if not 200 <= response.status_code < 300:
        raise LLMAPIError(provider, response.status_code)
    try:
        data = strict_json_loads(response.text)
    except (ValueError, UnicodeDecodeError) as exc:
        raise LLMResponseError(f"{provider} returned invalid JSON.") from exc
    if not isinstance(data, Mapping):
        raise LLMResponseError(f"{provider} response must be a JSON object.")
    return data
