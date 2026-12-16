"""Abstraction for synchronous, provider-neutral LLM completion."""

from collections.abc import Sequence
from typing import Protocol

from application.llm_contracts import LLMMessage, ToolDefinition


class LLMClient(Protocol):
    """Contract for producing a message from conversation and tool descriptions."""

    def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition],
    ) -> LLMMessage:
        """Return the next assistant message, optionally containing tool calls."""
        ...
