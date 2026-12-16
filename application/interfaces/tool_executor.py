"""Abstraction for executing application-approved tool calls."""

from typing import Protocol

from application.llm_contracts import ToolCall, ToolResult


class ToolExecutor(Protocol):
    """Contract for dispatching one allow-listed tool call."""

    def execute(self, call: ToolCall) -> ToolResult:
        """Execute the requested tool and return its correlated result."""
        ...
