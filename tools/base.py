"""Abstract base tool with built-in circuit breaker protection."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from utils.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """Structured result returned by every tool invocation."""

    tool_name: str
    success: bool
    data: Any
    error: str | None = None


class BaseTool(ABC):
    """
    Abstract base class for all agent tools.

    Every tool gets a circuit breaker out of the box. Subclasses only
    need to implement `_execute`; the `run` method handles circuit
    breaker wrapping and error normalization.
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        recovery_timeout: float = 60.0,
    ) -> None:
        self.name = name
        self.circuit_breaker = CircuitBreaker(
            name=name,
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )

    @abstractmethod
    def _execute(self, query: str) -> Any:
        """Execute the tool logic. Raises on failure."""

    def run(self, query: str) -> ToolResult:
        """
        Execute the tool, wrapped in circuit breaker protection.

        Never raises — errors are captured in ToolResult.error.
        """
        try:
            data = self.circuit_breaker.call(self._execute, query)
            return ToolResult(tool_name=self.name, success=True, data=data)
        except Exception as exc:
            logger.warning("Tool '%s' failed: %s", self.name, exc)
            return ToolResult(
                tool_name=self.name, success=False, data=None, error=str(exc)
            )
