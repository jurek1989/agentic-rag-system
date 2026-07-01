"""Circuit breaker implementation for resilient tool calls."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    CLOSED = "closed"       # normal operation
    OPEN = "open"           # failing — reject calls immediately
    HALF_OPEN = "half_open" # testing if service has recovered


@dataclass
class _InternalState:
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    last_failure_time: float = 0.0


class CircuitBreakerError(Exception):
    """Raised when a call is rejected because the circuit is OPEN."""


class CircuitBreaker:
    """
    Implements the circuit breaker pattern to prevent cascade failures.

    State machine:
        CLOSED → OPEN  : after `failure_threshold` consecutive failures
        OPEN   → HALF_OPEN : after `recovery_timeout` seconds
        HALF_OPEN → CLOSED : on the first successful call
        HALF_OPEN → OPEN   : on the first failed call
    """

    def __init__(self, name: str, failure_threshold: int = 3, recovery_timeout: float = 60.0) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._state = _InternalState()

    @property
    def state(self) -> CircuitState:
        """Return current circuit state, handling the OPEN→HALF_OPEN time transition."""
        if self._state.state == CircuitState.OPEN:
            elapsed = time.time() - self._state.last_failure_time
            if elapsed >= self.recovery_timeout:
                logger.info(
                    "CircuitBreaker[%s]: OPEN → HALF_OPEN after %.1fs elapsed", self.name, elapsed
                )
                self._state.state = CircuitState.HALF_OPEN
        return self._state.state

    def call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """
        Wrap a callable with circuit breaker protection.

        Raises:
            CircuitBreakerError: if the circuit is OPEN.
            Exception: re-raises any exception from `fn` after recording the failure.
        """
        current = self.state
        if current == CircuitState.OPEN:
            raise CircuitBreakerError(
                f"Circuit breaker '{self.name}' is OPEN — call rejected"
            )

        try:
            result = fn(*args, **kwargs)
            self._on_success()
            return result
        except CircuitBreakerError:
            raise
        except Exception as exc:
            self._on_failure(exc)
            raise

    def _on_success(self) -> None:
        if self._state.state == CircuitState.HALF_OPEN:
            logger.info("CircuitBreaker[%s]: HALF_OPEN → CLOSED on success", self.name)
            self._state.state = CircuitState.CLOSED
            self._state.failure_count = 0
        elif self._state.state == CircuitState.CLOSED:
            self._state.failure_count = 0

    def _on_failure(self, exc: Exception) -> None:
        self._state.failure_count += 1
        self._state.last_failure_time = time.time()

        if self._state.state == CircuitState.HALF_OPEN:
            logger.warning(
                "CircuitBreaker[%s]: HALF_OPEN → OPEN on failure: %s", self.name, exc
            )
            self._state.state = CircuitState.OPEN
        elif self._state.failure_count >= self.failure_threshold:
            logger.warning(
                "CircuitBreaker[%s]: CLOSED → OPEN after %d failures",
                self.name,
                self._state.failure_count,
            )
            self._state.state = CircuitState.OPEN

    def to_dict(self) -> dict[str, Any]:
        """Serialize state so it can be stored in agent state across turns."""
        return {
            "state": self._state.state.value,
            "failure_count": self._state.failure_count,
            "last_failure_time": self._state.last_failure_time,
        }

    def from_dict(self, data: dict[str, Any]) -> None:
        """Restore state from a previously serialized dict."""
        self._state.state = CircuitState(data["state"])
        self._state.failure_count = data["failure_count"]
        self._state.last_failure_time = data["last_failure_time"]
