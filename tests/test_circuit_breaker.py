"""Unit tests for the circuit breaker state machine."""

from __future__ import annotations

import time
import unittest

from utils.circuit_breaker import CircuitBreaker, CircuitBreakerError, CircuitState


def _raise(exc: Exception):
    raise exc


class TestCircuitBreakerTransitions(unittest.TestCase):
    """Verify all state machine transitions."""

    def _cb(self, threshold: int = 3, timeout: float = 60.0) -> CircuitBreaker:
        return CircuitBreaker("test", failure_threshold=threshold, recovery_timeout=timeout)

    # ── CLOSED behaviour ────────────────────────────────────────────────────

    def test_initial_state_is_closed(self):
        cb = self._cb()
        self.assertEqual(cb.state, CircuitState.CLOSED)

    def test_success_in_closed_resets_failure_count(self):
        cb = self._cb(threshold=3)
        try:
            cb.call(_raise, ValueError("x"))
        except ValueError:
            pass
        cb.call(lambda: None)
        self.assertEqual(cb._state.failure_count, 0)
        self.assertEqual(cb.state, CircuitState.CLOSED)

    def test_closed_to_open_after_threshold(self):
        cb = self._cb(threshold=3)
        for _ in range(3):
            with self.assertRaises(ValueError):
                cb.call(_raise, ValueError("x"))
        self.assertEqual(cb.state, CircuitState.OPEN)

    def test_stays_closed_before_threshold(self):
        cb = self._cb(threshold=3)
        for _ in range(2):
            with self.assertRaises(ValueError):
                cb.call(_raise, ValueError("x"))
        self.assertEqual(cb.state, CircuitState.CLOSED)

    # ── OPEN behaviour ───────────────────────────────────────────────────────

    def test_open_rejects_calls_immediately(self):
        cb = self._cb(threshold=1)
        with self.assertRaises(ValueError):
            cb.call(_raise, ValueError("x"))
        with self.assertRaises(CircuitBreakerError):
            cb.call(lambda: "should not reach")

    def test_open_to_half_open_after_timeout(self):
        cb = self._cb(threshold=1, timeout=0.1)
        with self.assertRaises(ValueError):
            cb.call(_raise, ValueError("x"))
        self.assertEqual(cb.state, CircuitState.OPEN)
        time.sleep(0.15)
        self.assertEqual(cb.state, CircuitState.HALF_OPEN)

    # ── HALF_OPEN behaviour ──────────────────────────────────────────────────

    def test_half_open_to_closed_on_success(self):
        cb = self._cb(threshold=1, timeout=0.1)
        with self.assertRaises(ValueError):
            cb.call(_raise, ValueError("x"))
        time.sleep(0.15)
        _ = cb.state  # trigger OPEN → HALF_OPEN
        result = cb.call(lambda: "ok")
        self.assertEqual(result, "ok")
        self.assertEqual(cb.state, CircuitState.CLOSED)

    def test_half_open_to_open_on_failure(self):
        cb = self._cb(threshold=1, timeout=0.1)
        with self.assertRaises(ValueError):
            cb.call(_raise, ValueError("x"))
        time.sleep(0.15)
        _ = cb.state  # trigger OPEN → HALF_OPEN
        with self.assertRaises(ValueError):
            cb.call(_raise, ValueError("still broken"))
        self.assertEqual(cb.state, CircuitState.OPEN)

    # ── Serialisation ────────────────────────────────────────────────────────

    def test_to_dict_contains_required_keys(self):
        cb = self._cb()
        snap = cb.to_dict()
        self.assertIn("state", snap)
        self.assertIn("failure_count", snap)
        self.assertIn("last_failure_time", snap)

    def test_from_dict_restores_failure_count(self):
        cb = self._cb(threshold=3)
        for _ in range(2):
            with self.assertRaises(ValueError):
                cb.call(_raise, ValueError("x"))
        snap = cb.to_dict()

        cb2 = self._cb(threshold=3)
        cb2.from_dict(snap)
        self.assertEqual(cb2._state.failure_count, 2)
        self.assertEqual(cb2._state.state, CircuitState.CLOSED)

    def test_failures_accumulate_across_snapshots(self):
        """
        Core cross-turn scenario: 2 failures in turn 1, 1 more in turn 2
        should open the circuit (threshold=3).
        """
        cb = self._cb(threshold=3)
        for _ in range(2):
            with self.assertRaises(ValueError):
                cb.call(_raise, ValueError("x"))
        snap = cb.to_dict()

        cb2 = self._cb(threshold=3)
        cb2.from_dict(snap)
        with self.assertRaises(ValueError):
            cb2.call(_raise, ValueError("x"))
        self.assertEqual(cb2.state, CircuitState.OPEN)

    def test_return_value_passes_through(self):
        cb = self._cb()
        result = cb.call(lambda: 42)
        self.assertEqual(result, 42)


class TestCircuitBreakerCustomThresholds(unittest.TestCase):

    def test_threshold_1(self):
        cb = CircuitBreaker("t1", failure_threshold=1)
        with self.assertRaises(RuntimeError):
            cb.call(_raise, RuntimeError("x"))
        self.assertEqual(cb.state, CircuitState.OPEN)

    def test_threshold_5(self):
        cb = CircuitBreaker("t5", failure_threshold=5)
        for _ in range(4):
            with self.assertRaises(RuntimeError):
                cb.call(_raise, RuntimeError("x"))
        self.assertEqual(cb.state, CircuitState.CLOSED)
        with self.assertRaises(RuntimeError):
            cb.call(_raise, RuntimeError("x"))
        self.assertEqual(cb.state, CircuitState.OPEN)


if __name__ == "__main__":
    unittest.main()
