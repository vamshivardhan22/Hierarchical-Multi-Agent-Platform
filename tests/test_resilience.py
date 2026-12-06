"""Tests for circuit breakers, retry backoff, Python sandbox, and DAG cycle validation."""

from __future__ import annotations

import pytest

from app.resilience.recovery import CircuitBreaker, PythonSandbox, retry_with_backoff
from app.schemas.models import AgentRole, TaskGraph, TaskNode


def test_circuit_breaker_transitions() -> None:
    cb = CircuitBreaker("coder", failure_threshold=2, reset_seconds=0.05)
    assert cb.current_state() == "closed"
    assert cb.allow_request() is True

    cb.record_failure()
    assert cb.current_state() == "closed"
    cb.record_failure()
    assert cb.current_state() == "open"
    assert cb.allow_request() is False


@pytest.mark.asyncio
async def test_retry_with_backoff_recovers() -> None:
    attempts = 0

    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise ValueError("transient error")
        return "ok"

    result = await retry_with_backoff(flaky, max_attempts=3, base_delay=0.01)
    assert result == "ok"
    assert attempts == 2


@pytest.mark.asyncio
async def test_python_sandbox_executes_and_captures_failure() -> None:
    sandbox = PythonSandbox(timeout_seconds=3.0)
    ok_res = await sandbox.execute("def add(a, b): return a + b", "assert add(2, 3) == 5\nprint('PASS')")
    assert ok_res.passed is True
    assert "PASS" in ok_res.stdout

    fail_res = await sandbox.execute("def add(a, b): return a - b", "assert add(2, 3) == 5")
    assert fail_res.passed is False
    assert "AssertionError" in fail_res.stderr


def test_task_graph_cycle_detection() -> None:
    a = TaskNode(id="a", title="A", description="A", agent_role=AgentRole.RESEARCHER, dependencies=["b"])
    b = TaskNode(id="b", title="B", description="B", agent_role=AgentRole.ARCHITECT, dependencies=["a"])
    graph = TaskGraph(goal="Cycle test", strategy="None", nodes=[a, b])
    with pytest.raises(ValueError, match="cyclic"):
        graph.topological_waves()
