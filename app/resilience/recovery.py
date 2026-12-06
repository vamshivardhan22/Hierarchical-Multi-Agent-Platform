"""Fault-tolerance utilities: CircuitBreaker, exponential backoff, and isolated Python sandbox."""

from __future__ import annotations

import asyncio
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")


class CircuitOpenError(RuntimeError):
    """Raised when an agent or provider circuit breaker is currently open."""


class CircuitBreaker:
    """Three-state circuit breaker (closed -> open -> half_open) for error isolation."""

    def __init__(self, name: str, failure_threshold: int = 3, reset_seconds: float = 30.0) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self.failure_count = 0
        self.state = "closed"
        self.opened_at: float | None = None

    def current_state(self) -> str:
        """Compute active circuit state, transitioning open -> half_open after cooldown."""
        if self.state == "open" and self.opened_at is not None:
            if (time.monotonic() - self.opened_at) >= self.reset_seconds:
                self.state = "half_open"
        return self.state

    def allow_request(self) -> bool:
        """Return True if a call is permitted under the current circuit state."""
        state = self.current_state()
        return state in ("closed", "half_open")

    def record_success(self) -> None:
        """Reset failure counter and close circuit after a successful call."""
        self.failure_count = 0
        self.state = "closed"
        self.opened_at = None

    def record_failure(self) -> None:
        """Increment failure counter and trip circuit open if threshold is reached."""
        self.failure_count += 1
        if self.failure_count >= self.failure_threshold or self.state == "half_open":
            self.state = "open"
            self.opened_at = time.monotonic()


class CircuitBreakerRegistry:
    """Manages per-agent/provider circuit breakers."""

    def __init__(self, failure_threshold: int = 3, reset_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, name: str) -> CircuitBreaker:
        """Get or lazily initialize a named circuit breaker."""
        if name not in self._breakers:
            self._breakers[name] = CircuitBreaker(
                name=name,
                failure_threshold=self.failure_threshold,
                reset_seconds=self.reset_seconds,
            )
        return self._breakers[name]

    def snapshot(self) -> dict[str, str]:
        """Return mapping of breaker name -> current state."""
        return {name: breaker.current_state() for name, breaker in self._breakers.items()}


async def retry_with_backoff(
    operation: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.25,
    max_delay: float = 4.0,
    retry_on: tuple[type[Exception], ...] = (Exception,),
) -> T:
    """Execute an async operation with bounded exponential backoff and jitter."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await operation()
        except retry_on as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            jitter = random.uniform(0.0, delay * 0.25)
            await asyncio.sleep(delay + jitter)
    assert last_exc is not None
    raise last_exc


@dataclass
class SandboxResult:
    """Captured output from executing generated Python code in an isolated subprocess."""

    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool = False

    @property
    def passed(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


class PythonSandbox:
    """Executes Python snippets and unit tests in an isolated temporary directory."""

    def __init__(self, timeout_seconds: float = 5.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def execute(self, code: str, tests: str = "") -> SandboxResult:
        """Run code + tests in a separate subprocess with strict timeout enforcement."""
        combined = code.strip()
        if tests.strip():
            combined = f"{combined}\n\n# --- Automated Verification Tests ---\n{tests.strip()}\n"

        return await asyncio.to_thread(self._run_sync, combined)

    def _run_sync(self, source: str) -> SandboxResult:
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="hmap_sandbox_") as tmp_dir:
            script_path = os.path.join(tmp_dir, "solution_under_test.py")
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(source)

            env = {
                "PATH": os.environ.get("PATH", ""),
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                "TEMP": tmp_dir,
                "TMP": tmp_dir,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONIOENCODING": "utf-8",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", script_path],
                    cwd=tmp_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
                elapsed = round((time.perf_counter() - started) * 1000, 2)
                return SandboxResult(
                    exit_code=proc.returncode,
                    stdout=proc.stdout[-4000:],
                    stderr=proc.stderr[-4000:],
                    duration_ms=elapsed,
                    timed_out=False,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed = round((time.perf_counter() - started) * 1000, 2)
                return SandboxResult(
                    exit_code=124,
                    stdout=(exc.stdout or "")[-2000:] if isinstance(exc.stdout, str) else "",
                    stderr=f"TimeoutError: Sandbox execution exceeded {self.timeout_seconds}s.",
                    duration_ms=elapsed,
                    timed_out=True,
                )
