"""Deterministic domain-aware local engine for zero-key operation & self-debug demos."""

from __future__ import annotations

import json
import re
from typing import Any


def _detect_topic(prompt: str) -> str:
    low = prompt.lower()
    if any(k in low for k in ("rate limit", "token bucket", "throttle", "sliding window")):
        return "rate_limiter"
    if any(k in low for k in ("lru", "cache", "ttl", "evict")):
        return "lru_cache"
    if any(k in low for k in ("interval", "merge", "schedule", "calendar", "overlap")):
        return "intervals"
    if any(k in low for k in ("dag", "topological", "graph", "dependency", "workflow")):
        return "dag_scheduler"
    if any(k in low for k in ("code", "python", "function", "implement", "algorithm", "bug", "fix", "api", "service")):
        return "general_code"
    if any(k in low for k in ("architecture", "design", "system", "scale", "distributed", "microservice")):
        return "architecture"
    return "research"


def local_plan(prompt: str, memory_summary: str = "", lessons: list[str] | None = None) -> dict[str, Any]:
    """Generate a domain-tailored DAG plan in structured JSON format."""
    topic = _detect_topic(prompt)
    is_coding = topic in {"rate_limiter", "lru_cache", "intervals", "dag_scheduler", "general_code"}
    context_note = " (incorporating conversational memory)" if memory_summary else ""

    if is_coding:
        nodes = [
            {
                "id": "t1_requirements",
                "title": "Extract Functional & Edge-Case Specs",
                "description": f"Analyze request requirements, edge cases, and failure modes for: {prompt}",
                "agent_role": "researcher",
                "dependencies": [],
                "acceptance_criteria": [
                    "List core functional requirements",
                    "Identify at least 3 boundary/edge cases",
                ],
                "requires_execution": False,
                "priority": 1,
                "max_retries": 2,
            },
            {
                "id": "t2_architecture",
                "title": "Design Module Interfaces & Contracts",
                "description": f"Define clean data structures, time/space complexity, and API signatures{context_note}.",
                "agent_role": "architect",
                "dependencies": [],
                "acceptance_criteria": [
                    "Specify public classes/functions and invariants",
                    "Document complexity and thread/async safety considerations",
                ],
                "requires_execution": False,
                "priority": 1,
                "max_retries": 2,
            },
            {
                "id": "t3_implementation",
                "title": "Implement & Verify Python Solution",
                "description": f"Write production-ready Python implementation and automated unit tests for: {prompt}",
                "agent_role": "coder",
                "dependencies": ["t1_requirements", "t2_architecture"],
                "acceptance_criteria": [
                    "Clean, typed Python implementation",
                    "All unit tests pass inside isolated Python sandbox",
                    "Handles empty, zero, and boundary inputs gracefully",
                ],
                "requires_execution": True,
                "priority": 2,
                "max_retries": 3,
            },
            {
                "id": "t4_synthesis",
                "title": "Synthesize Verified Deliverable",
                "description": "Combine verified architecture, code, test results, and self-debug history into final answer.",
                "agent_role": "synthesizer",
                "dependencies": ["t3_implementation"],
                "acceptance_criteria": [
                    "Summarize architecture, verified code, and execution telemetry",
                ],
                "requires_execution": False,
                "priority": 3,
                "max_retries": 2,
            },
        ]
        strategy = (
            "Parallel discovery wave (Researcher + Architect) -> Sandboxed Code & Self-Debug wave (Coder/Debugger) -> Final Synthesis."
        )
        domain = "software_engineering"
    elif topic == "architecture":
        nodes = [
            {
                "id": "t1_constraints",
                "title": "Analyze Scale & Reliability Constraints",
                "description": f"Identify SLA targets, bottlenecks, and failure scenarios for: {prompt}",
                "agent_role": "researcher",
                "dependencies": [],
                "acceptance_criteria": [
                    "Quantify throughput/latency assumptions",
                    "Enumerate failure modes and recovery strategies",
                ],
                "requires_execution": False,
                "priority": 1,
                "max_retries": 2,
            },
            {
                "id": "t2_blueprint",
                "title": "Design Layered System Blueprint",
                "description": f"Produce modular component architecture, data flow, and Redis/API contracts{context_note}.",
                "agent_role": "architect",
                "dependencies": ["t1_constraints"],
                "acceptance_criteria": [
                    "Define clear module boundaries and data flow",
                    "Include fault tolerance and observability plan",
                ],
                "requires_execution": False,
                "priority": 2,
                "max_retries": 2,
            },
            {
                "id": "t3_synthesis",
                "title": "Synthesize Executive Architecture Spec",
                "description": "Deliver cohesive, actionable system blueprint with trade-offs.",
                "agent_role": "synthesizer",
                "dependencies": ["t2_blueprint"],
                "acceptance_criteria": ["Clear component breakdown and trade-off summary"],
                "requires_execution": False,
                "priority": 3,
                "max_retries": 2,
            },
        ]
        strategy = "Constraint discovery -> Layered architecture blueprint -> Executive synthesis."
        domain = "system_architecture"
    else:
        nodes = [
            {
                "id": "t1_research",
                "title": "Decompose Topic & Key Evidence",
                "description": f"Break down core questions and technical criteria for: {prompt}",
                "agent_role": "researcher",
                "dependencies": [],
                "acceptance_criteria": ["Cover primary concepts and edge considerations"],
                "requires_execution": False,
                "priority": 1,
                "max_retries": 2,
            },
            {
                "id": "t2_structure",
                "title": "Structure Recommendations & Design",
                "description": f"Organize actionable framework and implementation guidance{context_note}.",
                "agent_role": "architect",
                "dependencies": ["t1_research"],
                "acceptance_criteria": ["Actionable recommendations with clear rationale"],
                "requires_execution": False,
                "priority": 2,
                "max_retries": 2,
            },
            {
                "id": "t3_synthesis",
                "title": "Synthesize Final Response",
                "description": "Produce concise, structured deliverable addressing the user's request.",
                "agent_role": "synthesizer",
                "dependencies": ["t2_structure"],
                "acceptance_criteria": ["Complete and well-structured answer"],
                "requires_execution": False,
                "priority": 3,
                "max_retries": 2,
            },
        ]
        strategy = "Research decomposition -> Structured framing -> Final synthesis."
        domain = "technical_analysis"

    if lessons:
        strategy += f" Applied {len(lessons)} episodic lesson(s)."

    return {
        "goal": f"Deliver a verified, production-grade solution for: {prompt.strip()[:180]}",
        "strategy": strategy,
        "domain": domain,
        "nodes": nodes,
    }


def local_research(prompt: str, context: str = "") -> dict[str, Any]:
    """Produce structured requirements and edge-case analysis."""
    topic = _detect_topic(prompt)
    edge_cases = {
        "rate_limiter": [
            "Zero or negative capacity/refill_rate must raise ValueError immediately.",
            "Clock precision & burst clamping: tokens must never exceed max capacity.",
            "Concurrent/rapid calls within sub-millisecond intervals should behave deterministically.",
        ],
        "lru_cache": [
            "Capacity <= 0 should raise ValueError or act as no-op cleanly.",
            "Expired TTL entries must not be returned on get() and must free capacity.",
            "Updating an existing key should refresh both recency and TTL.",
        ],
        "intervals": [
            "Empty input list returns empty list without IndexError.",
            "Unsorted intervals and touching endpoints ([1, 3], [3, 5]) must merge properly.",
            "Nested intervals ([1, 10], [2, 5]) must preserve outer bounds.",
        ],
        "dag_scheduler": [
            "Cycle detection must raise an explicit ValueError rather than looping infinitely.",
            "Independent tasks should group into the same parallel execution wave.",
            "Unknown dependency IDs must fail validation cleanly.",
        ],
    }.get(
        topic,
        [
            "Empty, None, or malformed inputs must be validated with clear errors.",
            "Boundary values (0, 1, max limits) must be verified by unit tests.",
            "State mutations should remain isolated and idempotent on retries.",
        ],
    )
    mem_note = " Prior session context was incorporated into requirements." if context.strip() else ""
    return {
        "summary": f"Extracted requirements & {len(edge_cases)} critical edge cases for `{topic}`.{mem_note}",
        "content": (
            f"### Requirements & Edge-Case Analysis (`{topic}`)\n"
            + "\n".join(f"- **Edge Case {i+1}:** {ec}" for i, ec in enumerate(edge_cases))
            + (f"\n\n**Session Context Carryover:**\n{context[:400]}" if context.strip() else "")
        ),
    }


def local_architect(prompt: str, upstream: str = "") -> dict[str, Any]:
    """Produce modular system design and interface contracts."""
    topic = _detect_topic(prompt)
    blueprints = {
        "rate_limiter": (
            "### Architecture: Token Bucket Rate Limiter\n"
            "- **Class:** `TokenBucketLimiter(capacity: float, refill_rate: float, clock: Callable[[], float])`\n"
            "- **Complexity:** $O(1)$ time and $O(1)$ space per `allow(tokens=1)` check.\n"
            "- **Invariants:** Refill is computed lazily via elapsed monotonic time; tokens are clamped to `[0, capacity]`."
        ),
        "lru_cache": (
            "### Architecture: TTL-Aware LRU Cache\n"
            "- **Class:** `TTLLRUCache(capacity: int, default_ttl: float, clock: Callable[[], float])`\n"
            "- **Data Structure:** `collections.OrderedDict` storing `(value, expires_at)` tuples.\n"
            "- **Complexity:** $O(1)$ amortized `get` and `put` with lazy + bounded expiration."
        ),
        "intervals": (
            "### Architecture: Interval Merger\n"
            "- **Function:** `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`\n"
            "- **Complexity:** $O(n \\log n)$ sort + $O(n)$ single linear sweep.\n"
            "- **Invariants:** Guards empty input first; merges when `next_start <= current_end`."
        ),
    }
    body = blueprints.get(
        topic,
        (
            "### Modular Architecture Blueprint\n"
            "- **Separation of Concerns:** Isolate pure domain logic from I/O, validation, and retry wrappers.\n"
            "- **Contracts:** Enforce typed Pydantic/dataclass inputs with explicit boundary validation.\n"
            "- **Observability:** Emit structured telemetry and deterministic health/test assertions."
        ),
    )
    if upstream:
        body += f"\n\n**Aligned with Upstream Specs:** Verified against {len(upstream.splitlines())} spec lines."
    return {
        "summary": f"Defined clean interfaces, invariants, and complexity contracts for `{topic}`.",
        "content": body,
    }


def local_code_generation(
    prompt: str,
    *,
    simulate_initial_bug: bool = True,
    attempt: int = 1,
    debug_feedback: str = "",
) -> dict[str, Any]:
    """Generate real runnable Python code + tests; attempt 1 can contain a real bug for self-debug demo."""
    topic = _detect_topic(prompt)
    introduce_bug = simulate_initial_bug and attempt == 1 and not debug_feedback

    if topic == "rate_limiter":
        if introduce_bug:
            code = '''from typing import Callable
import time


class TokenBucketLimiter:
    """Thread-safe style Token Bucket rate limiter with injectable monotonic clock."""

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # BUG (intentional attempt-1 defect): missing validation on capacity/refill_rate
        # and inverted condition when checking available tokens!
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.clock = clock
        self.tokens = float(capacity)
        self.last_refill = self.clock()

    def _refill(self) -> None:
        now = self.clock()
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

    def allow(self, cost: float = 1.0) -> bool:
        self._refill()
        if self.tokens > cost:  # BUG: fails exact boundary (self.tokens == cost)
            self.tokens -= cost
            return True
        return False
'''
        else:
            code = '''from typing import Callable
import time


class TokenBucketLimiter:
    """Deterministic Token Bucket rate limiter with injectable monotonic clock."""

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0 or refill_rate < 0:
            raise ValueError("capacity must be > 0 and refill_rate must be >= 0")
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.clock = clock
        self.tokens = float(capacity)
        self.last_refill = self.clock()

    def _refill(self) -> None:
        now = self.clock()
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

    def allow(self, cost: float = 1.0) -> bool:
        if cost <= 0:
            raise ValueError("cost must be > 0")
        self._refill()
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
'''
        tests = '''now = [0.0]
limiter = TokenBucketLimiter(capacity=2.0, refill_rate=1.0, clock=lambda: now[0])
assert limiter.allow(1.0) is True
assert limiter.allow(1.0) is True, "Exact boundary token consumption (1.0 == 1.0) must succeed"
assert limiter.allow(1.0) is False
now[0] += 1.5
assert limiter.allow(1.0) is True
try:
    TokenBucketLimiter(capacity=0, refill_rate=1.0)
    raise AssertionError("Zero capacity should raise ValueError")
except ValueError:
    pass
print("ALL_TESTS_PASSED: TokenBucketLimiter verified (5/5 assertions)")
'''
    elif topic == "lru_cache":
        if introduce_bug:
            code = '''from collections import OrderedDict
from typing import Any, Callable
import time


class TTLLRUCache:
    """LRU Cache with per-entry TTL expiration."""

    def __init__(self, capacity: int, default_ttl: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.capacity = capacity
        self.default_ttl = default_ttl
        self.clock = clock
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def put(self, key: str, value: Any, ttl: float | None = None) -> None:
        expires_at = self.clock() + (ttl if ttl is not None else self.default_ttl)
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (value, expires_at)
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)

    def get(self, key: str) -> Any:
        if key not in self._store:
            return None
        value, _expires_at = self._store[key]
        # BUG: forgot to check TTL expiration!
        self._store.move_to_end(key)
        return value
'''
        else:
            code = '''from collections import OrderedDict
from typing import Any, Callable
import time


class TTLLRUCache:
    """O(1) LRU Cache with deterministic TTL expiration."""

    def __init__(self, capacity: int, default_ttl: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = capacity
        self.default_ttl = default_ttl
        self.clock = clock
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def put(self, key: str, value: Any, ttl: float | None = None) -> None:
        expires_at = self.clock() + (ttl if ttl is not None else self.default_ttl)
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (value, expires_at)
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)

    def get(self, key: str) -> Any:
        if key not in self._store:
            return None
        value, expires_at = self._store[key]
        if self.clock() >= expires_at:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return value
'''
        tests = '''now = [100.0]
cache = TTLLRUCache(capacity=2, default_ttl=5.0, clock=lambda: now[0])
cache.put("a", 1)
cache.put("b", 2)
assert cache.get("a") == 1
cache.put("c", 3)  # evicts "b"
assert cache.get("b") is None
now[0] += 6.0
assert cache.get("a") is None, "Expired key must return None"
print("ALL_TESTS_PASSED: TTLLRUCache verified (4/4 assertions)")
'''
    else:
        if introduce_bug:
            code = '''from typing import Iterable


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching closed intervals."""
    ordered = sorted(intervals, key=lambda pair: pair[0])
    # BUG: crashes with IndexError on empty input!
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged
'''
        else:
            code = '''from typing import Iterable


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching closed intervals in O(n log n)."""
    ordered = sorted((tuple(pair) for pair in intervals), key=lambda pair: (pair[0], pair[1]))
    if not ordered:
        return []
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged
'''
        tests = '''assert merge_intervals([]) == [], "Empty list must return [] cleanly"
assert merge_intervals([(5, 7), (1, 3), (2, 6)]) == [(1, 7)]
assert merge_intervals([(1, 3), (3, 5), (8, 10)]) == [(1, 5), (8, 10)]
assert merge_intervals([(1, 10), (2, 4)]) == [(1, 10)]
print("ALL_TESTS_PASSED: merge_intervals verified (4/4 assertions)")
'''

    return {
        "summary": f"Generated Python implementation and verification suite for `{topic}` (attempt {attempt}).",
        "content": f"Implemented `{topic}` solution with deterministic unit tests.",
        "code": code,
        "tests": tests,
    }


def local_debug_patch(prompt: str, failing_code: str, traceback_text: str, tests: str) -> dict[str, Any]:
    """Inspect real Python traceback and produce targeted diagnostic + patched code."""
    diagnosis_lines: list[str] = []
    if "IndexError" in traceback_text:
        diagnosis_lines.append("Root cause: Unhandled empty input caused IndexError on `ordered[0]`.")
        diagnosis_lines.append("Fix: Add explicit early-return `if not ordered: return []` guard.")
    elif "AssertionError" in traceback_text and "boundary" in traceback_text.lower():
        diagnosis_lines.append("Root cause: Strict `>` check rejected exact boundary `tokens == cost`, and missing `__init__` validation.")
        diagnosis_lines.append("Fix: Change comparison to `self.tokens >= cost` and validate `capacity > 0`, `refill_rate >= 0`.")
    elif "AssertionError" in traceback_text and "Expired" in traceback_text:
        diagnosis_lines.append("Root cause: `get()` returned cached entry without checking `self.clock() >= expires_at`.")
        diagnosis_lines.append("Fix: Evict expired entries lazily inside `get()` and validate `capacity > 0`.")
    else:
        diagnosis_lines.append("Root cause: Failing boundary assertion or validation error identified in sandbox stderr.")
        diagnosis_lines.append("Fix: Apply boundary guards and invariant checks.")

    repaired = local_code_generation(
        prompt,
        simulate_initial_bug=False,
        attempt=2,
        debug_feedback="\n".join(diagnosis_lines),
    )
    return {
        "diagnosis": " ".join(diagnosis_lines),
        "patched_code": repaired["code"],
        "tests": tests or repaired["tests"],
        "lesson_symptom": traceback_text.strip().splitlines()[-1][:180] if traceback_text.strip() else "AssertionError",
        "lesson_root_cause": diagnosis_lines[0],
        "lesson_resolution": diagnosis_lines[-1],
    }


def local_evaluate(
    task_title: str,
    acceptance_criteria: list[str],
    content: str,
    requires_execution: bool,
    exit_code: int | None,
) -> dict[str, Any]:
    """Score output deterministically across 4 quality dimensions."""
    has_content = len(content.strip()) >= 40
    exec_ok = (exit_code == 0) if requires_execution else True

    correctness = 0.96 if (exec_ok and has_content) else (0.35 if requires_execution else 0.78)
    completeness = 0.92 if len(content.strip()) >= 100 else 0.72
    clarity = 0.93 if ("\n" in content or "###" in content or "-" in content) else 0.76
    groundedness = 0.95 if exec_ok else 0.45

    overall = round(
        0.35 * correctness + 0.25 * completeness + 0.20 * clarity + 0.20 * groundedness,
        3,
    )
    passed = overall >= 0.75 and exec_ok

    critique = (
        f"Task '{task_title}' satisfied all {len(acceptance_criteria)} acceptance criteria."
        if passed
        else f"Task '{task_title}' failed verification (sandbox exit_code={exit_code})."
    )
    suggestions = [] if passed else ["Fix failing sandbox assertions and verify boundary inputs."]
    return {
        "correctness": correctness,
        "completeness": completeness,
        "clarity": clarity,
        "groundedness": groundedness,
        "overall_score": overall,
        "passed": passed,
        "critique": critique,
        "suggestions": suggestions,
    }


def local_synthesize(prompt: str, node_summaries: list[str], debug_count: int) -> str:
    """Synthesize verified multi-agent artifacts into a crisp executive final response."""
    bullets = "\n".join(f"- {item}" for item in node_summaries)
    debug_note = (
        f"\n- **Self-Debugging Recovery:** Detected and automatically repaired {debug_count} execution failure(s) via traceback diagnosis before final verification."
        if debug_count > 0
        else ""
    )
    return (
        f"## Verified Hierarchical Multi-Agent Solution\n\n"
        f"**Request:** {prompt.strip()}\n\n"
        f"### Execution Summary\n"
        f"{bullets}{debug_note}\n\n"
        f"All dependent DAG waves completed and passed automated evaluation gating."
    )
