"""REST API and SSE streaming endpoints for orchestration, memory, telemetry, and benchmarks."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from app.orchestrator.engine import HierarchicalOrchestrator
from app.schemas.models import (
    BenchmarkReport,
    BenchmarkScenarioResult,
    RunRequest,
    RunState,
    RunStatus,
)

router = APIRouter(prefix="/api/v1", tags=["multi-agent-platform"])


def _get_orchestrator(request: Request) -> HierarchicalOrchestrator:
    return request.app.state.orchestrator


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    """Return runtime status, Redis memory backend mode, LLM providers, and circuit states."""
    orch = _get_orchestrator(request)
    return {
        "status": "healthy",
        "memory_backend": orch.memory.backend_name,
        "available_providers": orch.llm.available_providers(),
        "circuit_breakers": orch.breakers.snapshot(),
    }


@router.post("/runs")
async def create_run(
    payload: RunRequest,
    request: Request,
    background: bool = Query(
        default=False,
        description="Run asynchronously and stream updates via /runs/{run_id}/stream",
    ),
) -> dict[str, Any]:
    """Launch a hierarchical multi-agent workflow (sync or background SSE mode)."""
    orch = _get_orchestrator(request)
    if not background:
        state = await orch.execute_run(payload)
        return state.model_dump(mode="json")

    run_id = uuid4().hex[:12]
    initial = RunState(
        run_id=run_id,
        session_id=payload.session_id,
        prompt=payload.prompt,
        provider_mode=payload.provider or orch.settings.default_provider,
        status=RunStatus.QUEUED,
    )
    await orch.memory.save_run(initial)

    async def _runner() -> None:
        await orch.execute_run(payload, run_id=run_id)

    task = asyncio.create_task(_runner())
    bg_tasks: set[asyncio.Task[Any]] = request.app.state.background_tasks
    bg_tasks.add(task)
    task.add_done_callback(bg_tasks.discard)
    return {"run_id": run_id, "status": "queued", "stream_url": f"/api/v1/runs/{run_id}/stream"}


@router.get("/runs")
async def list_runs(request: Request, limit: int = Query(default=15, ge=1, le=50)) -> list[dict[str, Any]]:
    """List recent orchestration runs persisted in Redis."""
    orch = _get_orchestrator(request)
    runs = await orch.memory.list_runs(limit=limit)
    return [
        {
            "run_id": r.run_id,
            "session_id": r.session_id,
            "prompt": r.prompt[:120],
            "status": r.status.value,
            "overall_score": r.overall_score,
            "self_debug_count": r.self_debug_count,
            "total_latency_ms": r.total_latency_ms,
            "created_at": r.created_at.isoformat(),
        }
        for r in runs
    ]


@router.get("/runs/{run_id}")
async def get_run(run_id: str, request: Request) -> dict[str, Any]:
    """Fetch complete persisted RunState including DAG, debug attempts, evals, and messages."""
    orch = _get_orchestrator(request)
    run = await orch.memory.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return run.model_dump(mode="json")


@router.get("/runs/{run_id}/stream")
async def stream_run(run_id: str, request: Request) -> StreamingResponse:
    """Stream live A2A communication and task lifecycle events over Server-Sent Events."""
    orch = _get_orchestrator(request)
    queue = orch.bus.subscribe(run_id)

    async def event_generator():
        try:
            existing = await orch.memory.get_run(run_id)
            if existing and existing.status in (
                RunStatus.COMPLETED,
                RunStatus.PARTIAL,
                RunStatus.FAILED,
            ):
                for msg in existing.messages:
                    yield f"event: agent_message\ndata: {msg.model_dump_json()}\n\n"
                if existing.task_graph:
                    yield f"event: plan_ready\ndata: {json.dumps({'task_graph': existing.task_graph.model_dump(mode='json')})}\n\n"
                yield f"event: run_completed\ndata: {json.dumps({'run_id': run_id, 'status': existing.status.value})}\n\n"
                return

            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"event: {event['event']}\ndata: {json.dumps(event['data'], default=str)}\n\n"
                    if event["event"] in ("run_completed", "run_failed"):
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            orch.bus.unsubscribe(run_id, queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/sessions")
async def list_sessions(request: Request) -> list[str]:
    """List active conversational session IDs stored in Redis."""
    orch = _get_orchestrator(request)
    return await orch.memory.list_sessions()


@router.get("/sessions/{session_id}")
async def get_session_memory(session_id: str, request: Request) -> dict[str, Any]:
    """Return Redis-backed conversational turns and rolling summary for a session."""
    orch = _get_orchestrator(request)
    return await orch.memory.get_session_context(session_id)


@router.delete("/sessions/{session_id}")
async def clear_session_memory(session_id: str, request: Request) -> dict[str, str]:
    """Clear Redis conversational history for a session."""
    orch = _get_orchestrator(request)
    await orch.memory.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@router.get("/memory/keys")
async def inspect_redis_keys(request: Request) -> list[dict[str, Any]]:
    """Inspect active Redis memory keys, data structures, sizes, and TTLs."""
    orch = _get_orchestrator(request)
    return await orch.memory.inspect_keys()


@router.get("/lessons")
async def list_episodic_lessons(request: Request) -> list[dict[str, Any]]:
    """Return episodic self-debugging lessons persisted in Redis."""
    orch = _get_orchestrator(request)
    lessons = await orch.memory.list_lessons()
    return [l.model_dump(mode="json") for l in lessons]


@router.get("/agents")
async def list_agents(request: Request) -> dict[str, Any]:
    """Return specialized agent definitions, circuit breaker states, and live telemetry."""
    orch = _get_orchestrator(request)
    telemetry = await orch.memory.get_all_telemetry(orch.breakers.snapshot())
    return {
        "planner": {
            "role": orch.planner.role.value,
            "name": orch.planner.name,
            "description": orch.planner.description,
            "capabilities": orch.planner.capabilities,
        },
        "agents": orch.registry.describe_all(),
        "telemetry": [t.model_dump(mode="json") for t in telemetry],
        "circuit_breakers": orch.breakers.snapshot(),
    }


@router.post("/evals/benchmark", response_model=BenchmarkReport)
async def run_benchmark(request: Request) -> BenchmarkReport:
    """Execute built-in multi-agent benchmark suite verifying planning, self-debugging, and evals."""
    orch = _get_orchestrator(request)
    scenarios = [
        ("Token Bucket Rate Limiter (Self-Debug)", "Implement a thread-safe Token Bucket rate limiter in Python with boundary tests"),
        ("TTL LRU Cache (Self-Debug)", "Build an O(1) LRU cache with TTL expiration in Python and verify edge cases"),
        ("Interval Merger & Scheduler", "Implement an interval merger function in Python handling empty and overlapping intervals"),
    ]
    results: list[BenchmarkScenarioResult] = []
    for idx, (name, prompt) in enumerate(scenarios, start=1):
        run = await orch.execute_run(
            RunRequest(
                prompt=prompt,
                session_id=f"benchmark-session-{idx}",
                provider="local",
                simulate_initial_bug=True,
            )
        )
        completed = sum(1 for r in run.tasks.values() if r.status.value == "completed")
        passed = run.status == RunStatus.COMPLETED and run.overall_score >= 0.80
        results.append(
            BenchmarkScenarioResult(
                name=name,
                run_id=run.run_id,
                status=run.status,
                tasks_total=len(run.tasks),
                tasks_completed=completed,
                self_debug_recoveries=run.self_debug_count,
                overall_score=run.overall_score,
                latency_ms=run.total_latency_ms,
                passed=passed,
            )
        )

    passed_count = sum(1 for r in results if r.passed)
    avg_score = round(sum(r.overall_score for r in results) / len(results), 3) if results else 0.0
    total_debugs = sum(r.self_debug_recoveries for r in results)
    return BenchmarkReport(
        total_scenarios=len(results),
        passed_scenarios=passed_count,
        pass_rate=round(passed_count / len(results), 3) if results else 0.0,
        avg_score=avg_score,
        total_self_debug_recoveries=total_debugs,
        results=results,
    )
