"""Tests for HierarchicalOrchestrator DAG waves, self-debugging repair, eval gating, and replanning."""

from __future__ import annotations

import fakeredis.aioredis
import pytest

from app.agents.base import AgentContext, AgentOutput, BaseAgent
from app.bus.message_bus import MessageBus
from app.config import Settings
from app.llm.providers import LLMRouter
from app.memory.redis_store import RedisMemoryStore
from app.orchestrator.engine import HierarchicalOrchestrator
from app.schemas.models import (
    AgentRole,
    ExecutionArtifact,
    RunRequest,
    RunStatus,
    TaskNode,
    TaskStatus,
)


@pytest.mark.asyncio
async def test_orchestrator_self_debugging_and_episodic_memory() -> None:
    settings = Settings(default_provider="local", redis_fallback_to_memory=True)
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    memory = RedisMemoryStore(settings=settings, client=client)
    await memory.connect()
    bus = MessageBus(redis_client=memory.client)
    orch = HierarchicalOrchestrator(memory=memory, bus=bus, llm=LLMRouter(settings), settings=settings)

    try:
        run = await orch.execute_run(
            RunRequest(
                prompt="Implement a Token Bucket rate limiter in Python with boundary tests",
                session_id="orch-test-sess",
                provider="local",
                simulate_initial_bug=True,
            )
        )
        assert run.status == RunStatus.COMPLETED
        assert run.self_debug_count >= 1
        assert run.overall_score >= 0.80

        coder_rec = run.tasks["t3_implementation"]
        assert coder_rec.status == TaskStatus.COMPLETED
        assert len(coder_rec.debug_history) >= 1
        assert coder_rec.debug_history[-1].passed is True
        assert coder_rec.artifact is not None
        assert coder_rec.artifact.exit_code == 0

        # Conversational memory & episodic lessons were persisted in Redis
        turns = await memory.get_session_turns("orch-test-sess")
        assert len(turns) == 2
        lessons = await memory.list_lessons()
        assert len(lessons) >= 1
    finally:
        await memory.close()


@pytest.mark.asyncio
async def test_orchestrator_triggers_dynamic_replan_on_failing_agent() -> None:
    class FailingResearcher(BaseAgent):
        role = AgentRole.RESEARCHER
        name = "Broken Researcher"
        description = "Always raises error"
        capabilities = []

        async def execute(self, node: TaskNode, ctx: AgentContext) -> AgentOutput:
            raise RuntimeError("Simulated upstream researcher outage")

    settings = Settings(default_provider="local", redis_fallback_to_memory=True, max_debug_retries=2)
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    memory = RedisMemoryStore(settings=settings, client=client)
    await memory.connect()
    bus = MessageBus(redis_client=memory.client)
    orch = HierarchicalOrchestrator(memory=memory, bus=bus, llm=LLMRouter(settings), settings=settings)
    orch.registry.register(FailingResearcher(orch.llm))

    try:
        run = await orch.execute_run(
            RunRequest(
                prompt="Design a distributed notification system architecture",
                session_id="replan-sess",
                provider="local",
            )
        )
        assert run.replan_count >= 1
        assert "t1_constraints_recovery" in run.tasks
        assert run.tasks["t1_constraints_recovery"].status == TaskStatus.COMPLETED
        assert run.status in (RunStatus.PARTIAL, RunStatus.COMPLETED)
    finally:
        await memory.close()
