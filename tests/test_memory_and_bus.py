"""Tests for Redis-backed conversational memory, blackboard, episodic lessons, and A2A bus."""

from __future__ import annotations

import asyncio

import fakeredis.aioredis
import pytest

from app.bus.message_bus import MessageBus
from app.config import Settings
from app.memory.redis_store import RedisMemoryStore
from app.schemas.models import (
    AgentEnvelope,
    EpisodicLesson,
    ExecutionArtifact,
    Performative,
    SessionTurn,
)


@pytest.mark.asyncio
async def test_conversational_memory_window_and_summary() -> None:
    settings = Settings(max_memory_turns=3, redis_fallback_to_memory=True)
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = RedisMemoryStore(settings=settings, client=client)
    await store.connect()

    try:
        for i in range(5):
            await store.append_turn(
                "sess-1",
                SessionTurn(role="user" if i % 2 == 0 else "assistant", content=f"turn-{i}"),
            )

        turns = await store.get_session_turns("sess-1")
        summary = await store.get_session_summary("sess-1")
        assert len(turns) == 3
        assert [t.content for t in turns] == ["turn-2", "turn-3", "turn-4"]
        assert "turn-0" in summary and "turn-1" in summary

        await store.clear_session("sess-1")
        assert await store.get_session_turns("sess-1") == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_blackboard_and_episodic_lessons() -> None:
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = RedisMemoryStore(client=client)
    await store.connect()

    try:
        art = ExecutionArtifact(summary="Spec", content="Details", code="x = 1")
        await store.write_blackboard("run-42", "t1", art)
        loaded = await store.read_blackboard("run-42", ["t1"])
        assert loaded["t1"].code == "x = 1"

        await store.save_lesson(
            EpisodicLesson(
                domain="software_engineering",
                symptom="IndexError on empty list in merge_intervals",
                root_cause="Missing empty check",
                resolution="Return [] early if input is empty",
            )
        )
        matches = await store.retrieve_relevant_lessons("merge_intervals empty list")
        assert len(matches) == 1
        assert matches[0].hit_count == 1
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_message_bus_streaming_and_history() -> None:
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    bus = MessageBus(redis_client=client)
    queue = bus.subscribe("run-99")

    env = AgentEnvelope(
        run_id="run-99",
        task_id="t1",
        sender="planner",
        receiver="coder",
        performative=Performative.REQUEST,
        summary="Implement feature",
    )
    await bus.publish_envelope(env)

    received = await asyncio.wait_for(queue.get(), timeout=1.0)
    assert received["event"] == "agent_message"
    assert received["data"]["sender"] == "planner"
    assert len(bus.get_history("run-99")) == 1

    bus.unsubscribe("run-99", queue)
    await client.aclose()
