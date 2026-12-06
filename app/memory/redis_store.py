"""Async Redis-backed memory layer with graceful in-memory fakeredis fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import fakeredis.aioredis
import redis.asyncio as aioredis

from app.config import Settings, get_settings
from app.schemas.models import (
    AgentTelemetry,
    EpisodicLesson,
    ExecutionArtifact,
    RunState,
    SessionTurn,
)

logger = logging.getLogger(__name__)

KEY_PREFIX = "hmap"


class RedisMemoryStore:
    """Manages conversational turns, shared run blackboards, episodic lessons, and telemetry."""

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = client
        self.backend_name: str = "uninitialized"

    async def connect(self) -> None:
        """Connect to Redis, falling back to fakeredis if configured and daemon is offline."""
        if self.client is not None:
            try:
                await self.client.ping()
                self.backend_name = (
                    "fakeredis"
                    if isinstance(self.client, fakeredis.aioredis.FakeRedis)
                    else "redis"
                )
                return
            except Exception:
                pass

        try:
            candidate = aioredis.from_url(
                self.settings.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=1.5,
            )
            await candidate.ping()
            self.client = candidate
            self.backend_name = "redis"
            logger.info("Connected to live Redis backend at %s", self.settings.redis_url)
        except Exception as exc:
            if not self.settings.redis_fallback_to_memory:
                raise RuntimeError(
                    f"Redis connection failed ({exc}) and REDIS_FALLBACK_TO_MEMORY is disabled."
                ) from exc
            logger.warning(
                "Live Redis unreachable (%s); using in-process fakeredis backend.", exc
            )
            self.client = fakeredis.aioredis.FakeRedis(decode_responses=True)
            self.backend_name = "fakeredis"

    async def close(self) -> None:
        """Close underlying Redis client cleanly."""
        if self.client is not None:
            await self.client.aclose()
            self.client = None

    def _ensure_client(self) -> Any:
        if self.client is None:
            raise RuntimeError("RedisMemoryStore is not connected. Call connect() first.")
        return self.client

    # ------------------------------------------------------------------
    # Conversational Memory (Short-Term Window + Rolling Summary)
    # ------------------------------------------------------------------
    def _turns_key(self, session_id: str) -> str:
        return f"{KEY_PREFIX}:session:{session_id}:turns"

    def _summary_key(self, session_id: str) -> str:
        return f"{KEY_PREFIX}:session:{session_id}:summary"

    async def append_turn(self, session_id: str, turn: SessionTurn) -> None:
        """Append a turn to Redis list, applying sliding-window compression & TTL."""
        client = self._ensure_client()
        turns_key = self._turns_key(session_id)
        summary_key = self._summary_key(session_id)

        await client.rpush(turns_key, turn.model_dump_json())
        await client.sadd(f"{KEY_PREFIX}:sessions", session_id)
        await client.expire(turns_key, self.settings.session_ttl_seconds)

        total = await client.llen(turns_key)
        max_turns = self.settings.max_memory_turns
        if total > max_turns:
            overflow = total - max_turns
            evicted_raw = await client.lrange(turns_key, 0, overflow - 1)
            await client.ltrim(turns_key, overflow, -1)

            existing_summary = await client.get(summary_key) or ""
            snippets: list[str] = [existing_summary] if existing_summary else []
            for raw in evicted_raw:
                evicted = SessionTurn.model_validate_json(raw)
                text = evicted.summary or evicted.content[:140]
                snippets.append(f"[{evicted.role}] {text}")
            compressed = " | ".join(snippets)[-1200:]
            await client.set(summary_key, compressed, ex=self.settings.session_ttl_seconds)

    async def get_session_turns(self, session_id: str) -> list[SessionTurn]:
        """Return recent conversational turns for a session."""
        client = self._ensure_client()
        raw_items = await client.lrange(self._turns_key(session_id), 0, -1)
        return [SessionTurn.model_validate_json(item) for item in raw_items]

    async def get_session_summary(self, session_id: str) -> str:
        """Return rolling compressed summary of evicted older turns."""
        client = self._ensure_client()
        return await client.get(self._summary_key(session_id)) or ""

    async def get_session_context(self, session_id: str) -> dict[str, Any]:
        """Return full conversational memory view (summary + recent turns)."""
        turns = await self.get_session_turns(session_id)
        summary = await self.get_session_summary(session_id)
        return {
            "session_id": session_id,
            "summary": summary,
            "turn_count": len(turns),
            "turns": [t.model_dump(mode="json") for t in turns],
        }

    async def clear_session(self, session_id: str) -> None:
        """Delete conversational history and summary for a session."""
        client = self._ensure_client()
        await client.delete(self._turns_key(session_id), self._summary_key(session_id))
        await client.srem(f"{KEY_PREFIX}:sessions", session_id)

    async def list_sessions(self) -> list[str]:
        """List known active session IDs."""
        client = self._ensure_client()
        members = await client.smembers(f"{KEY_PREFIX}:sessions")
        return sorted(members)

    # ------------------------------------------------------------------
    # Run State & Shared Blackboard
    # ------------------------------------------------------------------
    def _run_key(self, run_id: str) -> str:
        return f"{KEY_PREFIX}:run:{run_id}:state"

    def _blackboard_key(self, run_id: str) -> str:
        return f"{KEY_PREFIX}:run:{run_id}:blackboard"

    async def save_run(self, run: RunState) -> None:
        """Persist a RunState checkpoint to Redis and index it."""
        client = self._ensure_client()
        await client.set(
            self._run_key(run.run_id),
            run.model_dump_json(),
            ex=self.settings.session_ttl_seconds,
        )
        await client.zadd(
            f"{KEY_PREFIX}:runs:index",
            {run.run_id: run.created_at.timestamp()},
        )

    async def get_run(self, run_id: str) -> RunState | None:
        """Retrieve a persisted RunState by ID."""
        client = self._ensure_client()
        raw = await client.get(self._run_key(run_id))
        if not raw:
            return None
        return RunState.model_validate_json(raw)

    async def list_runs(self, limit: int = 20) -> list[RunState]:
        """Return most recent runs in reverse chronological order."""
        client = self._ensure_client()
        run_ids = await client.zrevrange(f"{KEY_PREFIX}:runs:index", 0, limit - 1)
        results: list[RunState] = []
        for rid in run_ids:
            run = await self.get_run(rid)
            if run is not None:
                results.append(run)
        return results

    async def write_blackboard(
        self, run_id: str, node_id: str, artifact: ExecutionArtifact
    ) -> None:
        """Store a task's output artifact on the run's shared Redis Hash blackboard."""
        client = self._ensure_client()
        key = self._blackboard_key(run_id)
        await client.hset(key, node_id, artifact.model_dump_json())
        await client.expire(key, self.settings.session_ttl_seconds)

    async def read_blackboard(
        self, run_id: str, node_ids: list[str] | None = None
    ) -> dict[str, ExecutionArtifact]:
        """Read selected or all task artifacts from the run blackboard."""
        client = self._ensure_client()
        key = self._blackboard_key(run_id)
        if node_ids is None:
            raw_map = await client.hgetall(key)
            return {
                nid: ExecutionArtifact.model_validate_json(val)
                for nid, val in raw_map.items()
            }
        result: dict[str, ExecutionArtifact] = {}
        for nid in node_ids:
            raw = await client.hget(key, nid)
            if raw:
                result[nid] = ExecutionArtifact.model_validate_json(raw)
        return result

    # ------------------------------------------------------------------
    # Episodic Memory (Self-Debugging Lessons Learned)
    # ------------------------------------------------------------------
    def _lessons_key(self) -> str:
        return f"{KEY_PREFIX}:lessons"

    async def save_lesson(self, lesson: EpisodicLesson) -> None:
        """Persist a self-debugging or evaluation lesson in Redis."""
        client = self._ensure_client()
        await client.hset(self._lessons_key(), lesson.id, lesson.model_dump_json())

    async def retrieve_relevant_lessons(
        self, query: str, limit: int = 3
    ) -> list[EpisodicLesson]:
        """Retrieve top matching episodic lessons by token overlap with the prompt."""
        client = self._ensure_client()
        raw_map = await client.hgetall(self._lessons_key())
        if not raw_map:
            return []

        query_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
        scored: list[tuple[int, EpisodicLesson]] = []
        for raw in raw_map.values():
            lesson = EpisodicLesson.model_validate_json(raw)
            lesson_tokens = set(
                re.findall(
                    r"[a-z0-9_]+",
                    f"{lesson.domain} {lesson.symptom} {lesson.root_cause} {lesson.resolution}".lower(),
                )
            )
            overlap = len(query_tokens & lesson_tokens)
            if overlap > 0:
                scored.append((overlap, lesson))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected = [lesson for _, lesson in scored[:limit]]
        for lesson in selected:
            lesson.hit_count += 1
            await client.hset(self._lessons_key(), lesson.id, lesson.model_dump_json())
        return selected

    async def list_lessons(self) -> list[EpisodicLesson]:
        """List all stored episodic lessons."""
        client = self._ensure_client()
        raw_map = await client.hgetall(self._lessons_key())
        return [EpisodicLesson.model_validate_json(v) for v in raw_map.values()]

    # ------------------------------------------------------------------
    # Agent Performance Telemetry
    # ------------------------------------------------------------------
    def _telemetry_key(self) -> str:
        return f"{KEY_PREFIX}:telemetry:agents"

    async def record_agent_outcome(
        self,
        role: str,
        *,
        succeeded: bool,
        first_pass: bool,
        recovered_via_debug: bool,
        score: float,
        latency_ms: float,
        circuit_state: str = "closed",
    ) -> AgentTelemetry:
        """Update running averages and counters for an agent role in Redis."""
        client = self._ensure_client()
        raw = await client.hget(self._telemetry_key(), role)
        telemetry = (
            AgentTelemetry.model_validate_json(raw)
            if raw
            else AgentTelemetry(role=role)
        )

        prev_n = telemetry.total_tasks
        new_n = prev_n + 1
        telemetry.total_tasks = new_n
        if succeeded:
            telemetry.succeeded += 1
        else:
            telemetry.failed += 1
        if first_pass and succeeded:
            telemetry.first_pass_successes += 1
        if recovered_via_debug and succeeded:
            telemetry.self_debug_recoveries += 1

        telemetry.avg_score = round(
            ((telemetry.avg_score * prev_n) + score) / new_n, 4
        )
        telemetry.avg_latency_ms = round(
            ((telemetry.avg_latency_ms * prev_n) + latency_ms) / new_n, 2
        )
        telemetry.circuit_state = circuit_state

        await client.hset(self._telemetry_key(), role, telemetry.model_dump_json())
        return telemetry

    async def get_all_telemetry(
        self, circuit_states: dict[str, str] | None = None
    ) -> list[AgentTelemetry]:
        """Return telemetry for all tracked agent roles."""
        client = self._ensure_client()
        raw_map = await client.hgetall(self._telemetry_key())
        items = [AgentTelemetry.model_validate_json(v) for v in raw_map.values()]
        if circuit_states:
            for item in items:
                if item.role in circuit_states:
                    item.circuit_state = circuit_states[item.role]
        return sorted(items, key=lambda x: x.role)

    async def inspect_keys(self, pattern: str = f"{KEY_PREFIX}:*") -> list[dict[str, Any]]:
        """Inspect Redis keys and TTLs for observability in the Mission Control UI."""
        client = self._ensure_client()
        keys = sorted(await client.keys(pattern))
        details: list[dict[str, Any]] = []
        for k in keys[:50]:
            ktype = await client.type(k)
            ttl = await client.ttl(k)
            size = 0
            if ktype == "list":
                size = await client.llen(k)
            elif ktype == "hash":
                size = await client.hlen(k)
            elif ktype == "set":
                size = await client.scard(k)
            elif ktype == "zset":
                size = await client.zcard(k)
            elif ktype == "string":
                val = await client.get(k) or ""
                size = len(val)
            details.append({"key": k, "type": ktype, "ttl": ttl, "size": size})
        return details
