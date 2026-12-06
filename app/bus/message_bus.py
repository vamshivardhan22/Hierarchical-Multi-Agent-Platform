"""Modular agent-to-agent (A2A) communication bus with Redis Pub/Sub & SSE fan-out."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from typing import Any

from app.schemas.models import AgentEnvelope

logger = logging.getLogger(__name__)


class MessageBus:
    """Routes typed AgentEnvelope messages and run lifecycle events to subscribers."""

    def __init__(self, redis_client: Any | None = None) -> None:
        self._redis = redis_client
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = defaultdict(set)
        self._history: dict[str, list[AgentEnvelope]] = defaultdict(list)

    def attach_redis(self, redis_client: Any | None) -> None:
        """Attach an active async Redis client for Pub/Sub mirroring."""
        self._redis = redis_client

    def subscribe(self, run_id: str) -> asyncio.Queue[dict[str, Any]]:
        """Create and register an async queue for live SSE streaming of a run."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers[run_id].add(queue)
        return queue

    def unsubscribe(self, run_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Remove a closed subscriber queue."""
        if run_id in self._subscribers:
            self._subscribers[run_id].discard(queue)
            if not self._subscribers[run_id]:
                del self._subscribers[run_id]

    async def publish_envelope(self, envelope: AgentEnvelope) -> None:
        """Publish a typed A2A message onto the bus and mirror to Redis Pub/Sub."""
        self._history[envelope.run_id].append(envelope)
        event = {
            "event": "agent_message",
            "data": envelope.model_dump(mode="json"),
        }
        await self._broadcast(envelope.run_id, event)

    async def publish_event(
        self, run_id: str, event_type: str, data: dict[str, Any]
    ) -> None:
        """Publish a run/task lifecycle event (plan_ready, task_updated, run_completed)."""
        event = {"event": event_type, "data": data}
        await self._broadcast(run_id, event)

    async def _broadcast(self, run_id: str, event: dict[str, Any]) -> None:
        for queue in list(self._subscribers.get(run_id, set())):
            await queue.put(event)

        if self._redis is not None:
            try:
                await self._redis.publish(
                    f"hmap:run:{run_id}:events",
                    json.dumps(event, default=str),
                )
            except Exception as exc:
                logger.debug("Redis Pub/Sub publish skipped: %s", exc)

    def get_history(self, run_id: str) -> list[AgentEnvelope]:
        """Return ordered A2A message envelopes recorded for a run."""
        return list(self._history.get(run_id, []))
