"""CLI runner and benchmark utility for Stratagem Hierarchical Multi-Agent Platform."""

from __future__ import annotations

import argparse
import asyncio
import json

from app.bus.message_bus import MessageBus
from app.config import get_settings
from app.llm.providers import LLMRouter
from app.memory.redis_store import RedisMemoryStore
from app.orchestrator.engine import HierarchicalOrchestrator
from app.schemas.models import RunRequest


async def _run_prompt(prompt: str, session_id: str, provider: str, simulate_bug: bool) -> None:
    settings = get_settings()
    memory = RedisMemoryStore(settings=settings)
    await memory.connect()
    bus = MessageBus(redis_client=memory.client)
    orch = HierarchicalOrchestrator(memory=memory, bus=bus, llm=LLMRouter(settings), settings=settings)

    try:
        run = await orch.execute_run(
            RunRequest(
                prompt=prompt,
                session_id=session_id,
                provider=provider,
                simulate_initial_bug=simulate_bug,
            )
        )
        print(f"Run ID       : {run.run_id}")
        print(f"Memory       : {memory.backend_name}")
        print(f"Status       : {run.status.value}")
        print(f"Eval Score   : {run.overall_score}")
        print(f"Self-Debugs  : {run.self_debug_count}")
        print(f"Latency (ms) : {run.total_latency_ms}")
        print("\n--- Final Answer ---\n")
        print(run.final_answer)
    finally:
        await memory.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stratagem Hierarchical Multi-Agent Platform via CLI.")
    parser.add_argument("prompt", help="User task prompt to decompose and execute.")
    parser.add_argument("--session", default="cli-session", help="Redis conversational session ID.")
    parser.add_argument("--provider", default="auto", help="LLM provider: auto|local|openai|anthropic|gemini")
    parser.add_argument("--no-bug-demo", action="store_true", help="Disable initial bug self-debug demo in local mode.")
    args = parser.parse_args()

    asyncio.run(
        _run_prompt(
            prompt=args.prompt,
            session_id=args.session,
            provider=args.provider,
            simulate_bug=not args.no_bug_demo,
        )
    )


if __name__ == "__main__":
    main()
