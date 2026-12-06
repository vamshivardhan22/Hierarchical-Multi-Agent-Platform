"""Hierarchical Multi-Agent Orchestrator: DAG execution, self-debugging, eval gating & Redis memory."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from app.agents.base import AgentContext, AgentRegistry
from app.agents.planner import PlannerAgent
from app.agents.specialized import (
    ArchitectAgent,
    CoderAgent,
    DebuggerAgent,
    EvaluatorAgent,
    ResearcherAgent,
    SynthesizerAgent,
)
from app.bus.message_bus import MessageBus
from app.config import Settings, get_settings
from app.llm.providers import LLMRouter
from app.memory.redis_store import RedisMemoryStore
from app.resilience.recovery import (
    CircuitBreakerRegistry,
    CircuitOpenError,
    PythonSandbox,
    retry_with_backoff,
)
from app.schemas.models import (
    AgentEnvelope,
    AgentRole,
    DebugAttempt,
    EpisodicLesson,
    ExecutionArtifact,
    Performative,
    RunRequest,
    RunState,
    RunStatus,
    SessionTurn,
    TaskExecutionRecord,
    TaskNode,
    TaskStatus,
    utc_now,
)

logger = logging.getLogger(__name__)


class HierarchicalOrchestrator:
    """Coordinates planning, parallel DAG waves, self-debugging, evaluation, and Redis memory."""

    def __init__(
        self,
        *,
        memory: RedisMemoryStore,
        bus: MessageBus,
        llm: LLMRouter | None = None,
        settings: Settings | None = None,
        sandbox: PythonSandbox | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.memory = memory
        self.bus = bus
        self.llm = llm or LLMRouter(self.settings)
        self.sandbox = sandbox or PythonSandbox(self.settings.sandbox_timeout_seconds)
        self.breakers = CircuitBreakerRegistry(
            failure_threshold=self.settings.circuit_breaker_threshold,
            reset_seconds=self.settings.circuit_breaker_reset_seconds,
        )

        self.planner = PlannerAgent(self.llm)
        self.debugger = DebuggerAgent(self.llm)
        self.evaluator = EvaluatorAgent(self.llm)
        self.registry = AgentRegistry()
        self.registry.register(ResearcherAgent(self.llm))
        self.registry.register(ArchitectAgent(self.llm))
        self.registry.register(CoderAgent(self.llm))
        self.registry.register(self.debugger)
        self.registry.register(self.evaluator)
        self.registry.register(SynthesizerAgent(self.llm))

    async def execute_run(self, request: RunRequest, run_id: str | None = None) -> RunState:
        """Run the full hierarchical multi-agent workflow synchronously (await completion)."""
        run = RunState(
            session_id=request.session_id,
            prompt=request.prompt,
            provider_mode=request.provider or self.settings.default_provider,
            status=RunStatus.PLANNING,
        )
        if run_id:
            run.run_id = run_id

        started = time.perf_counter()
        await self.memory.save_run(run)
        await self._emit_lifecycle(run.run_id, "run_started", {"run_id": run.run_id, "status": run.status.value})

        try:
            # 1. Load Redis conversational memory & episodic lessons
            recent_turns = await self.memory.get_session_turns(request.session_id)
            memory_summary = await self.memory.get_session_summary(request.session_id)
            lessons = await self.memory.retrieve_relevant_lessons(request.prompt, limit=3)
            run.lessons_applied = [f"{l.symptom} -> {l.resolution}" for l in lessons]

            # 2. Hierarchical Tier-0 DAG Planning
            await self._send_bus(
                run,
                sender="orchestrator",
                receiver="planner",
                performative=Performative.REQUEST,
                summary=f"Decompose request into task DAG (session={request.session_id}).",
            )
            graph, plan_prov, plan_model, plan_tokens = await self.planner.plan(
                prompt=request.prompt,
                memory_summary=memory_summary,
                recent_turns=recent_turns,
                lessons=lessons,
                provider=request.provider,
            )
            run.task_graph = graph
            run.total_tokens += plan_tokens
            waves = graph.topological_waves()

            for wave_idx, wave in enumerate(waves):
                for node in wave:
                    if request.max_retries is not None:
                        node.max_retries = request.max_retries
                    run.tasks[node.id] = TaskExecutionRecord(node=node, wave_index=wave_idx)

            await self._send_bus(
                run,
                sender="planner",
                receiver="orchestrator",
                performative=Performative.INFORM,
                summary=f"Planned {len(graph.nodes)} tasks across {len(waves)} parallel wave(s) via {plan_prov}.",
                payload={"goal": graph.goal, "waves": [[n.id for n in w] for w in waves]},
            )
            run.status = RunStatus.EXECUTING
            await self.memory.save_run(run)
            await self._emit_lifecycle(
                run.run_id,
                "plan_ready",
                {"task_graph": graph.model_dump(mode="json"), "waves": [[n.id for n in w] for w in waves]},
            )

            # 3. Execute DAG wave by wave
            for wave_idx, wave in enumerate(waves):
                await asyncio.gather(
                    *(
                        self._execute_node(
                            run=run,
                            node=node,
                            request=request,
                            memory_summary=memory_summary,
                            recent_turns=recent_turns,
                            lessons=lessons,
                        )
                        for node in wave
                    )
                )
                await self.memory.save_run(run)

            # 4. Aggregate final answer & scores
            synth_records = [
                rec for rec in run.tasks.values() if rec.node.agent_role == AgentRole.SYNTHESIZER
            ]
            if synth_records and synth_records[-1].artifact:
                run.final_answer = synth_records[-1].artifact.content
            else:
                completed_parts = [
                    f"### {r.node.title}\n{r.artifact.content}"
                    for r in run.tasks.values()
                    if r.artifact is not None
                ]
                run.final_answer = "\n\n".join(completed_parts) or "Run finished without output."

            scored = [r.evaluation.overall_score for r in run.tasks.values() if r.evaluation]
            run.overall_score = round(sum(scored) / len(scored), 3) if scored else 0.0

            failed_nodes = [r for r in run.tasks.values() if r.status == TaskStatus.FAILED]
            if not failed_nodes:
                run.status = RunStatus.COMPLETED
            elif len(failed_nodes) < len(run.tasks):
                run.status = RunStatus.PARTIAL
            else:
                run.status = RunStatus.FAILED

            run.total_latency_ms = round((time.perf_counter() - started) * 1000, 2)
            run.completed_at = utc_now()
            await self.memory.save_run(run)

            # 5. Persist conversational memory turns to Redis
            await self.memory.append_turn(
                request.session_id,
                SessionTurn(role="user", content=request.prompt, run_id=run.run_id),
            )
            await self.memory.append_turn(
                request.session_id,
                SessionTurn(
                    role="assistant",
                    content=run.final_answer[:2000],
                    run_id=run.run_id,
                    summary=f"Score={run.overall_score} | Tasks={len(run.tasks)} | Debugs={run.self_debug_count}",
                ),
            )

            await self._emit_lifecycle(
                run.run_id,
                "run_completed",
                {
                    "run_id": run.run_id,
                    "status": run.status.value,
                    "overall_score": run.overall_score,
                    "self_debug_count": run.self_debug_count,
                    "total_latency_ms": run.total_latency_ms,
                },
            )
            return run

        except Exception as exc:
            logger.exception("Orchestrator run %s crashed: %s", run.run_id, exc)
            run.status = RunStatus.FAILED
            run.error = str(exc)
            run.total_latency_ms = round((time.perf_counter() - started) * 1000, 2)
            run.completed_at = utc_now()
            await self.memory.save_run(run)
            await self._emit_lifecycle(
                run.run_id,
                "run_failed",
                {"run_id": run.run_id, "error": str(exc)},
            )
            return run

    async def _execute_node(
        self,
        *,
        run: RunState,
        node: TaskNode,
        request: RunRequest,
        memory_summary: str,
        recent_turns: list[SessionTurn],
        lessons: list[EpisodicLesson],
    ) -> None:
        record = run.tasks[node.id]
        record.started_at = utc_now()
        record.status = TaskStatus.RUNNING
        node_started = time.perf_counter()

        await self._send_bus(
            run,
            sender="orchestrator",
            receiver=node.agent_role.value,
            task_id=node.id,
            performative=Performative.REQUEST,
            summary=f"Execute '{node.title}' (deps={node.dependencies})",
        )
        await self._emit_lifecycle(
            run.run_id,
            "task_updated",
            {"task_id": node.id, "status": record.status.value, "role": node.agent_role.value},
        )

        # Gather upstream dependency artifacts from Redis Blackboard
        upstream_ids = list(node.dependencies)
        if node.agent_role == AgentRole.SYNTHESIZER:
            # Synthesizer receives all completed non-synthesizer artifacts on the blackboard
            all_bb = await self.memory.read_blackboard(run.run_id)
            upstream_artifacts = {k: v for k, v in all_bb.items() if k != node.id}
        else:
            upstream_artifacts = await self.memory.read_blackboard(run.run_id, upstream_ids)

        agent = self.registry.get(node.agent_role)
        breaker = self.breakers.get(node.agent_role.value)

        critique_feedback = ""
        recovered_via_debug = False
        latest_artifact: ExecutionArtifact | None = None

        for attempt in range(1, node.max_retries + 1):
            record.attempts = attempt
            if not breaker.allow_request():
                record.error = f"Circuit breaker open for agent '{node.agent_role.value}'."
                break

            ctx = AgentContext(
                run_id=run.run_id,
                session_id=run.session_id,
                user_prompt=run.prompt,
                memory_summary=memory_summary,
                recent_turns=recent_turns,
                upstream_artifacts=upstream_artifacts,
                lessons=lessons,
                provider=request.provider,
                attempt=attempt,
                debug_feedback=critique_feedback,
                simulate_initial_bug=request.simulate_initial_bug,
            )

            try:
                output = await retry_with_backoff(
                    lambda: agent.execute(node, ctx),
                    max_attempts=2,
                    base_delay=0.1,
                )
                breaker.record_success()
            except Exception as exc:
                breaker.record_failure()
                record.error = str(exc)
                record.debug_history.append(
                    DebugAttempt(
                        attempt=attempt,
                        stage="runtime_error",
                        error_summary=str(exc),
                        passed=False,
                    )
                )
                await self._send_bus(
                    run,
                    sender=node.agent_role.value,
                    receiver="orchestrator",
                    task_id=node.id,
                    performative=Performative.ESCALATE,
                    summary=f"Runtime error on attempt {attempt}: {exc}",
                )
                critique_feedback = f"Previous attempt raised error: {exc}"
                continue

            record.provider_used = output.provider_used
            record.model_used = output.model_used
            record.tokens_estimated += output.tokens_estimated
            run.total_tokens += output.tokens_estimated
            latest_artifact = output.artifact

            # --- Self-Debugging Sandbox Execution Loop ---
            if node.requires_execution and latest_artifact.code.strip():
                sandbox_res = await self.sandbox.execute(
                    latest_artifact.code, latest_artifact.tests
                )
                latest_artifact.stdout = sandbox_res.stdout
                latest_artifact.stderr = sandbox_res.stderr
                latest_artifact.exit_code = sandbox_res.exit_code

                if not sandbox_res.passed:
                    record.status = TaskStatus.DEBUGGING
                    run.self_debug_count += 1
                    err_tail = (
                        sandbox_res.stderr.strip().splitlines()[-1]
                        if sandbox_res.stderr.strip()
                        else f"Exit code {sandbox_res.exit_code}"
                    )
                    await self._send_bus(
                        run,
                        sender=node.agent_role.value,
                        receiver="debugger",
                        task_id=node.id,
                        performative=Performative.ESCALATE,
                        summary=f"Sandbox failed (exit={sandbox_res.exit_code}): {err_tail}",
                        payload={"stderr": sandbox_res.stderr[:800]},
                    )
                    await self._emit_lifecycle(
                        run.run_id,
                        "task_updated",
                        {
                            "task_id": node.id,
                            "status": TaskStatus.DEBUGGING.value,
                            "attempt": attempt,
                            "error": err_tail,
                        },
                    )

                    patch, dbg_prov, _dbg_model, dbg_tokens = await self.debugger.diagnose_and_patch(
                        prompt=run.prompt,
                        failing_code=latest_artifact.code,
                        tests=latest_artifact.tests,
                        traceback_text=sandbox_res.stderr or sandbox_res.stdout,
                        provider=request.provider,
                    )
                    run.total_tokens += dbg_tokens
                    record.tokens_estimated += dbg_tokens

                    patched_code = patch.get("patched_code", latest_artifact.code)
                    patched_tests = patch.get("tests", latest_artifact.tests)
                    diagnosis = patch.get("diagnosis", "Applied automated patch.")

                    recheck = await self.sandbox.execute(patched_code, patched_tests)
                    record.debug_history.append(
                        DebugAttempt(
                            attempt=attempt,
                            stage="execution",
                            error_summary=err_tail,
                            traceback=sandbox_res.stderr[:1500],
                            diagnosis=diagnosis,
                            patched_code=patched_code,
                            passed=recheck.passed,
                            duration_ms=recheck.duration_ms,
                        )
                    )

                    await self._send_bus(
                        run,
                        sender="debugger",
                        receiver=node.agent_role.value,
                        task_id=node.id,
                        performative=Performative.DEBUG_PATCH,
                        summary=f"Patch applied ({'PASS' if recheck.passed else 'RETRY'}): {diagnosis[:140]}",
                        payload={"diagnosis": diagnosis, "passed": recheck.passed},
                    )

                    latest_artifact.code = patched_code
                    latest_artifact.tests = patched_tests
                    latest_artifact.stdout = recheck.stdout
                    latest_artifact.stderr = recheck.stderr
                    latest_artifact.exit_code = recheck.exit_code

                    if recheck.passed:
                        recovered_via_debug = True
                        latest_artifact.metadata["self_debug_repairs"] = len(record.debug_history)
                        latest_artifact.content += (
                            f"\n\n**Self-Debug Diagnosis:** {diagnosis}\n"
                            f"**Sandbox Verification:** `{recheck.stdout.strip()}`"
                        )
                        # Persist reusable episodic lesson into Redis
                        await self.memory.save_lesson(
                            EpisodicLesson(
                                domain=run.task_graph.domain if run.task_graph else "general",
                                symptom=patch.get("lesson_symptom", err_tail)[:200],
                                root_cause=patch.get("lesson_root_cause", diagnosis)[:250],
                                resolution=patch.get("lesson_resolution", "Applied boundary validation")[:250],
                            )
                        )
                    else:
                        critique_feedback = (
                            f"Patch failed sandbox verification:\n{recheck.stderr}"
                        )
                        continue

            # --- Tier-2 Evaluation Gate ---
            record.status = TaskStatus.EVALUATING
            await self._emit_lifecycle(
                run.run_id,
                "task_updated",
                {"task_id": node.id, "status": TaskStatus.EVALUATING.value},
            )
            eval_report, eval_tokens = await self.evaluator.evaluate(
                node=node,
                artifact=latest_artifact,
                provider=request.provider,
                pass_threshold=self.settings.eval_pass_threshold,
            )
            record.evaluation = eval_report
            record.tokens_estimated += eval_tokens
            run.total_tokens += eval_tokens

            if eval_report.passed:
                record.artifact = latest_artifact
                record.status = TaskStatus.COMPLETED
                record.latency_ms = round((time.perf_counter() - node_started) * 1000, 2)
                record.completed_at = utc_now()
                await self.memory.write_blackboard(run.run_id, node.id, latest_artifact)
                await self._send_bus(
                    run,
                    sender="evaluator",
                    receiver="orchestrator",
                    task_id=node.id,
                    performative=Performative.INFORM,
                    summary=f"PASSED ({eval_report.overall_score:.2f}): {node.title}",
                    payload={"score": eval_report.overall_score, "recovered": recovered_via_debug},
                )
                await self._emit_lifecycle(
                    run.run_id,
                    "task_updated",
                    {
                        "task_id": node.id,
                        "status": TaskStatus.COMPLETED.value,
                        "score": eval_report.overall_score,
                        "recovered_via_debug": recovered_via_debug,
                    },
                )
                await self.memory.record_agent_outcome(
                    node.agent_role.value,
                    succeeded=True,
                    first_pass=(attempt == 1 and not recovered_via_debug),
                    recovered_via_debug=recovered_via_debug,
                    score=eval_report.overall_score,
                    latency_ms=record.latency_ms,
                    circuit_state=breaker.current_state(),
                )
                return

            # Evaluation failed -> critique-guided retry
            critique_feedback = (
                f"Evaluation score {eval_report.overall_score:.2f} below {self.settings.eval_pass_threshold}. "
                f"Critique: {eval_report.critique}. Suggestions: {eval_report.suggestions}"
            )
            await self._send_bus(
                run,
                sender="evaluator",
                receiver=node.agent_role.value,
                task_id=node.id,
                performative=Performative.CRITIQUE,
                summary=f"Score {eval_report.overall_score:.2f} < threshold; requesting retry.",
                payload={"critique": eval_report.critique},
            )

        # Exhausted retries -> mark failed and trigger dynamic recovery replanning if non-synthesizer
        record.status = TaskStatus.FAILED
        record.artifact = latest_artifact
        record.latency_ms = round((time.perf_counter() - node_started) * 1000, 2)
        record.completed_at = utc_now()
        if not record.error:
            record.error = critique_feedback or "Task failed acceptance criteria after max retries."

        await self.memory.record_agent_outcome(
            node.agent_role.value,
            succeeded=False,
            first_pass=False,
            recovered_via_debug=False,
            score=record.evaluation.overall_score if record.evaluation else 0.0,
            latency_ms=record.latency_ms,
            circuit_state=breaker.current_state(),
        )
        await self._emit_lifecycle(
            run.run_id,
            "task_updated",
            {"task_id": node.id, "status": TaskStatus.FAILED.value, "error": record.error},
        )

        if node.agent_role != AgentRole.SYNTHESIZER:
            await self._attempt_recovery_replan(run, node, record.error)

    async def _attempt_recovery_replan(
        self, run: RunState, failed_node: TaskNode, error_reason: str
    ) -> None:
        """Ask PlannerAgent for a fallback recovery node and execute it immediately."""
        run.replan_count += 1
        recovery_node = await self.planner.replan_failed_node(failed_node, error_reason)
        await self._send_bus(
            run,
            sender="planner",
            receiver=recovery_node.agent_role.value,
            task_id=recovery_node.id,
            performative=Performative.REPLAN,
            summary=f"Dynamic replan triggered for '{failed_node.id}' -> '{recovery_node.id}'.",
        )
        rec_record = TaskExecutionRecord(
            node=recovery_node,
            wave_index=run.tasks[failed_node.id].wave_index,
            started_at=utc_now(),
            status=TaskStatus.RUNNING,
        )
        run.tasks[recovery_node.id] = rec_record
        agent = self.registry.get(recovery_node.agent_role)
        ctx = AgentContext(
            run_id=run.run_id,
            session_id=run.session_id,
            user_prompt=run.prompt,
            upstream_artifacts=await self.memory.read_blackboard(run.run_id, recovery_node.dependencies),
            provider=run.provider_mode if run.provider_mode != "auto" else None,
            simulate_initial_bug=False,
        )
        try:
            output = await agent.execute(recovery_node, ctx)
            rec_record.artifact = output.artifact
            rec_record.status = TaskStatus.COMPLETED
            rec_record.completed_at = utc_now()
            await self.memory.write_blackboard(run.run_id, recovery_node.id, output.artifact)
        except Exception as exc:
            rec_record.status = TaskStatus.FAILED
            rec_record.error = str(exc)
            rec_record.completed_at = utc_now()

    async def _send_bus(
        self,
        run: RunState,
        *,
        sender: str,
        receiver: str,
        performative: Performative,
        summary: str,
        task_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        envelope = AgentEnvelope(
            run_id=run.run_id,
            task_id=task_id,
            sender=sender,
            receiver=receiver,
            performative=performative,
            summary=summary,
            payload=payload or {},
        )
        run.messages.append(envelope)
        await self.bus.publish_envelope(envelope)

    async def _emit_lifecycle(
        self, run_id: str, event_type: str, data: dict[str, Any]
    ) -> None:
        await self.bus.publish_event(run_id, event_type, data)
