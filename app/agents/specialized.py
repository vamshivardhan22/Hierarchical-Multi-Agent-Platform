"""Specialized worker, debugger, evaluator, and synthesizer agents."""

from __future__ import annotations

import logging
from typing import Any

from app.agents.base import AgentContext, AgentOutput, BaseAgent
from app.llm.local_engine import (
    local_architect,
    local_code_generation,
    local_debug_patch,
    local_evaluate,
    local_research,
    local_synthesize,
)
from app.llm.providers import extract_json_object
from app.schemas.models import AgentRole, EvaluationReport, ExecutionArtifact, TaskNode

logger = logging.getLogger(__name__)


class ResearcherAgent(BaseAgent):
    """Extracts requirements, constraints, edge cases, and session context."""

    role = AgentRole.RESEARCHER
    name = "Domain Researcher"
    description = "Gathers constraints, edge cases, and contextual requirements."
    capabilities = ["requirements_analysis", "edge_case_discovery", "context_grounding"]

    async def execute(self, node: TaskNode, ctx: AgentContext) -> AgentOutput:
        memory_block = ctx.format_memory()
        lessons_block = "\n".join(
            f"- {l.symptom} -> {l.resolution}" for l in ctx.lessons
        )
        llm_resp = await self.llm.complete(
            system_prompt=(
                "You are a Principal Research Agent. Produce concise, structured markdown "
                "covering requirements, boundary edge cases, and risks. Include a short first-line summary."
            ),
            user_prompt=(
                f"Task: {node.title}\nDescription: {node.description}\n"
                f"Acceptance Criteria: {node.acceptance_criteria}\n"
                f"User Request: {ctx.user_prompt}\n"
                f"Session Memory:\n{memory_block or 'None'}\n"
                f"Past Lessons:\n{lessons_block or 'None'}"
            ),
            provider=ctx.provider,
        )
        if llm_resp is not None:
            lines = [ln.strip() for ln in llm_resp.content.splitlines() if ln.strip()]
            summary = lines[0][:180] if lines else node.title
            return AgentOutput(
                artifact=ExecutionArtifact(summary=summary, content=llm_resp.content),
                provider_used=llm_resp.provider,
                model_used=llm_resp.model,
                tokens_estimated=llm_resp.tokens_estimated,
            )

        res = local_research(ctx.user_prompt, context=memory_block)
        return AgentOutput(
            artifact=ExecutionArtifact(summary=res["summary"], content=res["content"]),
            provider_used="local",
            model_used="deterministic-researcher",
            tokens_estimated=max(50, len(res["content"]) // 4),
        )


class ArchitectAgent(BaseAgent):
    """Designs modular software architectures, contracts, and complexity budgets."""

    role = AgentRole.ARCHITECT
    name = "Systems Architect"
    description = "Designs interfaces, data structures, invariants, and trade-offs."
    capabilities = ["system_design", "api_contracts", "complexity_analysis"]

    async def execute(self, node: TaskNode, ctx: AgentContext) -> AgentOutput:
        upstream = ctx.format_upstream()
        llm_resp = await self.llm.complete(
            system_prompt=(
                "You are a Staff Systems Architect Agent. Design clean, modular interfaces, "
                "data structures, invariants, and failure-handling contracts in concise markdown."
            ),
            user_prompt=(
                f"Task: {node.title}\nDescription: {node.description}\n"
                f"User Request: {ctx.user_prompt}\n"
                f"Upstream Context:\n{upstream or 'None'}\n"
                f"Debug/Critique Feedback:\n{ctx.debug_feedback or 'None'}"
            ),
            provider=ctx.provider,
        )
        if llm_resp is not None:
            lines = [ln.strip() for ln in llm_resp.content.splitlines() if ln.strip()]
            summary = lines[0][:180] if lines else node.title
            return AgentOutput(
                artifact=ExecutionArtifact(summary=summary, content=llm_resp.content),
                provider_used=llm_resp.provider,
                model_used=llm_resp.model,
                tokens_estimated=llm_resp.tokens_estimated,
            )

        res = local_architect(ctx.user_prompt, upstream=upstream)
        return AgentOutput(
            artifact=ExecutionArtifact(summary=res["summary"], content=res["content"]),
            provider_used="local",
            model_used="deterministic-architect",
            tokens_estimated=max(55, len(res["content"]) // 4),
        )


class CoderAgent(BaseAgent):
    """Synthesizes runnable Python implementations and automated verification suites."""

    role = AgentRole.CODER
    name = "Software Engineer"
    description = "Generates typed Python implementations and self-contained assertion test suites."
    capabilities = ["code_synthesis", "unit_test_generation", "sandbox_execution"]

    async def execute(self, node: TaskNode, ctx: AgentContext) -> AgentOutput:
        upstream = ctx.format_upstream()
        llm_resp = await self.llm.complete(
            system_prompt=(
                "You are a Senior Python Engineer Agent. Return STRICT JSON with keys: "
                '{"summary": "...", "content": "...", "code": "...", "tests": "..."}. '
                "Ensure `code` is valid Python 3.11+ using only the standard library, and `tests` "
                "contains `assert` statements plus `print('ALL_TESTS_PASSED')` at the end."
            ),
            user_prompt=(
                f"Task: {node.title}\nDescription: {node.description}\n"
                f"Acceptance Criteria: {node.acceptance_criteria}\n"
                f"User Request: {ctx.user_prompt}\n"
                f"Upstream Context:\n{upstream or 'None'}\n"
                f"Critique/Feedback:\n{ctx.debug_feedback or 'None'}"
            ),
            provider=ctx.provider,
            json_mode=True,
            temperature=0.15,
        )
        if llm_resp is not None:
            try:
                parsed = extract_json_object(llm_resp.content)
                return AgentOutput(
                    artifact=ExecutionArtifact(
                        summary=str(parsed.get("summary") or node.title),
                        content=str(parsed.get("content") or parsed.get("summary") or ""),
                        code=str(parsed.get("code") or ""),
                        tests=str(parsed.get("tests") or ""),
                    ),
                    provider_used=llm_resp.provider,
                    model_used=llm_resp.model,
                    tokens_estimated=llm_resp.tokens_estimated,
                )
            except Exception as exc:
                logger.warning("CoderAgent JSON parse failed (%s); falling back to local generator.", exc)

        res = local_code_generation(
            ctx.user_prompt,
            simulate_initial_bug=ctx.simulate_initial_bug,
            attempt=ctx.attempt,
            debug_feedback=ctx.debug_feedback,
        )
        return AgentOutput(
            artifact=ExecutionArtifact(
                summary=res["summary"],
                content=res["content"],
                code=res["code"],
                tests=res["tests"],
            ),
            provider_used="local",
            model_used="deterministic-coder",
            tokens_estimated=max(90, (len(res["code"]) + len(res["tests"])) // 4),
        )


class DebuggerAgent(BaseAgent):
    """Diagnoses failing tracebacks and produces targeted code patches & episodic lessons."""

    role = AgentRole.DEBUGGER
    name = "Self-Debugging Specialist"
    description = "Analyzes sandbox tracebacks, diagnoses root causes, and patches code."
    capabilities = ["traceback_diagnosis", "automated_patching", "lesson_extraction"]

    async def execute(self, node: TaskNode, ctx: AgentContext) -> AgentOutput:
        # Normally invoked via diagnose_and_patch; supports direct execution if planned.
        return AgentOutput(
            artifact=ExecutionArtifact(
                summary="Debugger ready for traceback analysis.",
                content=ctx.debug_feedback or "No active failure trace supplied.",
            )
        )

    async def diagnose_and_patch(
        self,
        *,
        prompt: str,
        failing_code: str,
        tests: str,
        traceback_text: str,
        provider: str | None = None,
    ) -> tuple[dict[str, Any], str, str, int]:
        """Inspect failing code + stderr traceback and generate a repaired patch."""
        llm_resp = await self.llm.complete(
            system_prompt=(
                "You are an Expert Self-Debugging Agent. Given failing Python code, tests, "
                "and stderr traceback, return STRICT JSON: "
                '{"diagnosis": "...", "patched_code": "...", "tests": "...", '
                '"lesson_symptom": "...", "lesson_root_cause": "...", "lesson_resolution": "..."}'
            ),
            user_prompt=(
                f"Original Goal:\n{prompt}\n\n"
                f"Failing Code:\n```python\n{failing_code}\n```\n\n"
                f"Tests:\n```python\n{tests}\n```\n\n"
                f"Traceback / Stderr:\n{traceback_text}"
            ),
            provider=provider,
            json_mode=True,
            temperature=0.1,
        )
        if llm_resp is not None:
            try:
                parsed = extract_json_object(llm_resp.content)
                if parsed.get("patched_code"):
                    return parsed, llm_resp.provider, llm_resp.model, llm_resp.tokens_estimated
            except Exception as exc:
                logger.warning("DebuggerAgent JSON parse failed (%s); using local diagnoser.", exc)

        patched = local_debug_patch(
            prompt=prompt,
            failing_code=failing_code,
            traceback_text=traceback_text,
            tests=tests,
        )
        tokens = max(70, len(patched["patched_code"]) // 4)
        return patched, "local", "deterministic-debugger", tokens


class EvaluatorAgent(BaseAgent):
    """Tier-2 Quality Judge scoring agent outputs against acceptance criteria and sandbox proofs."""

    role = AgentRole.EVALUATOR
    name = "Quality & Rubric Evaluator"
    description = "Scores agent outputs across correctness, completeness, clarity, and groundedness."
    capabilities = ["rubric_scoring", "deterministic_gating", "critique_generation"]

    async def execute(self, node: TaskNode, ctx: AgentContext) -> AgentOutput:
        return AgentOutput(
            artifact=ExecutionArtifact(
                summary="Evaluator scores task artifacts via evaluate().",
                content="Use evaluate() for rubric scoring.",
            )
        )

    async def evaluate(
        self,
        *,
        node: TaskNode,
        artifact: ExecutionArtifact,
        provider: str | None = None,
        pass_threshold: float = 0.75,
    ) -> tuple[EvaluationReport, int]:
        """Evaluate an ExecutionArtifact using deterministic gates + optional LLM judge."""
        det_checks: dict[str, bool] = {
            "non_empty_output": len(artifact.content.strip()) >= 20,
        }
        if node.requires_execution:
            det_checks["sandbox_exit_zero"] = artifact.exit_code == 0
            det_checks["has_tests"] = bool(artifact.tests.strip())

        llm_resp = await self.llm.complete(
            system_prompt=(
                "You are a strict Evaluation Judge Agent. Score the output from 0.0 to 1.0 on "
                "correctness, completeness, clarity, groundedness. Return STRICT JSON: "
                '{"correctness": 0.9, "completeness": 0.9, "clarity": 0.9, "groundedness": 0.9, '
                '"critique": "...", "suggestions": []}'
            ),
            user_prompt=(
                f"Task: {node.title}\nAcceptance Criteria: {node.acceptance_criteria}\n"
                f"Deterministic Checks: {det_checks}\n"
                f"Summary: {artifact.summary}\nContent:\n{artifact.content[:1800]}\n"
                f"Sandbox Stdout: {artifact.stdout[:400]}\nSandbox Stderr: {artifact.stderr[:400]}"
            ),
            provider=provider,
            json_mode=True,
            temperature=0.0,
        )

        tokens = 0
        if llm_resp is not None:
            try:
                raw = extract_json_object(llm_resp.content)
                tokens = llm_resp.tokens_estimated
                c = float(raw["correctness"])
                comp = float(raw["completeness"])
                clar = float(raw["clarity"])
                ground = float(raw["groundedness"])
                overall = round(0.35 * c + 0.25 * comp + 0.20 * clar + 0.20 * ground, 3)
                hard_ok = all(det_checks.values())
                passed = overall >= pass_threshold and hard_ok
                return (
                    EvaluationReport(
                        task_id=node.id,
                        correctness=min(1.0, max(0.0, c)),
                        completeness=min(1.0, max(0.0, comp)),
                        clarity=min(1.0, max(0.0, clar)),
                        groundedness=min(1.0, max(0.0, ground)),
                        overall_score=overall,
                        passed=passed,
                        critique=str(raw.get("critique") or "Evaluated by LLM judge."),
                        suggestions=[str(s) for s in raw.get("suggestions", [])],
                        deterministic_checks=det_checks,
                    ),
                    tokens,
                )
            except Exception as exc:
                logger.warning("EvaluatorAgent parse failed (%s); using deterministic scorer.", exc)

        scored = local_evaluate(
            task_title=node.title,
            acceptance_criteria=node.acceptance_criteria,
            content=artifact.content,
            requires_execution=node.requires_execution,
            exit_code=artifact.exit_code,
        )
        return (
            EvaluationReport(
                task_id=node.id,
                correctness=scored["correctness"],
                completeness=scored["completeness"],
                clarity=scored["clarity"],
                groundedness=scored["groundedness"],
                overall_score=scored["overall_score"],
                passed=scored["passed"] and all(det_checks.values()),
                critique=scored["critique"],
                suggestions=scored["suggestions"],
                deterministic_checks=det_checks,
            ),
            45,
        )


class SynthesizerAgent(BaseAgent):
    """Combines verified upstream DAG artifacts into a cohesive final deliverable."""

    role = AgentRole.SYNTHESIZER
    name = "Executive Synthesizer"
    description = "Merges verified DAG artifacts, code, and test results into a clear final deliverable."
    capabilities = ["multi_artifact_synthesis", "executive_reporting"]

    async def execute(self, node: TaskNode, ctx: AgentContext) -> AgentOutput:
        upstream = ctx.format_upstream()
        llm_resp = await self.llm.complete(
            system_prompt=(
                "You are the Final Synthesizer Agent. Merge all verified upstream task outputs "
                "into a concise, well-structured final response directly answering the user."
            ),
            user_prompt=(
                f"Original User Request:\n{ctx.user_prompt}\n\n"
                f"Verified Task Artifacts:\n{upstream}"
            ),
            provider=ctx.provider,
        )
        if llm_resp is not None:
            return AgentOutput(
                artifact=ExecutionArtifact(
                    summary="Synthesized verified final deliverable.",
                    content=llm_resp.content,
                ),
                provider_used=llm_resp.provider,
                model_used=llm_resp.model,
                tokens_estimated=llm_resp.tokens_estimated,
            )

        summaries = [
            f"**{nid}**: {art.summary}"
            for nid, art in ctx.upstream_artifacts.items()
        ]
        debug_repairs = sum(
            1
            for art in ctx.upstream_artifacts.values()
            if art.metadata.get("self_debug_repairs", 0) > 0
        )
        content = local_synthesize(ctx.user_prompt, summaries, debug_count=debug_repairs)

        # Append verified code block if an upstream coder produced passing code
        for art in ctx.upstream_artifacts.values():
            if art.code.strip():
                content += f"\n\n### Verified Implementation\n```python\n{art.code.strip()}\n```"
                if art.stdout.strip():
                    content += f"\n\n**Sandbox Output:** `{art.stdout.strip()}`"
                break

        return AgentOutput(
            artifact=ExecutionArtifact(
                summary="Synthesized verified final deliverable.",
                content=content,
            ),
            provider_used="local",
            model_used="deterministic-synthesizer",
            tokens_estimated=max(60, len(content) // 4),
        )
