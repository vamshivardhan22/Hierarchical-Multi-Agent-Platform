"""Hierarchical Tier-0 PlannerAgent: decomposes user requests into validated DAGs & replans failures."""

from __future__ import annotations

import json
import logging
from typing import Any

from app.llm.local_engine import local_plan
from app.llm.providers import LLMRouter, extract_json_object
from app.schemas.models import AgentRole, EpisodicLesson, SessionTurn, TaskGraph, TaskNode

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """You are the Tier-0 Hierarchical Planner in a Multi-Agent Platform.
Decompose the user's request into a Directed Acyclic Graph (DAG) of 3 to 5 specialized tasks.
Available agent_role values: "researcher", "architect", "coder", "synthesizer".
Rules:
1. Ensure the final node has agent_role "synthesizer" and depends on the leaf execution nodes.
2. Independent discovery/design tasks should have empty dependencies [] so they run in parallel.
3. Set requires_execution=true ONLY for "coder" tasks that produce runnable Python code + unit tests.
4. Return STRICT JSON matching:
{
  "goal": "...",
  "strategy": "...",
  "domain": "...",
  "nodes": [
    {
      "id": "t1_...",
      "title": "...",
      "description": "...",
      "agent_role": "researcher|architect|coder|synthesizer",
      "dependencies": [],
      "acceptance_criteria": ["..."],
      "requires_execution": false,
      "priority": 1,
      "max_retries": 3
    }
  ]
}"""


class PlannerAgent:
    """Decomposes user requests into executable DAGs and performs dynamic recovery replanning."""

    role = AgentRole.PLANNER
    name = "Hierarchical Meta-Planner"
    description = "Decomposes prompts into parallelizable task DAGs and dynamically replans failed nodes."
    capabilities = ["dag_decomposition", "dependency_validation", "dynamic_replanning"]

    def __init__(self, llm: LLMRouter) -> None:
        self.llm = llm

    async def plan(
        self,
        *,
        prompt: str,
        memory_summary: str = "",
        recent_turns: list[SessionTurn] | None = None,
        lessons: list[EpisodicLesson] | None = None,
        provider: str | None = None,
    ) -> tuple[TaskGraph, str, str, int]:
        """Create and topologically validate a TaskGraph for the prompt."""
        lesson_texts = [f"{l.symptom} -> {l.resolution}" for l in (lessons or [])]
        turns_text = "\n".join(
            f"- {t.role}: {t.content[:180]}" for t in (recent_turns or [])[-4:]
        )

        user_prompt = (
            f"User Request:\n{prompt}\n\n"
            f"Conversational Memory Summary:\n{memory_summary or 'None'}\n\n"
            f"Recent Turns:\n{turns_text or 'None'}\n\n"
            f"Episodic Lessons Learned:\n{chr(10).join(lesson_texts) or 'None'}"
        )

        llm_resp = await self.llm.complete(
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            provider=provider,
            json_mode=True,
            temperature=0.1,
        )

        if llm_resp is not None:
            try:
                raw_dict = extract_json_object(llm_resp.content)
                graph = self._validate_and_build(raw_dict)
                return graph, llm_resp.provider, llm_resp.model, llm_resp.tokens_estimated
            except Exception as exc:
                logger.warning("LLM planner returned invalid DAG (%s); falling back to local planner.", exc)

        local_dict = local_plan(prompt, memory_summary=memory_summary, lessons=lesson_texts)
        graph = self._validate_and_build(local_dict)
        return graph, "local", "deterministic-planner", max(60, len(json.dumps(local_dict)) // 4)

    def _validate_and_build(self, data: dict[str, Any]) -> TaskGraph:
        raw_nodes = data.get("nodes", [])
        if not raw_nodes:
            raise ValueError("Planner produced empty nodes list.")
        nodes: list[TaskNode] = []
        for idx, item in enumerate(raw_nodes):
            role_val = str(item.get("agent_role", "researcher")).lower()
            if role_val not in {"researcher", "architect", "coder", "synthesizer"}:
                role_val = "researcher"
            nodes.append(
                TaskNode(
                    id=str(item.get("id") or f"t{idx+1}"),
                    title=str(item.get("title") or f"Task {idx+1}"),
                    description=str(item.get("description") or ""),
                    agent_role=AgentRole(role_val),
                    dependencies=[str(d) for d in item.get("dependencies", [])],
                    acceptance_criteria=[str(c) for c in item.get("acceptance_criteria", [])],
                    requires_execution=bool(item.get("requires_execution", role_val == "coder")),
                    priority=int(item.get("priority", 1)),
                    max_retries=min(5, max(1, int(item.get("max_retries", 3)))),
                )
            )
        graph = TaskGraph(
            goal=str(data.get("goal") or "Execute user request"),
            strategy=str(data.get("strategy") or "Hierarchical wave execution"),
            domain=str(data.get("domain") or "general"),
            nodes=nodes,
        )
        graph.topological_waves()
        return graph

    async def replan_failed_node(
        self,
        failed_node: TaskNode,
        error_reason: str,
    ) -> TaskNode:
        """Create a fallback recovery TaskNode when a primary node exhausts its retries."""
        return TaskNode(
            id=f"{failed_node.id}_recovery",
            title=f"Fallback Recovery for {failed_node.title}",
            description=(
                f"Original task '{failed_node.title}' failed with: {error_reason}. "
                "Provide a safe architectural specification, diagnostic summary, and workaround."
            ),
            agent_role=AgentRole.ARCHITECT,
            dependencies=list(failed_node.dependencies),
            acceptance_criteria=[
                "Explain root cause of failure clearly",
                "Provide safe fallback implementation guidance",
            ],
            requires_execution=False,
            priority=failed_node.priority,
            max_retries=1,
        )
