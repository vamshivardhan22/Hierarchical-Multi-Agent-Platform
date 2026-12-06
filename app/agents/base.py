"""Base agent contract, execution context, and modular agent registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from app.llm.providers import LLMRouter
from app.schemas.models import (
    AgentRole,
    EpisodicLesson,
    ExecutionArtifact,
    SessionTurn,
    TaskNode,
)


@dataclass
class AgentContext:
    """Contextual payload passed to an agent during task execution."""

    run_id: str
    session_id: str
    user_prompt: str
    memory_summary: str = ""
    recent_turns: list[SessionTurn] = field(default_factory=list)
    upstream_artifacts: dict[str, ExecutionArtifact] = field(default_factory=dict)
    lessons: list[EpisodicLesson] = field(default_factory=list)
    provider: str | None = None
    attempt: int = 1
    debug_feedback: str = ""
    simulate_initial_bug: bool = True

    def format_upstream(self) -> str:
        """Render upstream dependency artifacts concisely for downstream agents."""
        if not self.upstream_artifacts:
            return ""
        parts = []
        for nid, art in self.upstream_artifacts.items():
            parts.append(f"[{nid}] {art.summary}\n{art.content[:1200]}")
        return "\n\n".join(parts)

    def format_memory(self) -> str:
        """Render conversational memory summary and recent turns."""
        chunks: list[str] = []
        if self.memory_summary:
            chunks.append(f"Earlier Summary: {self.memory_summary}")
        for turn in self.recent_turns[-4:]:
            chunks.append(f"{turn.role.upper()}: {turn.content[:240]}")
        return "\n".join(chunks)


@dataclass
class AgentOutput:
    """Output wrapper returned by BaseAgent.execute."""

    artifact: ExecutionArtifact
    provider_used: str = "local"
    model_used: str = "deterministic-local"
    tokens_estimated: int = 0


class BaseAgent(ABC):
    """Abstract base class implemented by all specialized worker agents."""

    role: AgentRole
    name: str
    description: str
    capabilities: list[str]

    def __init__(self, llm: LLMRouter) -> None:
        self.llm = llm

    @abstractmethod
    async def execute(self, node: TaskNode, ctx: AgentContext) -> AgentOutput:
        """Execute the assigned TaskNode using provided context."""


class AgentRegistry:
    """Dynamic registry mapping AgentRole -> BaseAgent instance."""

    def __init__(self) -> None:
        self._agents: dict[AgentRole, BaseAgent] = {}

    def register(self, agent: BaseAgent) -> None:
        self._agents[agent.role] = agent

    def get(self, role: AgentRole) -> BaseAgent:
        if role not in self._agents:
            raise KeyError(f"No agent registered for role '{role.value}'")
        return self._agents[role]

    def describe_all(self) -> list[dict[str, object]]:
        """Return metadata describing all registered agents."""
        return [
            {
                "role": agent.role.value,
                "name": agent.name,
                "description": agent.description,
                "capabilities": agent.capabilities,
            }
            for agent in self._agents.values()
        ]
