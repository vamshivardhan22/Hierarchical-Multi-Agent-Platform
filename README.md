# Stratagem — Hierarchical Multi-Agent Platform

> **Python • FastAPI • LLMs (OpenAI / Anthropic / Gemini / Zero-Key Local) • Redis**

Stratagem is a production-structured **Hierarchical Multi-Agent Orchestration Platform** that decomposes complex user requests into validated Directed Acyclic Graphs (DAGs), dispatches specialized AI agents across concurrent dependency waves, verifies code in an isolated Python execution sandbox with **automated traceback-driven self-debugging**, gates outputs via **rubric-based evaluation**, and persists multi-turn conversational + episodic memory in **Redis**.

---

## Architecture Overview

```mermaid
flowchart TD
    U[User / Client / Mission Control UI] --> API[FastAPI + SSE Stream]
    API --> ORCH[Hierarchical Orchestrator]
    ORCH -->|Load turns & lessons| REDIS[(Redis Memory Store)]
    ORCH -->|Tier 0 Decompose| PLAN[Planner Agent]
    PLAN -->|Validated TaskGraph DAG| ORCH

    subgraph Wave Execution & A2A Bus
        ORCH <-->|Typed AgentEnvelope| BUS[Modular Message Bus + Redis Pub/Sub]
        BUS --> RES[Researcher Agent]
        BUS --> ARCH[Architect Agent]
        BUS --> CODE[Coder Agent]
    end

    CODE -->|Execute Code + Tests| SBX[Isolated Python Sandbox]
    SBX -->|Exit != 0 + Traceback| DBG[Debugger Agent]
    DBG -->|Diagnosis + Patch + Episodic Lesson| CODE
    DBG -->|Persist Lesson| REDIS

    RES & ARCH & CODE -->|Artifacts| BB[(Redis Run Blackboard)]
    BB --> EVAL[Evaluator Agent - Rubric Gate]
    EVAL -->|Score < Threshold| ORCH
    EVAL -->|PASS| SYNTH[Synthesizer Agent]
    SYNTH --> API
```

---

## What Makes Stratagem Stand Out

1. **Topological DAG Wave Execution & Dynamic Re-Planning**
   - `PlannerAgent` decomposes requests into typed `TaskNode` DAGs validated by Kahn's topological sort (`TaskGraph.topological_waves()`), running independent tasks concurrently while injecting curated upstream artifacts only to dependent nodes.
   - If a primary node exhausts retries, `PlannerAgent.replan_failed_node()` dynamically patches the live graph with a recovery task instead of crashing the run.

2. **Real Python Sandbox + Traceback-Driven Self-Debugging**
   - `CoderAgent` outputs both implementation and automated unit tests, executed inside an isolated subprocess (`PythonSandbox`).
   - Failures capture exact `stderr` tracebacks, transition the node to `DEBUGGING`, invoke `DebuggerAgent.diagnose_and_patch()`, re-verify in the sandbox, and persist reusable **Episodic Lessons** to Redis.

3. **Tier-2 Evaluation Gate & Critique-Guided Retries**
   - `EvaluatorAgent` combines deterministic gates (`sandbox_exit_zero`, `has_tests`, `non_empty_output`) with 4-dimension scoring (`correctness`, `completeness`, `clarity`, `groundedness`).
   - Outputs scoring below `EVAL_PASS_THRESHOLD` (default `0.75`) trigger structured `CRITIQUE` messages and guided retries.

4. **Dual-Tier Redis Memory Architecture**
   - **Conversational Memory (`hmap:session:{id}:turns`)**: Multi-turn context with TTL and sliding-window summarization (`hmap:session:{id}:summary`).
   - **Shared Run Blackboard (`hmap:run:{id}:blackboard`)**: Decoupled inter-agent artifact exchange.
   - **Episodic Lessons (`hmap:lessons`)**: Past bug symptoms and resolutions retrieved into future plans.
   - **Telemetry (`hmap:telemetry:agents`)**: Per-agent success rate, first-pass rate, self-debug recovery count, and average score.
   - Connects to live Redis (`REDIS_URL`) and gracefully falls back to in-process `fakeredis` when no external Redis daemon is running.

5. **Resilience & Multi-Provider LLM Routing**
   - Supports **Gemini**, **OpenAI**, and **Anthropic** with automatic cross-provider fallback, exponential backoff retries, per-agent **Circuit Breakers** (`closed -> open -> half_open`), and a zero-key **Local Deterministic Engine** so the entire system + real sandbox self-debugging runs immediately out of the box.

6. **Live Mission Control Dashboard & Benchmark Suite**
   - Built-in web console served at `/` backed by **Server-Sent Events (`GET /api/v1/runs/{run_id}/stream`)**, live DAG wave cards, A2A message feed, self-debug traceback/patch inspector, Redis key browser, and a one-click `/api/v1/evals/benchmark` harness.

---

## Quick Start

### 1. Run Locally (Zero External Dependencies Required)
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open **http://127.0.0.1:8000** in your browser to launch runs in Mission Control, or visit **http://127.0.0.1:8000/docs** for interactive OpenAPI docs.

### 2. Run with Live Redis + Docker Compose
```bash
cp .env.example .env
# Optional: add GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY in .env
docker compose up --build
```

### 3. Run via CLI
```bash
python -m scripts.cli "Implement a Token Bucket rate limiter in Python with boundary tests"
```

### 4. Run Automated Tests
```bash
pytest -v
```

---

## Key API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Service status, Redis backend (`redis`/`fakeredis`), available providers, circuit breakers |
| `POST` | `/api/v1/runs` | Execute a hierarchical multi-agent run (`?background=true` for SSE streaming) |
| `GET` | `/api/v1/runs/{run_id}` | Full `RunState` including DAG, debug history, evaluation reports, and A2A messages |
| `GET` | `/api/v1/runs/{run_id}/stream` | Live Server-Sent Events (SSE) stream of agent messages and task updates |
| `GET` | `/api/v1/sessions/{session_id}` | Inspect Redis conversational turns and rolling summary |
| `GET` | `/api/v1/memory/keys` | Inspect active `hmap:*` Redis keys, types, sizes, and TTLs |
| `GET` | `/api/v1/lessons` | List episodic self-debugging lessons learned |
| `GET` | `/api/v1/agents` | Agent registry metadata, circuit breaker states, and performance telemetry |
| `POST` | `/api/v1/evals/benchmark` | Run 3-scenario evaluation benchmark verifying planning, self-debugging, and scoring |
