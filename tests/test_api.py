"""Integration tests for FastAPI REST, SSE, memory inspection, and benchmark endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def test_api_end_to_end_run_memory_and_benchmark() -> None:
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "healthy"
        assert hdata["memory_backend"] in ("redis", "fakeredis")

        # Execute synchronous multi-agent run
        resp = client.post(
            "/api/v1/runs",
            json={
                "prompt": "Build an O(1) LRU cache with TTL expiration in Python",
                "session_id": "api-sess-1",
                "provider": "local",
                "simulate_initial_bug": True,
            },
        )
        assert resp.status_code == 200
        run = resp.json()
        assert run["status"] == "completed"
        assert run["self_debug_count"] >= 1
        run_id = run["run_id"]

        # Retrieve run & SSE replay
        fetched = client.get(f"/api/v1/runs/{run_id}")
        assert fetched.status_code == 200
        assert fetched.json()["run_id"] == run_id

        stream = client.get(f"/api/v1/runs/{run_id}/stream")
        assert stream.status_code == 200
        assert "agent_message" in stream.text

        # Inspect Redis session memory & keys
        sess = client.get("/api/v1/sessions/api-sess-1")
        assert sess.status_code == 200
        assert sess.json()["turn_count"] == 2

        keys = client.get("/api/v1/memory/keys")
        assert keys.status_code == 200
        assert len(keys.json()) >= 1

        # Telemetry & benchmark suite
        agents = client.get("/api/v1/agents")
        assert agents.status_code == 200
        assert len(agents.json()["telemetry"]) >= 1

        bench = client.post("/api/v1/evals/benchmark")
        assert bench.status_code == 200
        bdata = bench.json()
        assert bdata["total_scenarios"] == 3
        assert bdata["pass_rate"] == 1.0
        assert bdata["total_self_debug_recoveries"] >= 3

        # Dashboard HTML loads
        home = client.get("/")
        assert home.status_code == 200
        assert "Stratagem" in home.text
