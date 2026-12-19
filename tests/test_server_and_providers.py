"""Tests for FastAPI server endpoints, HTTP providers, and experiment analysis.

Run with:
    python -m pytest tests/test_server_and_providers.py -v
"""
from __future__ import annotations

import asyncio
import os
import sys

import httpx
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vigil.config import Config                              # noqa: E402
from vigil.providers import (                                # noqa: E402
    GeminiProvider,
    OllamaProvider,
    ProviderError,
    RateLimitError,
)


def test_server_status_index_and_start_stop():
    import pytest
    pytest.importorskip("python_multipart")
    from fastapi.testclient import TestClient
    import server

    clip = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sample", "demo_clip.avi",
    )
    with TestClient(server.app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "text/html" in r_idx.headers.get("content-type", "")

        server.hub.pipeline = None
        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        assert r_status.json() == {"running": False}

        r_stop_idle = client.post("/api/stop")
        assert r_stop_idle.status_code == 400

        r_start = client.post(
            "/api/start",
            json={"url": clip, "provider": "mock", "audio": False, "run_id": "srv-test"},
        )
        assert r_start.status_code == 200
        body = r_start.json()
        assert body["ok"] is True
        assert body["status"]["running"] is True

        r_stop = client.post("/api/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["ok"] is True


def test_server_upload_endpoint():
    import pytest
    pytest.importorskip("python_multipart")
    from fastapi.testclient import TestClient
    import server

    uploaded_path = None
    try:
        with TestClient(server.app) as client:
            r = client.post(
                "/api/upload",
                files={"file": ("probe.bin", b"video-bytes", "application/octet-stream")},
            )
            assert r.status_code == 200
            data = r.json()
            assert data["ok"] is True
            assert data["filename"] == "probe.bin"
            uploaded_path = data["path"]
            assert os.path.exists(uploaded_path)
    finally:
        if uploaded_path and os.path.exists(uploaded_path):
            os.remove(uploaded_path)


def test_ollama_provider_success_and_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            mode = request.headers.get("x-test-mode", "ok")
            if mode == "429":
                return httpx.Response(429, text="rate limited")
            if mode == "500":
                return httpx.Response(500, text="server error")
            return httpx.Response(
                200,
                json={"response": "A person walks past.", "prompt_eval_count": 120, "eval_count": 6},
            )
        return httpx.Response(404)

    async def run():
        cfg = Config()
        p = OllamaProvider(cfg)
        p._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            res = await p.describe("describe", ["aGVsbG8="])
            assert res.text == "A person walks past."
            assert res.tokens_in == 120
            assert res.tokens_out == 6

            p._client = httpx.AsyncClient(
                transport=httpx.MockTransport(lambda req: httpx.Response(429, text="slow down"))
            )
            try:
                await p.describe("describe", [])
                assert False, "expected RateLimitError"
            except RateLimitError:
                pass

            p._client = httpx.AsyncClient(
                transport=httpx.MockTransport(lambda req: httpx.Response(500, text="oops"))
            )
            try:
                await p.describe("describe", [])
                assert False, "expected ProviderError"
            except ProviderError:
                pass
        finally:
            await p.aclose()

    asyncio.run(run())


def test_gemini_provider_success_and_errors():
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Traffic moves steadily."}]}}],
                "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 5},
            },
        )

    async def run():
        cfg = Config()
        cfg.gemini_api_key = "test-key"
        p = GeminiProvider(cfg)
        p._client = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))
        try:
            res = await p.describe("describe", ["aGVsbG8="])
            assert res.text == "Traffic moves steadily."
            assert res.tokens_in == 300
            assert res.tokens_out == 5

            p._client = httpx.AsyncClient(
                transport=httpx.MockTransport(lambda req: httpx.Response(503, text="busy"))
            )
            try:
                await p.describe("describe", [])
                assert False, "expected RateLimitError"
            except RateLimitError:
                pass

            p._client = httpx.AsyncClient(
                transport=httpx.MockTransport(lambda req: httpx.Response(400, text="bad req"))
            )
            try:
                await p.describe("describe", [])
                assert False, "expected ProviderError"
            except ProviderError:
                pass
        finally:
            await p.aclose()

    asyncio.run(run())


def test_analyze_compute_recall():
    from experiments.analyze import compute_recall

    df = pd.DataFrame({"stream_t": [12.0, 50.0]})
    ann = pd.DataFrame({
        "start_s": [10.0, 30.0, 48.0],
        "end_s": [14.0, 32.0, 52.0],
        "label": ["person", "audio_alarm", "audio_speech"],
    })
    # Event 1 (10-14) hit by 12.0; Event 2 (30-32) missed; Event 3 (48-52) hit by 50.0.
    assert abs(compute_recall(df, ann) - (2.0 / 3.0)) < 1e-6
    assert abs(compute_recall(df, ann, only_audio_cued=True) - 0.5) < 1e-6


def test_vllm_provider_and_mock_env_gate(monkeypatch):
    from vigil.providers import VllmProvider, make_provider

    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Two pedestrians cross the street."}}],
                "usage": {"prompt_tokens": 512, "completion_tokens": 7},
            },
        )

    async def run():
        cfg = Config(provider="vllm")
        p = make_provider(cfg)
        assert isinstance(p, VllmProvider)
        p._client = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))
        try:
            res = await p.describe("describe", ["aGVsbG8="])
            assert res.text == "Two pedestrians cross the street."
            assert res.tokens_in == 512
            assert res.tokens_out == 7

            p._client = httpx.AsyncClient(
                transport=httpx.MockTransport(lambda req: httpx.Response(429, text="busy"))
            )
            try:
                await p.describe("describe", [])
                assert False, "expected RateLimitError"
            except RateLimitError:
                pass
        finally:
            await p.aclose()

    asyncio.run(run())

    monkeypatch.setenv("VIGIL_ALLOW_MOCK", "false")
    try:
        make_provider(Config(provider="mock"))
        assert False, "expected ProviderError when VIGIL_ALLOW_MOCK=false"
    except ProviderError:
        pass


def test_mock_provider_empty_frames_is_deterministic():
    from vigil.providers import MockProvider

    async def run():
        p = MockProvider(Config(), latency=0.0)
        res = await p.describe("describe", [])
        assert res.text == "No decodable video frames in chunk."

    asyncio.run(run())


def test_server_auth_validation_health_and_metrics(monkeypatch):
    import pytest
    pytest.importorskip("python_multipart")
    from fastapi.testclient import TestClient
    import server

    with TestClient(server.app) as client:
        r_health = client.get("/healthz")
        assert r_health.status_code == 200
        assert r_health.json()["ok"] is True

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "vigil_pipeline_running" in r_metrics.text

        # Path traversal and unsupported schemes are rejected
        r_trav = client.post("/api/start", json={"url": "../../etc/passwd"})
        assert r_trav.status_code == 403
        r_scheme = client.post("/api/start", json={"url": "file:///etc/passwd"})
        assert r_scheme.status_code == 400

        monkeypatch.setenv("VIGIL_ALLOW_WEBCAM", "false")
        r_cam = client.post("/api/start", json={"url": "0"})
        assert r_cam.status_code == 403

        # Upload size limit enforcement
        monkeypatch.setenv("VIGIL_MAX_UPLOAD_MB", "1")
        oversized = b"x" * (1024 * 1024 + 10)
        r_big = client.post(
            "/api/upload",
            files={"file": ("big.bin", oversized, "application/octet-stream")},
        )
        assert r_big.status_code == 413

        # Bearer token enforcement when VIGIL_API_TOKEN is set
        monkeypatch.setenv("VIGIL_API_TOKEN", "secret-token")
        assert client.get("/api/status").status_code == 401
        assert client.get("/healthz").status_code == 200
        assert client.get(
            "/api/status",
            headers={"Authorization": "Bearer secret-token"},
        ).status_code == 200


def test_escalation_hold_not_overwritten_by_adaptive_tau():
    import numpy as np
    from vigil.chunker import Escalator
    from vigil.gate import GateStats, VideoGate

    cfg = Config()
    cfg.adaptive_tau = True
    cfg.adaptive_window = 10
    cfg.escalation_enabled = True
    cfg.escalation_hold_s = 10.0
    cfg.escalation_tau = 0.98
    cfg.escalation_rms_threshold = 0.05

    stats = GateStats()
    gate = VideoGate(cfg, stats)
    esc = Escalator(cfg, gate, stats)

    base = np.full((64, 64, 3), 100, dtype=np.uint8)
    for _ in range(6):
        gate.should_keep(base)

    assert esc.consider(speech=True, rms=0.5, t=1.0) is True
    assert gate.tau == cfg.escalation_tau

    # Subsequent frames during hold must not clobber the escalated tau.
    noisy = np.full((64, 64, 3), 150, dtype=np.uint8)
    gate.should_keep(noisy)
    assert gate.tau == cfg.escalation_tau

    # Once hold expires, tick() restores adaptive tau.
    esc.tick(t=12.0)
    assert gate._tau_override is None


def test_compaction_tokens_counted_and_rate_limited():
    from vigil.memory import RollingMemory
    from vigil.metrics import RateLimiter
    from vigil.providers import Completion

    class SpyProvider:
        async def describe(self, prompt: str, images: list[str]) -> Completion:
            return Completion(text="compacted summary", tokens_in=55, tokens_out=12)

    async def run():
        cfg = Config()
        cfg.memory_recent_k = 2
        cfg.memory_compact_every = 2
        mem = RollingMemory(cfg)
        limiter = RateLimiter(max_calls=10, window_s=60.0)
        for i in range(4):
            mem.append(f"event {i}")
        res = await mem.maybe_compact(SpyProvider(), limiter=limiter)
        assert res is not None
        assert res["tokens_in"] == 55
        assert res["tokens_out"] == 12
        assert len(limiter._calls) == 1

    asyncio.run(run())


def test_circuit_breaker_opens_and_caps_metrics():
    from vigil.chunker import Chunk
    from vigil.gate import GateStats
    from vigil.metrics import RunMetrics
    from vigil.pipeline import Pipeline

    stats = GateStats()
    for i in range(4000):
        stats.ssim_scores.append(0.9)
    assert len(stats.ssim_scores) == 3600

    metrics = RunMetrics()
    for i in range(4000):
        metrics.record(10, 5, 0.1, 0, float(i))
    assert len(metrics.latencies) == 3600

    class FailingProvider:
        name = "failing"
        calls = 0

        async def describe(self, prompt: str, images: list[str]):
            self.calls += 1
            raise ProviderError("upstream down")

        async def aclose(self):
            return None

    async def run():
        cfg = Config(provider="mock")
        cfg.max_retries = 1
        cfg.circuit_breaker_threshold = 2
        cfg.circuit_breaker_cooldown_s = 60.0
        pipe = Pipeline("0", cfg, with_audio=False)
        pipe.provider = FailingProvider()
        events = []
        pipe.subscribe(events.append)

        for idx in range(3):
            await pipe._process(Chunk(index=idx, t_start=float(idx), t_end=float(idx + 1)))

        # 3rd chunk should be skipped immediately without calling provider.
        assert pipe.provider.calls == 2
        assert any(e.get("type") == "degraded" for e in events)
        assert any(e.get("error") == "circuit_open" for e in events)

    asyncio.run(run())


def test_upload_sanitizes_path_and_enforces_size_limit(monkeypatch):
    import pytest
    pytest.importorskip("python_multipart")
    from fastapi.testclient import TestClient
    import server

    monkeypatch.setenv("VIGIL_MAX_UPLOAD_MB", "1")
    uploaded_path = None
    try:
        with TestClient(server.app) as client:
            r = client.post(
                "/api/upload",
                files={"file": ("../../nested/clip.mp4", b"abc", "video/mp4")},
            )
            assert r.status_code == 200
            data = r.json()
            assert data["filename"] == "clip.mp4"
            uploaded_path = data["path"]
            assert os.path.dirname(uploaded_path).endswith("uploads")

            r_big = client.post(
                "/api/upload",
                files={"file": ("big.bin", b"x" * (1024 * 1024 + 10), "application/octet-stream")},
            )
            assert r_big.status_code == 413
    finally:
        if uploaded_path and os.path.exists(uploaded_path):
            os.remove(uploaded_path)


def test_model_adapters_http_contracts():
    import json
    from models.adapters import GeminiAdapter, MoondreamAdapter, QwenVLAdapter

    def gemini_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["contents"][0]["parts"][1]["inlineData"]["mimeType"] == "image/jpeg"
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "gemini ok"}]}}],
                "usageMetadata": {"promptTokenCount": 111, "candidatesTokenCount": 9, "totalTokenCount": 120},
            },
        )

    g = GeminiAdapter(api_key="k")
    g._client = httpx.Client(transport=httpx.MockTransport(gemini_handler))
    res_g = g.analyze_frame(b"jpeg", "describe")
    assert res_g.description == "gemini ok"
    assert res_g.token_usage["total_tokens"] == 120

    def qwen_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen2.5-vl-7b-instruct"}]})
        body = json.loads(req.content)
        url = body["messages"][0]["content"][1]["image_url"]["url"]
        assert url.startswith("data:image/jpeg;base64,")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "qwen ok"}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 10, "total_tokens": 210},
            },
        )

    q = QwenVLAdapter()
    q._client = httpx.Client(transport=httpx.MockTransport(qwen_handler))
    assert q.health_check() is True
    res_q = q.analyze_frame(b"jpeg", "describe")
    assert res_q.description == "qwen ok"
    assert res_q.token_usage["total_tokens"] == 210

    def ollama_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/api/tags"):
            return httpx.Response(200, json={"models": []})
        body = json.loads(req.content)
        assert body["stream"] is False
        assert len(body["images"]) == 1
        return httpx.Response(
            200,
            json={"response": "moondream ok", "prompt_eval_count": 80, "eval_count": 8},
        )

    m = MoondreamAdapter()
    m._client = httpx.Client(transport=httpx.MockTransport(ollama_handler))
    assert m.health_check() is True
    res_m = m.analyze_frame(b"jpeg", "describe")
    assert res_m.description == "moondream ok"
    assert res_m.token_usage["total_tokens"] == 88
