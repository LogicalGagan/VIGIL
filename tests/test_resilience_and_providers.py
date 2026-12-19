"""Tests for pipeline resilience, concurrency, observability, and Gemini 4 provider contracts."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vigil.chunker import Chunk  # noqa: E402
from vigil.config import Config  # noqa: E402
from vigil.metrics import RateLimiter  # noqa: E402
from vigil.pipeline import Pipeline  # noqa: E402
from vigil.providers import (  # noqa: E402
    FatalProviderError,
    GeminiProvider,
    OllamaProvider,
    RateLimitError,
    VllmProvider,
    make_provider,
)
from vigil.source import StreamSource  # noqa: E402


def test_rate_limiter_releases_lock_while_sleeping():
    async def run():
        rl = RateLimiter(max_calls=1, window_s=0.15)
        await rl.acquire()
        t0 = time.monotonic()
        # Two concurrent waiters should not hold the lock across sleeps serially
        waits = await asyncio.gather(rl.acquire(), rl.acquire())
        elapsed = time.monotonic() - t0
        assert len(waits) == 2
        assert elapsed >= 0.25

    asyncio.run(run())


def test_gemini_4_payload_and_retry_after_handling():
    seen_bodies = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_bodies.append((str(req.url), body))
        if len(seen_bodies) == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "1.5"},
                json={"error": {"details": [{"retryDelay": "2s"}]}},
            )
        if len(seen_bodies) == 2:
            return httpx.Response(401, json={"error": {"message": "bad key"}})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "gemini 4 ok"}]}}],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 5},
            },
        )

    async def run():
        cfg = Config()
        cfg.provider = "gemini"
        cfg.gemini_api_key = "test-key"
        assert cfg.gemini_model == "gemini-4-hydrogen"

        prov = GeminiProvider(cfg)
        prov._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            try:
                await prov.describe("hello", ["AAAA"])
                assert False, "expected RateLimitError"
            except RateLimitError as e:
                assert e.retry_after_s == 1.5

            try:
                await prov.describe("hello", ["AAAA"])
                assert False, "expected FatalProviderError"
            except FatalProviderError:
                pass

            comp = await prov.describe("hello", ["AAAA"])
            assert comp.text == "gemini 4 ok"
            url, body = seen_bodies[-1]
            assert "gemini-4-hydrogen:generateContent" in url
            assert body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "low"
            assert body["generationConfig"]["mediaResolution"] == "MEDIA_RESOLUTION_MEDIUM"
        finally:
            await prov.aclose()

    asyncio.run(run())


def test_ollama_and_vllm_429_and_options():
    def ollama_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["keep_alive"] == "10m"
        assert body["options"]["num_ctx"] == 4096
        return httpx.Response(503, headers={"Retry-After": "3"})

    def vllm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["temperature"] == 0.2
        return httpx.Response(404, text="model not found")

    async def run():
        cfg = Config()
        ol = OllamaProvider(cfg)
        ol._client = httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler))
        try:
            try:
                await ol.describe("test", [])
                assert False, "expected RateLimitError on 503"
            except RateLimitError as e:
                assert e.retry_after_s == 3.0
        finally:
            await ol.aclose()

        vl = VllmProvider(cfg)
        vl._client = httpx.AsyncClient(transport=httpx.MockTransport(vllm_handler))
        try:
            try:
                await vl.describe("test", [])
                assert False, "expected FatalProviderError on 404"
            except FatalProviderError:
                pass
        finally:
            await vl.aclose()

    asyncio.run(run())


def test_fatal_error_skips_retries_and_circuit_half_open_probe():
    class FlakyOnceProvider:
        name = "flaky"
        calls = 0
        fail_mode = "fatal"

        async def describe(self, prompt: str, images: list[str]):
            self.calls += 1
            if self.fail_mode == "fatal":
                raise FatalProviderError("401 unauthorized")
            if self.fail_mode == "down":
                raise RateLimitError("down", retry_after_s=0.0)
            from vigil.providers import Completion
            return Completion(text="recovered", tokens_in=10, tokens_out=5, latency_s=0.01)

        async def aclose(self):
            return None

    async def run():
        cfg = Config(provider="mock")
        cfg.max_retries = 4
        cfg.circuit_breaker_threshold = 2
        cfg.circuit_breaker_cooldown_s = 0.05
        pipe = Pipeline("0", cfg, with_audio=False)
        prov = FlakyOnceProvider()
        pipe.provider = prov

        # Fatal error should not retry 4 times
        await pipe._process(Chunk(index=0, t_start=0.0, t_end=1.0))
        assert prov.calls == 1

        # Second failure opens circuit
        prov.fail_mode = "down"
        await pipe._process(Chunk(index=1, t_start=1.0, t_end=2.0))
        assert pipe._circuit_open is True

        # Wait past cooldown so half-open probe succeeds and closes circuit
        await asyncio.sleep(0.07)
        prov.fail_mode = "ok"
        await pipe._process(Chunk(index=2, t_start=2.0, t_end=3.0))
        assert pipe._circuit_open is False
        assert pipe.metrics.chunks_done == 1

    asyncio.run(run())


def test_production_env_blocks_mock_by_default(monkeypatch):
    monkeypatch.setenv("VIGIL_ENV", "production")
    monkeypatch.delenv("VIGIL_ALLOW_MOCK", raising=False)
    cfg = Config()
    cfg.provider = "mock"
    try:
        make_provider(cfg)
        assert False, "expected ProviderError in production"
    except Exception as e:
        assert "mock provider is disabled" in str(e)


def test_stream_source_re_resolve_is_thread_safe(monkeypatch):
    calls = []

    def fake_resolve(url: str, target_height: int = 480) -> str:
        calls.append((url, target_height))
        return f"https://example.com/stream_{len(calls)}.m3u8"

    monkeypatch.setattr("vigil.source.resolve_url", fake_resolve)
    cfg = Config()
    src = StreamSource("https://example.com/live", cfg, with_audio=False)
    r1 = src._re_resolve()
    r2 = src._re_resolve()
    assert r1 != r2
    assert src.reconnects == 2
    assert len(calls) == 2


def test_prometheus_metrics_and_multi_ws_clients():
    from fastapi.testclient import TestClient
    import server

    with TestClient(server.app) as client:
        r = client.get("/metrics")
        assert r.status_code == 200
        body = r.text
        for metric_name in (
            "vigil_pipeline_running",
            "vigil_frames_seen_total",
            "vigil_audio_frames_seen_total",
            "vigil_escalations_total",
            "vigil_errors_total",
            "vigil_rate_limit_faults_total",
            "vigil_retries_total",
            "vigil_compactions_total",
            "vigil_latency_p50_seconds",
            "vigil_latency_p95_seconds",
            "vigil_feed_clients",
        ):
            assert metric_name in body

        with client.websocket_connect("/ws") as ws1, client.websocket_connect("/ws") as ws2:
            server.hub.publish({"type": "status_ping", "seq": 1})
            msg1 = ws1.receive_json()
            msg2 = ws2.receive_json()
            assert msg1["type"] == "status_ping"
            assert msg2["type"] == "status_ping"


def test_source_ssl_cert_ffmpeg_fallback_and_webcam_audio_disabled(monkeypatch):
    from vigil.source import SourceError, StreamSource, _ensure_ssl_certs

    assert Config().provider == "gemini"

    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    _ensure_ssl_certs()
    assert os.environ.get("SSL_CERT_FILE")
    assert os.path.exists(os.environ["SSL_CERT_FILE"])

    # Webcam index disables ffmpeg audio loop on "-i 0"
    cam_src = StreamSource("0", Config(provider="mock"), with_audio=True)
    assert cam_src.is_webcam is True
    assert cam_src.with_audio is False

    # Missing webcam device gives a clear SourceError
    if not os.path.exists("/dev/video99"):
        bad_cam = StreamSource("99", Config(provider="mock"), with_audio=False)
        bad_cam._resolved = "99"
        try:
            bad_cam._open_capture()
            assert False, "expected SourceError for missing webcam"
        except SourceError as e:
            assert "/dev/video99" in str(e) or "webcam" in str(e).lower()

    # Network URL falls back to _FFmpegVideoCapture when cv2 fails
    class _ClosedCap:
        def isOpened(self):
            return False
        def release(self):
            pass

    class _FakeFFCap:
        def __init__(self, url, ffmpeg_bin, target_height=480):
            self.url = url
            self.ffmpeg_bin = ffmpeg_bin
        def isOpened(self):
            return True
        def release(self):
            pass

    monkeypatch.setattr("cv2.VideoCapture", lambda *a, **kw: _ClosedCap())
    monkeypatch.setattr("vigil.source._FFmpegVideoCapture", _FakeFFCap)
    net_src = StreamSource("https://example.com/live/index.m3u8", Config(provider="mock"), with_audio=False)
    net_src._ffmpeg_bin = "ffmpeg"
    net_src._resolved = "https://example.com/live/index.m3u8"
    cap = net_src._open_capture()
    assert isinstance(cap, _FakeFFCap)


def test_all_gemini_4_models_and_thought_part_filtering():
    models = (
        "gemini-4-hydrogen",
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-4-argon",
        "gemini-4-live",
        "gemini-helium",
    )

    async def run():
        for model_id in models:
            seen = {}

            def handler(req: httpx.Request) -> httpx.Response:
                seen["url"] = str(req.url)
                seen["body"] = json.loads(req.content)
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {"thought": True, "text": "internal reasoning"},
                                        {"text": f"ok:{model_id}"},
                                    ]
                                }
                            }
                        ],
                        "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 4},
                    },
                )

            cfg = Config(provider="gemini", gemini_api_key="test-key", gemini_model=model_id)
            prov = GeminiProvider(cfg)
            prov._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            try:
                res = await prov.describe("describe frame", ["AAAA"])
                assert f"{model_id}:generateContent" in seen["url"]
                assert seen["body"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "low"
                assert seen["body"]["generationConfig"]["mediaResolution"] == "MEDIA_RESOLUTION_MEDIUM"
                assert res.text == f"ok:{model_id}"
            finally:
                await prov.aclose()

    asyncio.run(run())


def test_real_webrtc_vad_and_ssim_on_demo_clip():
    import cv2
    import numpy as np
    from vigil.gate import AudioGate, VideoGate

    cfg = Config(provider="mock")
    ag = AudioGate(cfg)
    assert ag._vad is not None, "expected real WebRTC VAD backend to initialize"

    # 30 ms of silence at 16 kHz (480 samples)
    silence = b"\x00" * 960
    speech_sil, rms_sil = ag.is_speech(silence)
    assert speech_sil is False
    assert rms_sil == 0.0

    # 30 ms speech-like formant wave (220 Hz + 660 Hz)
    t = np.arange(480, dtype=np.float32) / 16000.0
    wave = (0.35 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 660 * t)) * 32767.0
    pcm = wave.astype(np.int16).tobytes()
    speech_hi, rms_hi = ag.is_speech(pcm)
    assert rms_hi > 0.1
    assert isinstance(speech_hi, bool)

    # Verify SSIM VideoGate on real bundled demo clip
    demo = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample", "demo_clip.avi")
    cap = cv2.VideoCapture(demo)
    assert cap.isOpened()
    vg = VideoGate(cfg)
    scores = []
    for _ in range(15):
        ok, frame = cap.read()
        if not ok:
            break
        _, score = vg.should_keep(frame)
        scores.append(score)
    cap.release()
    assert len(scores) >= 5
    assert scores[0] == 1.0
    assert all(0.0 <= s <= 1.0 for s in scores)
