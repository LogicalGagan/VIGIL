"""FastAPI server for VIGIL.

POST /api/start   {url, tau?, escalation?, provider?, bounded?, audio?}
POST /api/stop
GET  /api/status
GET  /api/feed    MJPEG stream of captured frames
POST /api/upload  chunked video upload into uploads/
GET  /healthz     dependency and server readiness check
GET  /metrics     Prometheus text metrics
WS   /ws          pushes pipeline events to connected browsers

Run:  uvicorn server:app --reload --port 8000
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hmac
import logging
import os
import shutil
import time
from typing import Any
from urllib.parse import urlparse

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from vigil.config import Config
from vigil.pipeline import Pipeline

logging.basicConfig(
    level=os.environ.get("VIGIL_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
)
log = logging.getLogger("vigil.server")

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
UPLOADS_DIR = os.path.realpath(os.path.join(HERE, "uploads"))
SAMPLE_DIR = os.path.realpath(os.path.join(HERE, "sample"))

_ALLOWED_SCHEMES = {"http", "https", "rtsp", "rtsps"}


def _cleanup_old_uploads() -> None:
    """Remove uploaded files older than VIGIL_UPLOAD_TTL_HOURS if set."""
    ttl_hours = float(os.environ.get("VIGIL_UPLOAD_TTL_HOURS", "24"))
    if ttl_hours <= 0 or not os.path.isdir(UPLOADS_DIR):
        return
    cutoff = time.time() - (ttl_hours * 3600.0)
    for name in os.listdir(UPLOADS_DIR):
        path = os.path.join(UPLOADS_DIR, name)
        try:
            if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                os.remove(path)
        except OSError:
            pass


def _is_within(path: str, root: str) -> bool:
    real = os.path.realpath(path)
    return real == root or real.startswith(root + os.sep)


def _validate_source_url(raw_url: str) -> str:
    """Validate stream URLs and restrict local file paths to uploads/ or sample/."""
    url = (raw_url or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="stream url is required")

    if url.isdigit():
        allow_cam = os.environ.get("VIGIL_ALLOW_WEBCAM", "true").strip().lower() in ("1", "true", "yes")
        if not allow_cam:
            raise HTTPException(status_code=403, detail="webcam indices are disabled")
        return url

    parsed = urlparse(url)
    if parsed.scheme:
        if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
            raise HTTPException(status_code=400, detail=f"unsupported URL scheme: {parsed.scheme}")
        if not parsed.netloc:
            raise HTTPException(status_code=400, detail="URL must include a host")
        return url

    candidate = url if os.path.isabs(url) else os.path.join(HERE, url)
    if not (_is_within(candidate, UPLOADS_DIR) or _is_within(candidate, SAMPLE_DIR)):
        raise HTTPException(
            status_code=403,
            detail="local paths must reside inside uploads/ or sample/",
        )
    return url


def _verify_token(request: Request) -> None:
    """Enforce bearer token auth when VIGIL_API_TOKEN is configured."""
    expected = os.environ.get("VIGIL_API_TOKEN", "").strip()
    if not expected:
        return
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not token:
        token = request.query_params.get("token", "").strip()
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="unauthorized")


def _verify_ws_token(ws: WebSocket) -> bool:
    expected = os.environ.get("VIGIL_API_TOKEN", "").strip()
    if not expected:
        return True
    auth = ws.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not token:
        token = ws.query_params.get("token", "").strip()
    return bool(token) and hmac.compare_digest(token, expected)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    hub.attach_loop()
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    _cleanup_old_uploads()
    try:
        yield
    finally:
        if hub.pipeline and hub.pipeline._running:
            log.info("stopping active pipeline during server shutdown")
            await hub.pipeline.stop()


app = FastAPI(title="VIGIL", version="0.1.0", lifespan=_lifespan)

_cors_origins = [
    o.strip() for o in os.environ.get("VIGIL_CORS_ORIGINS", "*").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _no_cache_ui(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


class StartRequest(BaseModel):
    url: str
    tau: float | None = None
    adaptive: bool | None = None
    escalation: bool | None = None
    provider: str | None = None
    model: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    thinking_level: str | None = None
    media_resolution: str | None = None
    rate_limit_calls: int | None = None
    rate_limit_window_s: float | None = None
    max_concurrency: int | None = None
    bounded: bool | None = None
    audio: bool = True
    gate: bool | None = None
    run_id: str | None = None
    api_key: str | None = None
    emit_thumbnails: bool | None = True


class Hub:
    """Fans pipeline events and encoded MJPEG frames out to connected browsers."""

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.pipeline: Pipeline | None = None
        self.pipeline_lock = asyncio.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._recent: list[dict] = []
        self._feed_clients: int = 0
        self._last_frame_id: int | None = None
        self._last_jpeg: bytes | None = None

    def attach_loop(self) -> None:
        self._loop = asyncio.get_running_loop()

    async def connect(self, ws: WebSocket) -> bool:
        max_ws = int(os.environ.get("VIGIL_MAX_WS_CLIENTS", "50"))
        if len(self.clients) >= max_ws:
            await ws.close(code=1013)
            return False
        await ws.accept()
        self.clients.add(ws)
        for ev in self._recent[-40:]:
            try:
                await ws.send_json(ev)
            except Exception:
                break
        return True

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    def publish(self, event: dict) -> None:
        if event.get("type") != "frame":
            self._recent.append(event)
            self._recent = self._recent[-200:]
        if self._loop and not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(self._send(event), self._loop)

    async def _send(self, event: dict) -> None:
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_json(event)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    def get_encoded_frame(self) -> bytes | None:
        """Encode latest_frame at most once per unique frame object."""
        if not self.pipeline or not self.pipeline._running or not self.pipeline.source:
            return None
        frame = getattr(self.pipeline.source, "latest_frame", None)
        if frame is None:
            return None
        fid = id(frame)
        if fid == self._last_frame_id and self._last_jpeg is not None:
            return self._last_jpeg
        import cv2
        ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ret:
            return None
        self._last_frame_id = fid
        self._last_jpeg = buffer.tobytes()
        return self._last_jpeg


hub = Hub()


@app.get("/")
async def index() -> Any:
    path = os.path.join(STATIC, "index.html")
    if not os.path.exists(path):
        return JSONResponse({"error": "static/index.html missing"}, 500)
    return FileResponse(path)


@app.get("/healthz")
async def healthz() -> Any:
    """Report server and external media tool readiness."""
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    try:
        import yt_dlp  # noqa: F401
        ytdlp_ok = True
    except ImportError:
        ytdlp_ok = False
    return {
        "ok": True,
        "running": bool(hub.pipeline and hub.pipeline._running),
        "dependencies": {
            "ffmpeg": ffmpeg_ok,
            "yt_dlp": ytdlp_ok,
        },
        "ws_clients": len(hub.clients),
        "feed_clients": hub._feed_clients,
    }


@app.get("/metrics", dependencies=[Depends(_verify_token)])
async def prometheus_metrics() -> Any:
    """Expose pipeline counters in Prometheus text format."""
    s = hub.pipeline.status() if hub.pipeline else {}
    g = s.get("gate", {})
    m = s.get("metrics", {})
    mem = s.get("memory", {})
    lines = [
        f"vigil_pipeline_running {1 if s.get('running') else 0}",
        f"vigil_frames_seen_total {g.get('frames_seen', 0)}",
        f"vigil_frames_kept_total {g.get('frames_kept', 0)}",
        f"vigil_frames_dropped_total {g.get('frames_dropped', 0)}",
        f"vigil_audio_frames_seen_total {g.get('audio_frames_seen', 0)}",
        f"vigil_audio_frames_kept_total {g.get('audio_frames_kept', 0)}",
        f"vigil_escalations_total {g.get('escalations', 0)}",
        f"vigil_tokens_in_total {m.get('tokens_in', 0)}",
        f"vigil_tokens_out_total {m.get('tokens_out', 0)}",
        f"vigil_tokens_total {m.get('tokens_total', 0)}",
        f"vigil_errors_total {m.get('errors', 0)}",
        f"vigil_rate_limit_faults_total {m.get('rate_limit_faults', 0)}",
        f"vigil_retries_total {m.get('retries', 0)}",
        f"vigil_compactions_total {mem.get('compactions', m.get('compactions', 0))}",
        f"vigil_latency_p50_seconds {m.get('p50_latency_s', 0)}",
        f"vigil_latency_p95_seconds {m.get('p95_latency_s', 0)}",
        f"vigil_queue_depth {s.get('queue_depth', 0)}",
        f"vigil_reconnects_total {s.get('reconnects', 0)}",
        f"vigil_ws_clients {len(hub.clients)}",
        f"vigil_feed_clients {hub._feed_clients}",
    ]
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


@app.post("/api/start", dependencies=[Depends(_verify_token)])
async def start(req: StartRequest) -> Any:
    clean_url = _validate_source_url(req.url)

    async with hub.pipeline_lock:
        if hub.pipeline and hub.pipeline._running:
            log.info("stopping previous pipeline before starting new one")
            await hub.pipeline.stop()
            await asyncio.sleep(0.2)

        cfg = Config.from_env()
        if req.tau is not None:
            cfg.ssim_tau = float(req.tau)
        if req.adaptive is not None:
            cfg.adaptive_tau = bool(req.adaptive)
        if req.escalation is not None:
            cfg.escalation_enabled = bool(req.escalation)
        if req.provider:
            cfg.provider = req.provider
        if req.model:
            m = req.model.strip()
            if cfg.provider == "gemini":
                cfg.gemini_model = m
            elif cfg.provider == "ollama":
                cfg.ollama_model = m
            elif cfg.provider == "vllm":
                cfg.vllm_model = m
        if req.temperature is not None:
            cfg.temperature = max(0.0, min(2.0, float(req.temperature)))
        if req.max_output_tokens is not None:
            cfg.max_output_tokens = max(16, min(4096, int(req.max_output_tokens)))
        if req.thinking_level:
            cfg.gemini_thinking_level = req.thinking_level.strip()
        if req.media_resolution:
            cfg.gemini_media_resolution = req.media_resolution.strip()
        if req.rate_limit_calls is not None:
            cfg.rate_limit_calls = max(1, int(req.rate_limit_calls))
        if req.rate_limit_window_s is not None:
            cfg.rate_limit_window_s = max(1.0, float(req.rate_limit_window_s))
        if req.max_concurrency is not None:
            cfg.max_concurrency = max(1, min(16, int(req.max_concurrency)))
        if req.bounded is not None:
            cfg.memory_bounded = bool(req.bounded)
        if req.gate is not None:
            cfg.gate_enabled = bool(req.gate)
        if req.api_key:
            cfg.gemini_api_key = req.api_key.strip()
        if req.emit_thumbnails is not None:
            cfg.emit_thumbnails = bool(req.emit_thumbnails)
        cfg.run_id = req.run_id or f"ui-{int(time.time())}"

        try:
            pipeline = Pipeline(clean_url, cfg, with_audio=req.audio)
        except Exception as e:
            log.exception("failed to construct pipeline")
            return JSONResponse({"error": str(e)}, 400)

        pipeline.subscribe(hub.publish)
        hub.pipeline = pipeline
        hub._last_frame_id = None
        hub._last_jpeg = None
        try:
            await pipeline.start()
        except Exception as e:
            log.exception("failed to start")
            return JSONResponse({"error": str(e)}, 500)
        return {"ok": True, "run_id": cfg.run_id, "status": pipeline.status()}


@app.get("/api/feed", dependencies=[Depends(_verify_token)])
async def video_feed() -> Any:
    """Stream live captured video frames as MJPEG to the browser."""
    max_feed = int(os.environ.get("VIGIL_MAX_FEED_CLIENTS", "10"))
    if hub._feed_clients >= max_feed:
        raise HTTPException(status_code=429, detail="too many active video feed clients")

    async def frame_generator():
        hub._feed_clients += 1
        try:
            while True:
                if not hub.pipeline or not hub.pipeline._running:
                    break
                jpeg = hub.get_encoded_frame()
                if jpeg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                    await asyncio.sleep(0.06)
                else:
                    await asyncio.sleep(0.15)
        finally:
            hub._feed_clients = max(0, hub._feed_clients - 1)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/upload", dependencies=[Depends(_verify_token)])
async def upload_video(file: UploadFile = File(...)) -> Any:
    """Accept video file upload and return its local server path."""
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    safe_name = os.path.basename(file.filename or "upload.bin") or "upload.bin"
    clean_filename = f"{int(time.time())}_{safe_name}"
    dest_path = os.path.join(UPLOADS_DIR, clean_filename)
    max_mb = int(os.environ.get("VIGIL_MAX_UPLOAD_MB", "500"))
    max_bytes = max(max_mb, 1) * 1024 * 1024
    written = 0

    try:
        with open(dest_path, "wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"upload exceeds {max_mb} MB limit",
                    )
                f.write(chunk)
    except HTTPException:
        if os.path.exists(dest_path):
            os.remove(dest_path)
        raise
    return {"ok": True, "path": dest_path, "filename": safe_name}


@app.post("/api/stop", dependencies=[Depends(_verify_token)])
async def stop() -> Any:
    async with hub.pipeline_lock:
        if not hub.pipeline:
            return JSONResponse({"error": "nothing running"}, 400)
        await hub.pipeline.stop()
        return {"ok": True, "status": hub.pipeline.status()}


@app.get("/api/status", dependencies=[Depends(_verify_token)])
async def status() -> Any:
    if not hub.pipeline:
        return {"running": False}
    return hub.pipeline.status()


@app.get("/api/pricing")
async def get_pricing() -> Any:
    pricing_path = os.path.join(HERE, "pricing.json")
    if os.path.exists(pricing_path):
        try:
            import json
            with open(pricing_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            pass
    return {
        "gemini-4-hydrogen": {"input_per_million": 0.10, "output_per_million": 0.40},
        "gemini-2.5-flash": {"input_per_million": 0.075, "output_per_million": 0.30},
        "default": {"input_per_million": 0.10, "output_per_million": 0.40},
        "usd_to_inr": 86.0,
    }


@app.get("/api/runs", dependencies=[Depends(_verify_token)])
async def list_runs() -> Any:
    import json
    log_dir = os.path.join(HERE, "logs")
    if not os.path.isdir(log_dir):
        return {"runs": []}
    runs = []
    entries = sorted(
        (f for f in os.listdir(log_dir) if f.endswith(".json") and f != "summary.json"),
        key=lambda f: os.path.getmtime(os.path.join(log_dir, f)),
        reverse=True,
    )
    for fname in entries[:50]:
        fpath = os.path.join(log_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            rid = doc.get("run_id") or os.path.splitext(fname)[0]
            csv_path = os.path.join(log_dir, f"{rid}.csv")
            runs.append({
                "run_id": rid,
                "mtime": os.path.getmtime(fpath),
                "has_csv": os.path.exists(csv_path),
                "config": doc.get("config", {}),
                "metrics": doc.get("metrics", {}),
                "gate": doc.get("gate", {}),
                "extra": doc.get("extra", {}),
            })
        except Exception:
            continue
    return {"runs": runs}


@app.get("/api/runs/{run_id}/csv", dependencies=[Depends(_verify_token)])
async def download_run_csv(run_id: str) -> Any:
    safe_id = os.path.basename(run_id)
    if not safe_id or safe_id != run_id or ".." in safe_id:
        raise HTTPException(status_code=400, detail="invalid run_id")
    csv_path = os.path.join(HERE, "logs", f"{safe_id}.csv")
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail="run CSV not found")
    return FileResponse(csv_path, media_type="text/csv", filename=f"{safe_id}.csv")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    if not _verify_ws_token(ws):
        await ws.close(code=1008)
        return
    accepted = await hub.connect(ws)
    if not accepted:
        return
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        hub.disconnect(ws)
    except Exception:
        hub.disconnect(ws)


if os.path.isdir(STATIC):
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
