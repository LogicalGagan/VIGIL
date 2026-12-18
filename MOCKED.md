# Mocked features and production readiness

The codebase has been hardened for production deployment while keeping local zero-config testing and demos working. This document reflects the current state of `server.py`, `vigil/`, `models/`, `static/`, `Dockerfile`, and `render.yaml`.

## Remaining local-dev, fallback, and reference items

### `MockProvider` in `vigil/providers.py`
`MockProvider` (`provider="mock"`) remains available for offline tests, local OpenCV computer-vision analysis, and zero-cost demos. Its random `_PHRASES` fallback was removed; when no frames decode, it returns `"No decodable video frames in chunk."`. Setting `VIGIL_ALLOW_MOCK=false` (enabled in `render.yaml`) disables `mock` in production deployments, and the UI displays a `MOCK CV` badge (`#mockBadge`) whenever `mock` is selected or active.

### Offline fixtures, benchmarks, and reference specs
- `sample/demo_clip.avi` and `sample/annotations.csv` are local test and demo fixtures.
- `benchmark.py` still defaults to `--provider mock` and uses heuristic word-overlap scoring when running with `MockProvider`.
- `models/adapters/` (`GeminiAdapter`, `QwenVLAdapter`, `MoondreamAdapter`) executes live `httpx.Client` HTTP requests, while `vigil/pipeline.py` routes inference through the async `BaseProvider` classes in `vigil/providers.py` (`MockProvider`, `OllamaProvider`, `GeminiProvider`, `VllmProvider`).
- `models/benchmarks/vlm_comparison.md` and `models/benchmarks/sample_outputs.json` remain static reference specifications.

### Fallback paths in core modules
- `_fallback_ssim` in `vigil/gate.py` computes global image statistics when `scikit-image` is absent.
- `AudioGate` in `vigil/gate.py` falls back to an RMS energy threshold (`level > 0.02`) when `webrtcvad` is disabled or unavailable.
- `AppendOnlyMemory` in `vigil/memory.py` (selected when `memory_bounded=False`) retains all past descriptions without compaction as an experimental baseline.

## Applied production readiness changes

### Security, auth, and input validation in `server.py`
- Optional bearer-token authentication (`VIGIL_API_TOKEN`) protects `/api/start`, `/api/stop`, `/api/upload`, `/api/status`, `/api/feed`, `/api/runs`, `/api/runs/{run_id}/csv`, `/metrics`, and `/ws`. The UI supports entering this token in the Backend Settings modal (`#apiTokenInput`).
- `CORSMiddleware` reads `VIGIL_CORS_ORIGINS` and disables `allow_credentials` when set to `*`.
- `_validate_source_url()` restricts URLs to `http://`, `https://`, `rtsp://`, and `rtsps://`, confines local file paths to `uploads/` or `sample/`, and gates webcam indices behind `VIGIL_ALLOW_WEBCAM`.
- `POST /api/upload` sanitizes filenames with `os.path.basename()`, streams uploads in 1 MB chunks, enforces `VIGIL_MAX_UPLOAD_MB` (returning HTTP 413 on overflow), and cleans up files older than `VIGIL_UPLOAD_TTL_HOURS` on startup.

### Lifecycle, concurrency, and streaming
- `_lifespan` stops any active `hub.pipeline` on server shutdown, and `hub.pipeline_lock` serializes `/api/start` and `/api/stop`.
- `Hub.get_encoded_frame()` encodes each captured frame once per unique frame object for `/api/feed`, pauses at 250 ms when idle, and caps concurrent `/api/feed` (`VIGIL_MAX_FEED_CLIENTS`) and `/ws` (`VIGIL_MAX_WS_CLIENTS`) clients.
- `vigil/pipeline.py` includes a circuit breaker (`circuit_breaker_threshold = 5`, `circuit_breaker_cooldown_s = 30.0`), and `vigil/gate.py` and `vigil/metrics.py` bound `ssim_scores` and `latencies` to `deque(maxlen=3600)`.

### Providers, UI, observability, and containers
- `VllmProvider` in `vigil/providers.py` adds async OpenAI-compatible vLLM support (`provider="vllm"`).
- `static/index.html`, `static/styles.css`, and `static/app.js` provide a multi-view dashboard (`Live Monitor`, `Cost & Telemetry`, `Run History`, `Models & Config`) backed by `/api/pricing`, `/api/runs`, and `/api/runs/{run_id}/csv`.
- `GET /healthz` reports `ffmpeg` and `yt_dlp` readiness, and `GET /metrics` exposes Prometheus counters.
- `Dockerfile` uses a multi-stage build and runs as a non-root `vigil` user without build toolchains in the runtime image.
- `render.yaml` defaults to `VIGIL_PROVIDER: gemini`, `VIGIL_ALLOW_MOCK: "false"`, `VIGIL_ALLOW_WEBCAM: "false"`, and `/healthz`.

## Remaining architectural notes

- Single global pipeline: `Hub` in `server.py` still holds one `pipeline` instance at a time, so the 2x2 `#cameraGrid` in the UI switches between streams sequentially rather than running multiple concurrent pipelines.
- Browser-supplied keys: `StartRequest` still accepts an optional `api_key` field for single-user convenience; shared deployments should rely on server-side `GEMINI_API_KEY` environment secrets.
