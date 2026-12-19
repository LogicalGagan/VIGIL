# VIGIL production readiness and incompleteness report

This report lists what is missing, disconnected, or unsuitable for production deployment in the current VIGIL codebase, based on the source files in the repository.

## Single-stream and single-tenant server design

`Hub` in `server.py` stores a single global `self.pipeline` instance. Calling `POST /api/start` stops any currently running pipeline before starting the new one. The server cannot monitor multiple cameras concurrently, isolate streams per user, or scale horizontally behind a load balancer because all stream state, WebSocket subscribers, and MJPEG frame caches live in one process's memory.

In `static/index.html`, the 2x2 camera grid (`#cameraGrid`) reflects this limitation. Only one tile represents a live stream, and the other three tiles are preset buttons that stop the current stream and restart the single backend pipeline on a different URL.

## Disconnected model adapters and registry configs

The repository contains two parallel model abstraction layers:

- `vigil/providers.py` defines the async `BaseProvider` classes (`MockProvider`, `OllamaProvider`, `GeminiProvider`, `VllmProvider`) that `Pipeline` actually runs.
- `models/adapters/` defines synchronous `BaseModelAdapter` classes (`GeminiAdapter`, `QwenVLAdapter`, `MoondreamAdapter`) that return `PerceptionResult`.

Nothing in `vigil/` or `server.py` imports `models/adapters/`, `models/configs/models_registry.yaml`, or `models/configs/inference_params.json`. Because those files are disconnected from runtime execution:

- The `fallback_tier` chains declared in `models/configs/models_registry.yaml` (such as falling back from `gemini_2_5_flash` to `edge_embedded`) do not run when a provider fails.
- The inference profiles in `models/configs/inference_params.json` (`realtime_surveillance`, `forensic_deep_investigation`, `edge_power_saver`) have no effect on `GeminiProvider`, `OllamaProvider`, or `VllmProvider`, which use hardcoded generation settings (for example, `temperature: 0.2` and `maxOutputTokens: 200` in `GeminiProvider`).
- `BaseModelAdapter.analyze_frame` accepts only a single `frame_bytes: bytes` argument, whereas `Chunker` sends up to `chunk_max_frames` (3) images per request.

## Authentication, authorization, and network security

`server.py` relies on optional environment variables that are permissive by default:

- `VIGIL_API_TOKEN` is unset by default, leaving `/api/start`, `/api/stop`, `/api/upload`, `/api/runs`, `/metrics`, and `/ws` open without authentication.
- `VIGIL_CORS_ORIGINS` defaults to `*`.
- `GET /api/pricing` and `GET /healthz` have no authentication dependency.
- `static/app.js` sends `VIGIL_API_TOKEN` as a `?token=...` query parameter on `GET /api/feed` and `WS /ws`, which exposes bearer tokens in server and reverse-proxy access logs.
- `StartRequest` accepts a raw `api_key` field in JSON so browsers can supply a Gemini key, rather than managing credentials server-side per user or tenant.
- There is no HTTP rate limiting on `/api/start`, `/api/upload`, or `/api/feed` beyond connection-count caps (`VIGIL_MAX_WS_CLIENTS = 50`, `VIGIL_MAX_FEED_CLIENTS = 10`).

## Upload handling, log retention, and persistence

File and data lifecycle management in `server.py` and `vigil/metrics.py` assumes a local persistent disk and manual cleanup:

- `_cleanup_old_uploads()` in `server.py` runs only once at server startup inside `_lifespan`. A long-running server will accumulate uploaded files in `uploads/` without bound until restarted.
- `POST /api/upload` checks `VIGIL_MAX_UPLOAD_MB` (500 MB) and sanitizes the filename with `os.path.basename`, but does not validate MIME types, file extensions, or media headers before writing to disk.
- `logs/` has no rotation, size cap, or automatic pruning. `GET /api/runs` only lists the 50 newest `.json` manifests, leaving older CSV and JSON files on disk indefinitely.
- `CsvLogger` and `write_manifest` write only to the local filesystem (`logs/`). On ephemeral container platforms (such as the starter web service defined in `render.yaml`), run history and uploaded videos are lost on every redeploy or container restart.

## Pipeline resilience and concurrency bugs

Several edge cases in `vigil/source.py`, `vigil/pipeline.py`, and `vigil/metrics.py` affect unattended overnight operation:

- In `StreamSource._audio_loop` (`vigil/source.py`), `ffmpeg` restarts using the cached `self._resolved` URL. If an HLS manifest expires while `_video_loop` has not yet failed or is mid-backoff, `_audio_loop` does not trigger `resolve_url()` on its own. If `_video_loop` exhausts `reconnect_max_attempts` (10), it sets `self.ended` and terminates the pipeline permanently.
- `Pipeline` has no supervisor or auto-recovery if `_feeder` crashes with an unexpected exception; `_feeder` logs the traceback and exits, leaving `self._running` as `True` while no new chunks are produced.
- In `Pipeline._process`, the circuit breaker state (`_consecutive_failures`, `_circuit_open`, `_circuit_open_until`) is shared across `max_concurrency` (3) worker tasks without a lock. When `_circuit_open` is active, workers continue pulling chunks from `self.queue` and dropping them with `"circuit_open"` errors instead of pausing queue consumption or running a single half-open probe.
- `RateLimiter.acquire()` in `vigil/metrics.py` calls `await asyncio.sleep(sleep_for)` while holding `self._lock`. One waiting worker blocks other workers from checking or acquiring slots cleanly, and the sleep duration is added while the lock stays held.
- `Config.provider` defaults to `"mock"`, and `VIGIL_ALLOW_MOCK` defaults to `"true"`. Production deployments must explicitly override both (as `render.yaml` does, though `Dockerfile` does not).

## Configuration, dependencies, and deployment

- `requirements.txt` specifies `opencv-python>=4.9` rather than `opencv-python-headless`, forcing `Dockerfile` to install `libgl1` and `libglib2.0-0` for unused GUI libraries.
- `requirements.txt` uses open `>=` version constraints without a lockfile, so repeated builds are not pinned to exact package versions.
- `Dockerfile` runs a single `uvicorn` process (`uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}`), and `Hub` cannot coordinate state across multiple worker processes.
- `StartRequest` in `server.py` exposes only 11 fields (`url`, `tau`, `adaptive`, `escalation`, `provider`, `bounded`, `audio`, `gate`, `run_id`, `api_key`, `emit_thumbnails`). Core tuning parameters such as `capture_fps`, `chunk_window_s`, `chunk_max_frames`, `rate_limit_calls`, `max_concurrency`, `memory_recent_k`, and `gemini_model` can only be changed via environment variables or code.
- `pricing.json` hardcodes rates for three Gemini models (`gemini-2.5-flash`, `gemini-1.5-flash`, `gemini-1.5-pro`) and a static `usd_to_inr` value of `86.0`, with no pricing entries for local GPU or Ollama/vLLM deployments.

## Observability and test coverage

- `GET /metrics` in `server.py` exports 8 counters and gauges (`vigil_pipeline_running`, `vigil_frames_seen_total`, `vigil_frames_kept_total`, `vigil_frames_dropped_total`, `vigil_tokens_total`, `vigil_queue_depth`, `vigil_reconnects_total`, `vigil_ws_clients`). It omits provider error counts, HTTP 429 rate-limit counts, latency quantiles, escalation counts, and memory compaction metrics.
- The 60 tests in `tests/` (verified passing under `.venv/bin/pytest`) use `MockProvider` and mocked `httpx` responses. There are no automated integration tests covering live `yt-dlp` manifest expiry and re-resolution, long-running `ffmpeg` audio drift, or multi-client WebSocket load.
