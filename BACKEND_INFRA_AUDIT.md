# Backend and infrastructure audit

This audit covers the `vigil/` pipeline, `server.py`, `models/`, test coverage, and deployment configuration in VIGIL, updated after implementing the remediation steps.

## Complete features

### Stream capture and resolution

`vigil/source.py` handles local files, integer webcam indices, direct media URLs (`rtsp://`, `.m3u8`, `.mp4`, `.mkv`, `.ts`, `.flv`, `.webm`), and web page URLs. For page URLs, `resolve_url()` invokes `yt-dlp`, detects `node` or `deno` for YouTube signature decryption, tries multiple `player_client` profiles (`android`, `ios`, `web`), falls back to unrestricted format selection if needed, and filters out storyboard and image formats (`.mhtml`, `.jpg`, `.jpeg`, `.png`, `.webp`).

`StreamSource` reads video through `cv2.VideoCapture` and audio through an `ffmpeg` subprocess (16-bit mono PCM at 16 kHz) in separate daemon threads. Both stamp items against a shared `time.monotonic()` origin (`_t0`) and push into bounded `queue.Queue` buffers (`video_q` maxsize 120, `audio_q` maxsize 400). Local files replay at `cfg.replay_speed` using stream timestamps rather than wall-clock arrival.

When a live video stream fails three consecutive reads, `_video_loop()` re-runs `resolve_url()` and reopens capture with linear backoff (`reconnect_backoff_s * attempts`) up to `reconnect_max_attempts` (default 10). `_audio_loop()` restarts `ffmpeg` against the updated `_resolved` URL with bounded backoff when a live stream exits before shutdown.

### Deterministic edge gating

`VideoGate` in `vigil/gate.py` downsamples frames to 128x128 grayscale thumbnails and computes SSIM against the last kept frame (`_last_kept`), so gradual scene drift accumulates until it crosses `tau`. It uses `skimage.metrics.structural_similarity` when available and falls back to a pure-NumPy `_fallback_ssim()` implementation. Online adaptive thresholding (`adaptive_tau = True` by default) adjusts `tau` over a sliding window of 30 SSIM scores using `clip(mu - k * sigma, 0.80, 0.98)`, and pauses updates while an active `_tau_override` from `Escalator` is held.

`AudioGate` wraps `webrtcvad` for 10, 20, or 30 ms PCM frames and computes normalized RMS energy. When `webrtcvad` is disabled or unavailable, it falls back to an RMS threshold (`level > 0.02`, or `> 0.01` on a VAD call error).

### Chunking and cross-modal escalation

`Chunker` in `vigil/chunker.py` encodes kept frames as base64 JPEGs (`jpeg_quality = 70`) and bundles them with contemporaneous `speech_ms` and `peak_rms` into `Chunk` objects. A chunk flushes when it reaches `chunk_max_frames` (3) or when `chunk_window_s` (4.0s) elapses.

`Escalator` monitors audio frames and, when `escalation_enabled` is true and a voiced frame reaches `escalation_rms_threshold` (0.08), sets `VideoGate.tau` to `escalation_tau` (0.98) for `escalation_hold_s` (30.0s).

### Working memory

`vigil/memory.py` provides two implementations behind `BaseMemory`:
- `RollingMemory` keeps a fixed `anchor_text`, a recursive `summary`, and the last `memory_recent_k` (5) descriptions. Every `memory_compact_every` (10) evictions, `maybe_compact()` acquires `RateLimiter`, asks the provider to fold pending evicted descriptions into `summary`, returns `tokens_in` and `tokens_out` for `RunMetrics` and `_tokens_cum`, and restores the pending batch if compaction fails.
- `AppendOnlyMemory` retains every description for baseline comparisons.

In `vigil/pipeline.py`, `self._memory_lock` serializes `build_prompt()`, `append()`, and `maybe_compact()` across concurrent workers.

### Concurrency, backpressure, rate limiting, and circuit breaker

`Pipeline` in `vigil/pipeline.py` connects `_feeder()` and `max_concurrency` (3) `_worker()` tasks through `asyncio.Queue(maxsize=10)`. `_feeder()` drains `audio_q` before `video_q` so acoustic escalation applies to subsequent video frames, emits collapsed `gate_drop_run`, `audio_speech`, and `audio_silence` events, and calls `await self.queue.put(chunk)`. Blocking on a full queue slows `_feeder()`, which lets `StreamSource` queues fill and applies backpressure to capture.

Workers acquire a slot from `RateLimiter` (a sliding-window `asyncio.Lock` limiter in `vigil/metrics.py`, defaulting to 12 calls per 60s) and retry failed calls up to `max_retries` (4) with exponential backoff on `RateLimitError` (HTTP 429/503) and `ProviderError`. After `circuit_breaker_threshold` (5) consecutive failed chunks, `Pipeline` opens a cooldown circuit (`circuit_breaker_cooldown_s = 30.0`), emits a `degraded` event, and logs subsequent chunks as `circuit_open` without burning retries until the cooldown expires.

### Runtime providers, adapters, and instrumentation

`vigil/providers.py` implements `MockProvider` (which runs OpenCV motion, contour, and brightness analysis on decoded frames before falling back to canned phrases), `OllamaProvider` (`/api/generate`), and `GeminiProvider` (`v1beta/models/{model}:generateContent` using `inlineData`/`mimeType`).

`models/adapters/` implements live `httpx.Client` calls in `GeminiAdapter` (Gemini REST `generateContent`), `QwenVLAdapter` (OpenAI-compatible vLLM `/v1/chat/completions` with `data:image/jpeg;base64,...` `image_url` and `/models` health check), and `MoondreamAdapter` (Ollama `/api/generate` and `/api/tags` health check). `llama_3_2_vision_11b` is registered in `models/configs/models_registry.yaml`.

`CsvLogger` in `vigil/metrics.py` buffers out-of-order chunk completions by `chunk_index`, writes rows sequentially, and flushes to disk on each write; `_worker()` also logs failed chunks if an unexpected exception occurs so `CsvLogger` does not stall. `GateStats.ssim_scores` and `RunMetrics.latencies` are bounded to `deque(maxlen=3600)` for long-running memory stability. `write_manifest()` writes a JSON summary of config, metrics, and gate statistics when a run stops.

### Web server and packaging

`server.py` uses FastAPI `lifespan` startup, configurable CORS (`VIGIL_CORS_ORIGINS`, disabling `allow_credentials` when `*`), `POST /api/start`, `POST /api/stop`, `GET /api/status`, `GET /api/feed` (MJPEG stream from `source.latest_frame`), `POST /api/upload` (sanitizing filenames with `os.path.basename()` and streaming in 1 MB chunks up to `VIGIL_MAX_UPLOAD_MB`, returning HTTP 413 if exceeded), and `WS /ws` via `Hub`.

`requirements.txt` includes `python-multipart>=0.0.9` and `pytest>=8.0`. Stray `=*` artifact files in the repository root have been removed.

## Incomplete features

### Pipeline integration with `models/adapters/`

`models/adapters/` now executes real HTTP calls, but `vigil/pipeline.py` and `vigil/providers.py` still use the async `BaseProvider` implementations (`MockProvider`, `OllamaProvider`, `GeminiProvider`) rather than routing `make_provider()` through `models/configs/models_registry.yaml`.

### Non-speech acoustic escalation

`Escalator.consider()` checks `if not (speech and rms >= self.cfg.escalation_rms_threshold): return False`. Loud non-speech events such as alarms, impacts, or breaking glass do not trigger visual escalation.

### Per-chunk cost logging

`pricing.json` is parsed only by `benchmark.py`. `vigil/metrics.py` records token counts (`tokens_in`, `tokens_out`, `tokens_cum`) in `CSV_FIELDS` and `RunMetrics`, without computing or logging `cost_usd` or `cost_inr` during live runs.

### Stream reconnect verification

`StreamSource` includes manifest re-resolution and `ffmpeg` restart logic, but no automated test in `tests/` exercises mid-stream read failures or manifest expiry. `tests/test_vigil.py` only tests `resolve_url()` passthrough behavior on local paths, numeric indices, and direct stream extensions.

### Semantic recall and annotator agreement

`compute_recall()` in `experiments/analyze.py` checks only whether a description timestamp falls within 10 seconds of an annotated interval, not whether the description matches the event. `benchmark.py` includes `evaluate_semantic_match()`, which uses simple word overlap when running with `MockProvider`. No script in the repository computes inter-annotator agreement across two annotation files.

### Kept-frame thumbnail strip

Neither `Pipeline` events nor `server.py` expose a rolling strip of kept-frame thumbnails for the dashboard.

## Remaining areas for improvement

- Single-pipeline server state: `Hub` in `server.py` stores a single `pipeline` instance, so any `POST /api/start` stops whatever run is active for all connected clients.
- Plaintext API keys in request bodies: `StartRequest` accepts `api_key` in JSON over `POST /api/start`, which makes server-side environment configuration preferable for shared deployments.
- Heavy Docker image: `Dockerfile` installs `opencv-python` instead of `opencv-python-headless` and keeps `build-essential`, `gcc`, `g++`, `make`, and `python3-dev` in the final runtime image rather than using a multi-stage build.
