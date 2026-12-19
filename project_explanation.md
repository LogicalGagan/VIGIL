# VIGIL project explanation

VIGIL (Vision Gating with Intermittent Listening) is a streaming perception system that watches continuous video and audio feeds and sends only meaningful moments to a multimodal AI model.

Sending every video frame from a live camera to a cloud vision model burns through API quotas and money within minutes. Sending every past description back in the prompt makes each request larger than the last until the context window fills up. VIGIL avoids both problems by running cheap, non-neural filters on the incoming stream before any frame is encoded or billed, and by compressing older scene descriptions into a fixed-size summary.

## System architecture

The pipeline moves data from a media source through two stages separated by a bounded queue:

```mermaid
flowchart LR
    Src["StreamSource (video + audio threads)"] --> Feeder["Async Feeder"]
    Feeder --> AG["AudioGate (WebRTC VAD + RMS)"]
    AG --> Esc["Escalator (relaxes tau on loud speech)"]
    Feeder --> VG["VideoGate (128x128 SSIM)"]
    Esc --> VG
    VG --> Chk["Chunker (JPEG + speech window)"]
    Chk --> Q["Bounded asyncio.Queue (maxsize=10)"]
    Q --> W["Worker Pool (max_concurrency=3)"]
    W --> RL["RateLimiter + Circuit Breaker"]
    RL --> Prov["Provider (Mock / Gemini / Ollama / vLLM)"]
    Prov --> Mem["RollingMemory / AppendOnlyMemory"]
    Prov --> Out["CsvLogger + FastAPI Hub (/ws)"]
```

In `vigil/pipeline.py`, `Pipeline` wires these parts together. Capture runs in OS threads because OpenCV and `ffmpeg` subprocess reads are blocking I/O. Everything downstream runs in Python's `asyncio` event loop.

The bounded `asyncio.Queue` (default `queue_maxsize = 10` in `vigil/config.py`) connects the two halves. When the AI provider slows down or hits rate limits, the worker pool drains the queue more slowly. Once the queue hits 10 chunks, `await self.queue.put(chunk)` in `_enqueue` blocks the feeder, which stops draining the capture queues (`video_q` and `audio_q`). Capture then drops or slows frames explicitly instead of letting memory grow without limit.

## Video and audio capture

`StreamSource` in `vigil/source.py` handles four kinds of input: local video files (such as `sample/demo_clip.avi`), integer webcam indices (such as `"0"`), direct RTSP/HTTP/HLS URLs, and web page URLs such as YouTube Live streams.

Before opening a stream, `resolve_url` checks if the input is a local file, a digit, or a direct media URL. If not, it calls `yt_dlp.YoutubeDL` to extract a playable stream URL up to `target_height` (480p by default), filtering out storyboard images and audio-only formats. Because live HLS manifests expire after a few hours, `_video_loop` catches consecutive read failures, waits with linear backoff (`reconnect_backoff_s * attempts`), and calls `resolve_url` again up to `reconnect_max_attempts` (10) times.

`StreamSource.start()` launches two daemon threads:

1. `vigil-video` opens `cv2.VideoCapture` and samples frames at `capture_fps` (default 2.0 frames per second). For local files, it paces playback against the file's own frame rate multiplied by `replay_speed` so experiments are reproducible. For live network streams, it sleeps ~33 ms per read to avoid draining bursty HLS segments all at once. It also stores the latest raw frame on `self.latest_frame` for the web dashboard's MJPEG preview.
2. `vigil-audio` spawns an `ffmpeg` subprocess that decodes audio into 16-bit mono PCM at `audio_sample_rate` (16,000 Hz), reading exact chunks of `vad_frame_ms` (30 ms, which is 960 bytes).

Both threads stamp every `VideoItem` and `AudioItem` using a shared `time.monotonic()` origin (`self._t0`) so the feeder can align audio and video events.

## Edge gating and audio escalation

The gate in `vigil/gate.py` decides what to throw away using CPU-only math instead of a neural network.

### Vision gating with SSIM

`VideoGate` converts each incoming frame to grayscale and shrinks it to a `128x128` thumbnail (`ssim_size = 128`). It then computes the Structural Similarity Index (SSIM) between the new thumbnail and the last frame that was *kept* (using `skimage.metrics.structural_similarity`, or a built-in global SSIM fallback `_fallback_ssim` if `scikit-image` is missing).

Comparing against the last kept frame rather than the immediately preceding frame is deliberate: if a person walks slowly across a room, each 0.5-second step might score 0.96, but comparing against the original reference lets the difference build up until the score drops below the threshold `tau` (default `0.92`).

```python
# vigil/gate.py
def should_keep(self, frame: np.ndarray) -> tuple[bool, float]:
    """Return (keep, ssim_score). Score is 1.0 for the first frame."""
    self.stats.frames_seen += 1

    if not self.cfg.gate_enabled:
        self.stats.frames_kept += 1
        return True, 0.0

    thumb = self._thumb(frame)
    if self._last_kept is None:
        self._last_kept = thumb
        self.stats.frames_kept += 1
        return True, 1.0

    score = ssim(self._last_kept, thumb)
    self.stats.ssim_scores.append(score)
    self._history.append(score)

    # Adaptively update tau if enabled unless an escalation hold overrides it.
    if self._adaptive_active and self._tau_override is None:
        self._update_adaptive_tau()

    keep = score < self.tau
    if keep:
        self._last_kept = thumb
        self.stats.frames_kept += 1
    return keep, score
```

When `adaptive_tau` is enabled (the default), `_update_adaptive_tau` looks at the last 30 SSIM scores (`adaptive_window = 30`) and sets `tau = clip(mean - 1.5 * std, 0.80, 0.98)`. On a noisy or busy camera, the higher standard deviation lowers `tau` so jitter does not flood the model. On a quiet camera, `tau` tightens upward so real changes still trigger.

### Audio gating and cross-modal escalation

`AudioGate` wraps `webrtcvad.Vad` (with aggressiveness `2` out of `3`) and computes normalized Root Mean Square (RMS) energy in the range `0.0` to `1.0`. If `webrtcvad` is unavailable, it falls back to a simple RMS energy check (`level > 0.02`).

In `vigil/pipeline.py`, the `_feeder` loop always drains `audio_q` before `video_q`. That order lets `Escalator` (`vigil/chunker.py`) react to sound before the matching video frames are evaluated. When `escalation_enabled` is true and a frame contains speech with `rms >= 0.08` (`escalation_rms_threshold`), `Escalator.consider` overrides `video_gate.tau` to `0.98` (`escalation_tau`) for `30.0` seconds (`escalation_hold_s`):

```python
# vigil/chunker.py
def consider(self, speech: bool, rms: float, t: float | None = None) -> bool:
    if t is not None:
        self._last_t = t
    if not self.cfg.escalation_enabled:
        return False
    if not (speech and rms >= self.cfg.escalation_rms_threshold):
        return False

    was_active = self.active
    base_t = t if t is not None else time.monotonic()
    self._until = base_t + self.cfg.escalation_hold_s
    self.gate.set_tau(self.cfg.escalation_tau)
    if not was_active:
        if self.stats is not None:
            self.stats.escalations += 1
        return True
    return False
```

While escalated, `VideoGate` skips adaptive `tau` updates (`self._tau_override is not None`), so even small visual changes pass through until the hold expires and `Escalator.tick` calls `reset_tau()`.

## Chunking and backpressure

`Chunker` in `vigil/chunker.py` groups surviving frames and speech metadata into a `Chunk` dataclass before sending work to the AI worker pool.

Each kept frame is JPEG-encoded at `jpeg_quality = 70` and base64-encoded. A chunk flushes in two ways:
- Immediately when it collects `chunk_max_frames` (default `3`) frames.
- When `chunk_window_s` (default `4.0` seconds) has passed since the first frame or speech event in the current window.

Empty windows (no kept frames and `speech_ms == 0`) are discarded without calling the AI model.

```python
# vigil/pipeline.py
async def _enqueue(self, chunk) -> None:
    """Blocking put. This await IS the backpressure: while the queue is
    full the feeder stops draining capture, and capture slows in turn."""
    t0 = time.monotonic()
    await self.queue.put(chunk)
    waited = time.monotonic() - t0
    ...
    if waited > 0.5:
        self._emit({"type": "backpressure", "waited_s": round(waited, 2),
                    "queue_depth": self.queue.qsize(), "cost": "free"})
```

## Bounded working memory

To keep a stream running for hours without ballooning prompt sizes, `vigil/memory.py` provides two implementations behind `BaseMemory`:

- `AppendOnlyMemory` (used when `memory_bounded = False`) keeps every past description in a Python list and inserts all of them into every prompt. Prompt length and token cost grow linearly over time. It is used as the baseline in experiments.
- `RollingMemory` (used when `memory_bounded = True`, the default) keeps three parts: a fixed `anchor_text` at the top, a running `summary` string, and a `deque` of the most recent `memory_recent_k` (default `5`) descriptions.

When a sixth description is added to `RollingMemory`, the oldest item is evicted from `self.recent` into `self._pending`. Once `self._pending` reaches `memory_compact_every` (default `10`) items, `maybe_compact` makes one extra text-only call to the provider asking it to fold those 10 events into the running summary in under `memory_summary_words` (200) words. If that compaction call fails, the batch is put back at the front of `_pending` so nothing is lost.

```python
# vigil/memory.py
def build_prompt(self, chunk) -> str:
    parts = [self.cfg.anchor_text, ""]
    if self.summary:
        parts += ["Summary of earlier events:", self.summary, ""]
    if self.recent:
        parts.append("Most recent observations:")
        parts += [f"- {r}" for r in self.recent]
        parts.append("")
    parts.append(_now_line(chunk))
    return "\n".join(parts)
```

`_now_line(chunk)` appends the chunk's timestamp, how many milliseconds of speech were heard, whether an acoustic escalation just occurred, and a short instruction asking for a one- or two-sentence description (or four words if nothing changed).

## Model providers, rate limiting, and circuit breaker

`vigil/providers.py` defines an async `BaseProvider` interface with one main method, `describe(prompt, images) -> Completion`, returning the text along with `tokens_in`, `tokens_out`, and `latency_s`. Four providers implement it:

1. `MockProvider` runs offline with zero API cost. Instead of returning canned text, `_analyze_actual_frames` decodes the last two base64 JPEG images with OpenCV, checks average brightness, computes pixel differences and contours between them, and outputs a deterministic description of motion regions and lighting. Token counts are estimated as `len(prompt) // 4 + 258 * len(images)`.
2. `GeminiProvider` calls Google's `generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent` endpoint (default `gemini-2.5-flash`) with inline JPEG data and reads `usageMetadata` for exact token counts.
3. `OllamaProvider` posts to `{ollama_host}/api/generate` (default `qwen2.5vl:7b`) for local inference.
4. `VllmProvider` posts to `{vllm_endpoint}/chat/completions` using the OpenAI-compatible `image_url` format.

Workers in `Pipeline._process` guard every provider call with three protections:
- `RateLimiter` (`vigil/metrics.py`) enforces a sliding window of `rate_limit_calls` (12) requests per `rate_limit_window_s` (60 seconds).
- Retries run up to `max_retries` (4) times with exponential backoff (`min(2 ** attempt, 30) + 0.5` seconds on HTTP 429/503 `RateLimitError`, and `min(2 ** attempt, 10)` seconds on `ProviderError`).
- A circuit breaker tracks `_consecutive_failures`. After `circuit_breaker_threshold` (5) consecutive failed chunks, `_circuit_open` trips for `circuit_breaker_cooldown_s` (30 seconds), failing fast and emitting a `degraded` event until the cooldown ends.

Separately from `vigil/providers.py`, the `models/` directory contains a synchronous `BaseModelAdapter` hierarchy (`models/adapters/base_adapter.py`, `gemini_adapter.py`, `qwen_adapter.py`, `moondream_adapter.py`), model cards under `models/llms/`, `models/configs/models_registry.yaml`, and `models/configs/inference_params.json`. Those adapters are tested in `tests/test_server_and_providers.py` but are not wired into `Pipeline`.

## Web server and live dashboard

`server.py` wraps `Pipeline` in a FastAPI application with a global `Hub` that fans events out to browser clients.

Key endpoints:
- `POST /api/start` and `POST /api/stop` control the active pipeline, validating stream URLs (allowing `http`, `https`, `rtsp`, `rtsps`, webcam digits, or local paths restricted to `uploads/` and `sample/`).
- `GET /api/feed` streams `multipart/x-mixed-replace` MJPEG frames from `source.latest_frame`, caching each encoded JPEG by frame object `id()` so multiple browser clients do not re-encode the same frame.
- `POST /api/upload` saves uploaded video files into `uploads/` in 1 MB chunks up to `VIGIL_MAX_UPLOAD_MB` (500 MB default), with a startup TTL cleanup controlled by `VIGIL_UPLOAD_TTL_HOURS`.
- `WS /ws` pushes live pipeline events (`frame`, `frame_kept`, `gate_drop_run`, `audio_speech`, `audio_silence`, `escalation`, `chunk_queued`, `backpressure`, `description`, `memory_compacted`, `degraded`, `error`) to connected browsers, replaying the last 40 non-frame events on connect.
- `GET /api/runs` and `GET /api/runs/{run_id}/csv` list and download saved run manifests and CSV logs from `logs/`.
- `GET /api/pricing` reads `pricing.json` for USD and INR cost estimation.
- `GET /healthz` checks `ffmpeg` and `yt_dlp` availability; `GET /metrics` outputs Prometheus text counters.

Optional bearer-token authentication is enforced via `VIGIL_API_TOKEN`, and CORS origins are configurable via `VIGIL_CORS_ORIGINS`.

The frontend (`static/index.html`, `static/app.js`, `static/styles.css`) is a single-page dashboard with four views:
1. Live Monitor: MJPEG video player with snapshot/fullscreen/captions, kept-frame filmstrip, scene description navigator, synchronized HiDPI canvases for SSIM and Audio RMS waveforms, and a filterable Perception Feed with JSON/CSV export and free-vs-billed event counters.
2. Cost & Telemetry: metric cards (frames kept/dropped, token burn, USD/INR cost, p50/p95 latency, queue depth, memory compactions) and live burn-rate and health charts.
3. Run History: table of past runs from `logs/` with CSV download links.
4. Models & Config: controls for `tau`, provider, API key, audio capture, adaptive gating, escalation, vision gating, bounded memory, thumbnail emission, and run ID.

## Configuration, logging, and benchmarking

`Config` in `vigil/config.py` holds all tunable parameters and supports environment variable overrides via `Config.from_env()` (such as `VIGIL_PROVIDER`, `GEMINI_API_KEY`, `VIGIL_TAU`, `VIGIL_FPS`). `to_dict()` redacts API keys before writing manifests.

During a run, `CsvLogger` (`vigil/metrics.py`) buffers rows by `chunk_index` and flushes them in order to `{log_dir}/{run_id}.csv` as each chunk finishes, so a crash mid-run does not lose earlier rows. When `Pipeline.stop()` runs, `write_manifest` saves `{log_dir}/{run_id}.json` with the full config, `RunMetrics` snapshot, and `GateStats` snapshot.

For evaluation, `experiments/run_experiment.py` and `benchmark.py` run four standard conditions over a video:
- `A`: no gate, append-only memory (baseline)
- `B`: SSIM + VAD gate, append-only memory
- `C`: SSIM + VAD gate, bounded memory (default production setup)
- `D`: full gate + bounded memory + audio escalation

`experiments/run_experiment.py` also runs `tau` sweeps (`0.80` to `0.99`), and `experiments/analyze.py` plots cumulative token growth, recall-vs-cost curves, and audio-cued recall against an `annotations.csv` ground-truth file. `verify.py` provides an offline acceptance suite using `MockProvider` and synthesized audio-visual clips to test all three core objectives.
