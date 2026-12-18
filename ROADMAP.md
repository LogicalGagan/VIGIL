# Roadmap: what is done, what is not, and how to continue

## State of the code

Implemented and covered by offline tests (`tests/test_vigil.py` with 24 tests, `tests/test_events.py` with 2 tests, and `verify.py` with 16 acceptance checks):

- Capture from YouTube Live/VOD (via `yt-dlp` with Node/Deno JS runtime detection and format fallback), HLS, RTSP, local file, and webcam index, with manifest re-resolution on read failures
- Real-time-paced file replay (`replay_speed` configurable) so runs are reproducible and comparable
- SSIM video gate (`vigil/gate.py`) with optional online adaptive thresholding (`adaptive_tau`, bounded `[0.80, 0.98]`), plus WebRTC VAD audio gate and full counters
- Chunking, JPEG encoding, and cross-modal audio RMS escalation (`vigil/chunker.py`)
- Bounded rolling memory (`RollingMemory`) with recursive summarization, plus `AppendOnlyMemory` baseline (`vigil/memory.py`)
- Three runtime providers behind `BaseProvider` (`MockProvider` with OpenCV frame motion analysis, `OllamaProvider`, and `GeminiProvider`) with retries and HTTP 429/503 backoff (`vigil/providers.py`)
- Bounded `asyncio.Queue`, worker pool, sliding-window rate limiter, and backpressure (`vigil/pipeline.py`)
- Per-chunk CSV logging and per-run JSON manifests (`vigil/metrics.py`)
- FastAPI server (`server.py`) with WebSocket event streaming, CORS, live MJPEG `/api/feed`, local `/api/upload`, and interactive dashboard (`static/index.html`) featuring a live rolling SSIM chart and configurable remote backend URL
- Experiment runner (`experiments/run_experiment.py`), analysis/figure generator (`experiments/analyze.py`), full benchmark suite (`benchmark.py`), and `pricing.json`
- Deployment configs (`Dockerfile`, `render.yaml`, `netlify.toml`) and a reference model showcase (`models/`)

Verified end-to-end on the synthetic 60-second `sample/demo_clip.avi` with `MockProvider`: retention falls from 100% to 30%, tokens fall roughly 4.5x (50,570 to 11,141), and the `tau` sweep shows temporal recall dropping at `tau = 0.80` while holding at `tau >= 0.92`. These numbers come from a toy clip and `MockProvider`; they validate the mechanics rather than real-world VLM accuracy.

## Not done, in priority order

### 1. Record and annotate real footage

This gates every scientific claim. Record roughly six hours of a real fixed scene and create `annotations.csv` with `start_s,end_s,label`. Have someone who did not record the footage do the annotating, and include `audio` in the label of acoustically cued events.

### 2. Semantic recall scoring

`compute_recall()` in `experiments/analyze.py` currently checks only whether some description landed in the event's time window. It does not check whether the description is accurate. `benchmark.py` includes a `Semantic Recall` column, which reports `0.0%` under `MockProvider`. Needs an LLM judge (preferably a separate model from the pipeline provider) or manual scoring on a sample, with a cached `logs/judge_cache.json` and a `--no-judge` flag.

### 3. Second annotator agreement

The methodology calls for inter-annotator agreement on a 10% sample, and nothing in the repo computes it yet. Add `experiments/agreement.py` to match two annotation CSVs by temporal overlap (e.g., IoU > 0.5), compute Cohen's kappa and a confusion count, and print disagreements for manual resolution.

### 4. Non-speech escalation trigger

Escalation currently fires only when WebRTC VAD detects speech and RMS exceeds `escalation_rms_threshold`. That misses non-speech anomalies such as glass breaking or alarms. Extend `Escalator` in `vigil/chunker.py` with a spectral flux trigger computed on PCM frames via NumPy FFT, independent of VAD, controlled by `escalation_flux_threshold` in `Config`. Log which trigger fired in the CSV and test against a tone burst, white-noise burst, and silence.

### 5. Per-chunk cost in CSV and shared pricing module

`pricing.json` and USD/INR cost calculation exist in `benchmark.py`, and `report/benchmark.md` reports both currencies. However, `vigil/metrics.py` does not write `cost_usd` or `cost_inr` per chunk during live runs. Extract a shared `vigil/pricing.py` loader for `pricing.json` and add `cost_inr` to `CSV_FIELDS` and `experiments/analyze.py`.

### 6. Reconnect test against an expiring manifest

The reconnect path in `vigil/source.py` is written but only exercised when a file ends. Prove it on a multi-hour live stream and add `tests/test_reconnect.py` using a fake source that fails reads after N frames, succeeds after re-resolution, increments `reconnects`, and keeps stream timestamps monotonic.

### 7. Dashboard kept-frame thumbnail strip

The live rolling SSIM sparkline with the active `tau` line is now implemented in `static/index.html`, alongside the live MJPEG `/api/feed`. What remains from the original UI plan is a strip of the last six kept frames as thumbnails (gated behind a `cfg.emit_thumbnails` flag so measurement runs stay lightweight).

### 8. Graceful degradation when the provider fails

Currently a failed chunk is logged and dropped. Add a circuit breaker to `vigil/pipeline.py`: after K consecutive provider failures, pause dispatching for a cool-off period, emit a `degraded` event, and keep gating and logging so long runs survive provider outages instead of stalling or losing telemetry.

### 9. Wire or unify `models/adapters/` with `vigil/providers.py`

`models/adapters/` defines `BaseModelAdapter` and showcase stubs (`GeminiAdapter`, `QwenVLAdapter`, `MoondreamAdapter`), while `vigil/pipeline.py` uses `vigil/providers.py`. Either wire real implementations of `BaseModelAdapter` into `make_provider()` or document `models/adapters/` strictly as design specs. Also register `llama3.2_vision_11b` in `models/configs/models_registry.yaml`.

### 10. Multi-camera support

Out of scope for the initial paper and listed for future work. One `Pipeline` per URL sharing a single `RateLimiter` is the natural shape.

## Development notes

Things that will break if changed carelessly:

- `cv2.VideoCapture` blocks and must stay in a thread; never call it from the asyncio event loop.
- `ffmpeg`'s stdout must be drained continuously or `ffmpeg` freezes on a full pipe.
- `webrtcvad` accepts only 10, 20, or 30 ms frames at 8, 16, 32, or 48 kHz; any other length raises.
- Frame dimensions passed to `cv2.VideoWriter` must match its constructor exactly, or writes fail silently.
- `await queue.put()` in `_enqueue` is load-bearing; replacing it with `put_nowait` removes backpressure and breaks Objective 2.

## Paper positioning

Target a workshop or IEEE systems venue rather than a main-track vision venue. State the three contributions plainly:

1. Characterization of the recall-versus-cost tradeoff for zero-compute edge gating under black-box multimodal APIs.
2. A cross-modal escalation rule recovering recall on acoustically cued events at bounded additional token cost.
3. An open pipeline reporting cost in provider-billable units rather than GPU memory.

State limitations directly in the paper: single scene type, single primary provider, single annotator pair, and SSIM sensitivity to lighting shifts and autofocus.
