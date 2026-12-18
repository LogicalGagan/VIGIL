# VIGIL project status, recent changes, and extension guide

This document summarizes the implementation state of VIGIL from the current codebase, separates working runtime features from reference stubs and synthetic benchmarks, and outlines improvements and feature extensions.

## Current state of the project

VIGIL's core streaming pipeline (`vigil/`) and FastAPI dashboard (`server.py`, `static/index.html`) run end to end. Video and audio capture, deterministic gating, bounded queuing with backpressure, rolling memory compaction, and three runtime providers (`MockProvider`, `OllamaProvider`, `GeminiProvider` in [vigil/providers.py](vigil/providers.py)) are all implemented.

The empirical numbers in [report/benchmark.md](report/benchmark.md) and [README_FINAL.md](README_FINAL.md) come from running `MockProvider` (`mock-v1`) on the 60-second synthetic clip [sample/demo_clip.avi](sample/demo_clip.avi) with 4 annotations in [sample/annotations.csv](sample/annotations.csv). Real-world multi-hour footage, second-annotator agreement, and live VLM semantic recall measurements have not been recorded yet.

### What works today

- Ingestion and reconnection ([vigil/source.py](vigil/source.py)): reads local files (with configurable `replay_speed`), webcam indices, RTSP/HLS streams, and YouTube Live/VOD URLs via `yt-dlp`, re-resolving expiring manifests when reads fail.
- Zero-GPU edge gating ([vigil/gate.py](vigil/gate.py)): computes SSIM on 128x128 grayscale thumbnails (`VideoGate`) and filters 16 kHz PCM audio with WebRTC VAD (`AudioGate`).
- Chunking and cross-modal escalation ([vigil/chunker.py](vigil/chunker.py)): bundles up to `chunk_max_frames` (default 3) and contemporaneous speech into `Chunk` objects, and relaxes `VideoGate.tau` to `escalation_tau` (`0.98`) for `escalation_hold_s` (`30.0`s) when voiced audio exceeds `escalation_rms_threshold` (`0.08`).
- Bounded memory ([vigil/memory.py](vigil/memory.py)): `RollingMemory` keeps an anchor prompt, the last `memory_recent_k` (default 5) descriptions, and triggers a summary compaction call every `memory_compact_every` (default 10) evictions. `AppendOnlyMemory` provides the unbounded baseline.
- Backpressure and rate limiting ([vigil/pipeline.py](vigil/pipeline.py), [vigil/metrics.py](vigil/metrics.py)): uses a bounded `asyncio.Queue(maxsize=10)` with `await queue.put()` so capture slows when workers fall behind, paired with a sliding-window `RateLimiter` and HTTP 429/503 exponential backoff.
- Observability and benchmarks ([verify.py](verify.py), [benchmark.py](benchmark.py), [experiments/](experiments/)): logs per-chunk CSVs and per-run JSON manifests, provides a 16-check offline acceptance harness (`verify.py`), and includes 26 standalone tests across [tests/test_vigil.py](tests/test_vigil.py) (24 tests) and [tests/test_events.py](tests/test_events.py) (2 tests).

## What is new

Several additions in the repository go beyond the original baseline:

- Online adaptive SSIM thresholding (`adaptive_tau`) is enabled by default in [vigil/config.py](vigil/config.py) (`adaptive_tau = True`, `adaptive_k = 1.5`, `adaptive_window = 30`, clipped to `[0.80, 0.98]`). `VideoGate._update_adaptive_tau()` adjusts `tau` dynamically from recent SSIM mean and standard deviation (`mu - k * sigma`).
- YouTube Live `yt-dlp` resolution in `resolve_url()` ([vigil/source.py](vigil/source.py)) now detects `node` or `deno` JS runtimes, tries multiple YouTube `player_client` profiles (`android`, `ios`, `web`), falls back to unrestricted format selection, and filters out storyboard/image formats (`.mhtml`, `.jpg`, `.png`, `.webp`).
- `MockProvider._analyze_actual_frames()` in [vigil/providers.py](vigil/providers.py) decodes the last two frames when real images are passed, computing frame differencing, contour counts, region labels, and mean brightness before falling back to canned phrases.
- The dashboard ([server.py](server.py), [static/index.html](static/index.html)) now includes CORS middleware, `/api/feed` (MJPEG live video stream), `/api/upload` (local video upload to `uploads/`), a rolling HTML5 canvas SSIM sparkline with the active `tau` line, an adaptive `tau` toggle, an optional `api_key` field on `POST /api/start`, and `localStorage`-backed remote backend URL support for [netlify.toml](netlify.toml), [render.yaml](render.yaml), and [Dockerfile](Dockerfile).
- Reference model cards, `models_registry.yaml`, `inference_params.json`, `vlm_comparison.md`, and [pricing.json](pricing.json) (USD and INR conversion at `usd_to_inr: 86.0`) were added under [models/](models/).

## What is not done or only stubbed

- [models/adapters/](models/adapters/) contains showcase stubs (`GeminiAdapter`, `QwenVLAdapter`, `MoondreamAdapter`) that inherit from `BaseModelAdapter` and return hardcoded `PerceptionResult` values. [vigil/pipeline.py](vigil/pipeline.py) uses [vigil/providers.py](vigil/providers.py) for live execution and does not import `models/adapters/`.
- [models/llms/llama3.2_vision_11b/](models/llms/llama3.2_vision_11b/) has a `config.json` and `model_card.md`, but no entry in [models/configs/models_registry.yaml](models/configs/models_registry.yaml).
- [report/benchmark.md](report/benchmark.md) reports `Semantic Recall = 0.0%` under `MockProvider`, `Slope Ratio = 1.318` in Run C (above the `< 1.30` threshold on the 60s clip), and `Recall Delta on Audio-Cued Events = +0.0 pp` (since Run C already reached 100% temporal recall on the synthetic clip). Multi-hour annotated real footage and a live VLM run are still missing.
- No script computes Cohen's kappa across two annotation CSVs, and no test exercises `StreamSource` manifest re-resolution on a simulated mid-stream failure.
- `Escalator` only triggers on voiced RMS (`speech and rms >= escalation_rms_threshold`), missing non-speech sounds such as alarms or glass breaking. Failed provider calls in `vigil/pipeline.py` retry per chunk and then drop the chunk without a circuit breaker for sustained outages.
- `vigil/metrics.py` logs token counts without `cost_usd` or `cost_inr` per chunk, and `static/index.html` does not render a kept-frame thumbnail strip.

## Suggestions for improvement

1. Unify `models/adapters/` and `vigil/providers.py`: either implement real HTTP/SDK calls inside `models/adapters/` and route `make_provider()` through them, or move `models/adapters/` under `examples/` so readers do not mistake the stubs for production inference code.
2. Decouple `benchmark.py` and `analyze.py` semantic judging: add a two-tier recall scorer in `experiments/analyze.py` where Tier 1 measures temporal overlap and Tier 2 calls an independent judge model, caching responses to `logs/judge_cache.json`.
3. Add a provider circuit breaker in `vigil/pipeline.py`: track consecutive provider failures across workers; after `K` failures, pause dispatch for a cool-off window and emit a `degraded` event so long-running deployments keep gating and logging during an outage.
4. Centralize pricing in `vigil/pricing.py`: load `pricing.json` in one place so both `vigil/metrics.py` (per-chunk CSV logging) and `benchmark.py` share the same cost calculation.
5. Sync `generate_readme.py` with `README_FINAL.md`: `README_FINAL.md` and `generate_readme.py` drifted (for example, Windows local paths and missing newer files). Updating `generate_readme.py` prevents future benchmark regenerations from overwriting doc fixes.
6. Register `llama3.2_vision_11b` in `models_registry.yaml` and add a `test_reconnect.py` test covering manifest expiry.

## Feature extension ideas

- Non-speech acoustic escalation: add a NumPy FFT spectral flux or band-energy trigger in `vigil/chunker.py` alongside WebRTC VAD so sirens, alarms, and impacts trigger visual escalation without human speech.
- Pluggable visual gate strategies: keep the `VideoGate.should_keep(frame)` interface in `vigil/gate.py` and add selectable methods via `cfg.gate_method` (pixel motion thresholding, perceptual hash distance, or optical-flow magnitude) for scenes where global SSIM is sensitive to lighting changes.
- Multi-camera coordinator: run multiple `Pipeline` instances in `server.py` (keyed by `stream_id`) sharing one `RateLimiter` and global token budget, with per-stream tabs in `static/index.html`.
- Event alerting and webhook sink: add an optional subscriber in `vigil/pipeline.py` that posts matching `description` or `escalation` events (with attached base64 keyframes) to Slack, Discord, or an HTTP webhook when user-defined keywords appear.
- Searchable event store: persist `Chunk` metadata, timestamps, and descriptions to SQLite with FTS5 so operators can query past hours of a stream alongside watching the live feed.
