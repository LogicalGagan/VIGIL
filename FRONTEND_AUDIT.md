# Frontend audit and dashboard overhaul plan

This document reviews the refactored frontend in [static/index.html](file:///home/chocoT/xex/VIGIL/static/index.html), [static/app.js](file:///home/chocoT/xex/VIGIL/static/app.js), and [static/styles.css](file:///home/chocoT/xex/VIGIL/static/styles.css), compares it against [server.py](file:///home/chocoT/xex/VIGIL/server.py) and `vigil/`, lists targeted fixes, and outlines a dashboard overhaul.

## Differences with the backend

### Unhandled `degraded` circuit breaker event
`Pipeline._process()` in [vigil/pipeline.py](file:///home/chocoT/xex/VIGIL/vigil/pipeline.py) emits `{"type": "degraded", "consecutive_failures": ..., "cooldown_s": ..., "cost": "free"}` when consecutive provider failures trip the circuit breaker. `formatEventRow()` in [static/app.js](file:///home/chocoT/xex/VIGIL/static/app.js) has no `case 'degraded':` branch and returns `null`, so the event is silently dropped from the timeline and the header status pill stays `LIVE STREAMING`.

### Ignored fields in `escalation` and `memory_compacted` events
- `escalation` events include `rms` and `tau`, but `formatEventRow()` renders `loud audio, τ relaxed ... for 30s`, hardcoding the 30-second hold duration and omitting `ev.rms`.
- `memory_compacted` events now include `tokens` (compaction prompt plus completion tokens), but `formatEventRow()` only displays `events_folded` and `summary_chars`.

### Upload error payload mismatch (`detail` vs `error`)
`POST /api/upload` in [server.py](file:///home/chocoT/xex/VIGIL/server.py) raises `HTTPException(status_code=413, detail=...)` when a file exceeds `VIGIL_MAX_UPLOAD_MB`. FastAPI serializes `HTTPException` under `data.detail`, whereas `uploadVideoFile()` in [static/app.js](file:///home/chocoT/xex/VIGIL/static/app.js) reads `data.error || 'Video upload failed.'` and hides the real size-limit message.

### Unexposed `StartRequest` and `Config` options
`StartRequest` in [server.py](file:///home/chocoT/xex/VIGIL/server.py) accepts `run_id`, which the UI never sends. Other runtime parameters in [vigil/config.py](file:///home/chocoT/xex/VIGIL/vigil/config.py) (`capture_fps`, `chunk_window_s`, `chunk_max_frames`, `escalation_rms_threshold`, `escalation_hold_s`, `memory_recent_k`, `memory_compact_every`, `gemini_model`, `ollama_model`) are not exposed in `StartRequest` or the settings drawer.

### Unused `Pipeline.status()` telemetry
`Pipeline.status()` returns `metrics.errors`, `metrics.rate_limit_faults`, `metrics.retries`, `metrics.tokens_by_hour`, `gate.audio_frames_seen`, `gate.audio_frames_kept`, `gate.audio_retention`, `gate.escalations`, `memory.pending`, and `memory.summary_chars`. None of these appear in the 7 metric cards. In addition:
- `#statQueue` hardcodes `/10` (`${s.queue_depth ?? 0}/10`) instead of reading `queue_maxsize` from the server.
- Reconnecting to an active run updates `activeProvider`, but does not sync `#provider`, `#tau`, `#bounded`, `#esc`, `#gate`, or `#adaptive` inputs to match the running pipeline.

### Event ordering on `description`
In `ws.onmessage`, `addEvent(ev)` runs before `applyStatus(ev.status)`. On the first `description` after reconnecting to an existing stream, `descHistory` records the default `activeProvider` (`mock`) before `applyStatus` updates `activeProvider` from `ev.status.provider`.

### Finite file completion state
[server.py](file:///home/chocoT/xex/VIGIL/server.py) calls `await pipeline.start()` rather than `run_until_complete()`. When a local file finishes in `StreamSource._video_loop()`, `source.ended` is set, but `Pipeline._running` remains `true` and the UI stays in `LIVE STREAMING` until the user clicks Stop.

## Suggested improvements

1. Handle `degraded` events in `formatEventRow()` and reflect circuit-open cooldowns in `#statusPill` and `#errBanner`.
2. Update `uploadVideoFile()` to read `data.detail || data.error` so FastAPI HTTP 413 and validation errors display cleanly.
3. Call `applyStatus(ev.status)` before `addEvent(ev)` in `ws.onmessage`, and sync form controls with `s.provider` and `s.tau` when loading an already running session.
4. Show `ev.rms` on `escalation` rows, a token badge on `memory_compacted` rows, and surface `metrics.errors`, `metrics.rate_limit_faults`, `gate.audio_retention`, and `gate.escalations` in the telemetry section.
5. Add a `run_id` text field to `#settingsDrawer` and include it in `POST /api/start`.
6. Add a "Test Connection" action in `#backendModal` that calls `GET /api/status` and reports latency or CORS/network errors before saving `vigil_backend_url`.
7. Add `queue_maxsize` to `Pipeline.status()` so `#statQueue` and `chunk_queued` rows do not hardcode `/10`.

## Dashboard overhaul ideas

The current page stacks a control card above a two-column split of video, charts, metric cards, and a scrollable feed. Moving to a structured operations dashboard would make multi-hour monitoring and run comparison easier to scan.

### Application shell and navigation
- Top command bar: Keep stream URL, preset selector, Start/Stop, run ID, live status, WebSocket state, and elapsed timer in one compact bar at the top of the viewport.
- Left navigation rail: Split the interface into focused views (`Live Monitor`, `Cost & Telemetry`, `Run History`, `Models & Config`) so configuration drawers and historical charts do not compete with the live video feed.

### Live monitor workspace
- Dockable or resizable three-pane layout: Place the live MJPEG viewport on the top left, the scene interpretation banner and a kept-frame thumbnail filmstrip directly below it, and a full-height perception feed on the right.
- Kept-frame filmstrip: Display the last 6 to 8 keyframes retained by `VideoGate` (gated by a backend `emit_thumbnails` flag) with SSIM score, timestamp, and escalation indicator; clicking a thumbnail highlights its matching LLM description in the feed.
- Synchronized audio waveform: Pair the SSIM canvas with an audio RMS and VAD timeline strip showing speech segments, `escalation_rms_threshold`, and active escalation hold windows.

### Cost and telemetry view
- Live burn-rate chart: Plot cumulative tokens and estimated cost (`USD` and `INR` from `pricing.json`) over stream time alongside `tokens_by_hour` buckets.
- Pipeline health panel: Show worker concurrency utilization, `queue_depth` history, provider p50/p95 latency trend, `rate_limit_faults`, retries, and circuit breaker state transitions.

### Run history and multi-stream support
- Server run browser: Add backend endpoints to list `logs/*.json` manifests and download `logs/*.csv` files so operators can compare runs (for example, Condition A vs Condition C) directly in the browser without leaving the UI.
- Multi-camera grid: Support switching between a single-stream focus view and a 2x2 grid view where each camera card displays its MJPEG feed, retention percentage, and token rate, opening the full inspector when selected.
