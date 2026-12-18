# Vigil UI improvement plan

The web interface in `static/index.html` gives users a single-page dashboard for starting video streams, watching live OpenCV frames, tracking SSIM gating, and reading timeline events. A review of `static/index.html`, `server.py`, and `vigil/pipeline.py` shows several bugs, unexposed backend features, layout bottlenecks, and accessibility gaps.

## Critical bugs and broken behavior

### MJPEG feed reconnects on every frame event
In `ws.onmessage`, every `frame` event calls `applyStatus({ gate: ev.gate, running: true })`. Inside `applyStatus`, whenever `isRunning` is true, it calls `restartFeed()`, which reassigns `img.src` on `#liveFeedImg` with a new cache-busting timestamp. Because `frame` events arrive continuously, the browser tears down and reopens the `/api/feed` MJPEG connection on every frame.

Passing `{ gate: ev.gate, running: true }` without `metrics`, `url`, `reconnects`, or `memory` also overwrites `#statTokens`, `#statTokensRate`, `#statLatency`, `#statLatencySub`, `#statSource`, `#statReconnects`, and `#statCompaction` with `0`, `—`, or `IDLE` until the next `description` event arrives.

Fix:
- Only call `restartFeed()` when the pipeline transitions from stopped to running, or when the user clicks `#btnRefreshFeed`.
- Separate high-frequency frame telemetry updates from full `status` updates so partial payloads do not clobber existing metric cards.

### Missing CSS definitions for badges and animations
Three styles referenced in markup and JavaScript do not exist in `<style>`:
- `formatEventRow` renders `<span class="badge badge-tokens">` and `<span class="badge badge-latency">` inside LLM description rows, but `.badge`, `.badge-tokens`, and `.badge-latency` are undefined, so token counts and latencies appear as plain unstyled text.
- `.stream-badge-overlay .red-dot` references `animation: flash 1s infinite alternate`, and `.feed-row` references `animation: fadeIn 0.2s ease-out`, but neither `@keyframes flash` nor `@keyframes fadeIn` is defined.

Fix:
- Define `.badge`, `.badge-tokens`, and `.badge-latency` with compact pill styling, monospace numerals, and muted borders.
- Add `@keyframes flash` and `@keyframes fadeIn`, or remove the animation rules if motion is disabled via `prefers-reduced-motion`.

### Hardcoded and stale telemetry values
- `#statMemory` is hardcoded to `BOUNDED` in HTML and never updated in `applyStatus(s)`, even when the user unchecks `#bounded` (`Bounded Memory`).
- `formatEventRow` for `escalation` hardcodes the text `loud audio — τ relaxed 0.92 → ${escTau} for 30s`, ignoring the user's configured `τ` value.
- Starting a new stream does not reset `ssimHistory`, `dynamicTau`, `#ciBody`, `#ciTimestamp`, `countFree`, or `countBilled`, so metrics and feed totals from a previous run bleed into the new run.
- `showError()` sets a 7-second `setTimeout` without cancelling any active timeout, so an earlier error's timer can hide a newer error early.

Fix:
- Update `#statMemory` from `s.memory` and `#bounded` state in `applyStatus(s)`, and surface memory entry counts or summary length alongside `compactions`.
- Include the prior `τ` value in the escalation event or track the active baseline `τ` in client state.
- Reset client run state (`ssimHistory`, `dynamicTau`, counters, and the current interpretation banner) when `started` arrives or `#btnStart` succeeds.
- Store and clear the error timeout ID in `showError()`, and add a manual dismiss button to `#errBanner`.

### WebSocket keepalive timer leak
Inside `connect()`, `setInterval(() => { if (ws && ws.readyState === 1) ws.send('ping'); }, 20000)` runs on every connection attempt. Each reconnect after `ws.onclose` creates another interval without clearing the previous one.

Fix:
- Create the keepalive interval once outside `connect()`, or clear the previous interval handle in `ws.onclose` before scheduling a reconnect.

## Backend features missing from the UI

`server.py` and `vigil/pipeline.py` already expose endpoints, request options, and status fields that `static/index.html` ignores.

### File upload (`POST /api/upload`)
`server.py` accepts multipart file uploads at `/api/upload`, saves them under `uploads/`, and returns `{ ok, path, filename }`. The UI has no file picker, upload button, or drag-and-drop target, forcing users to type local paths by hand.

Fix:
- Add an upload button next to `#url` (and drag-and-drop support on the control card or viewport) that posts to `/api/upload`, shows upload progress, and populates `#url` with the returned `path`.

### Audio toggle (`audio` in `StartRequest`)
`StartRequest` accepts `audio: bool = True` and passes it to `Pipeline(req.url, cfg, with_audio=req.audio)`. The UI only exposes `#esc` (`Audio Escalation`), with no control to disable audio capture altogether.

Fix:
- Add an `Audio Capture` checkbox in `.settings-bar` and include `audio: $('audioCapture').checked` in the `/api/start` payload. When audio capture is off, disable `#esc` so the dependency is clear.

### Remote backend URL configuration (`vigil_backend_url`)
`getBackendUrl()` reads `localStorage.getItem('vigil_backend_url')` so the static frontend (such as on Netlify) can talk to a remote backend, but there is no UI to view, edit, or clear that setting.

Fix:
- Add a backend connection settings popover or modal triggered from the header, allowing users to set and test `vigil_backend_url` without opening browser developer tools.

### Unused fields in `Pipeline.status()`
`Pipeline.status()` returns `provider`, `tau`, `escalated`, `queue_depth`, and `frames_captured`. None of these appear in the dashboard.

Fix:
- Show a live escalation badge when `escalated` is true so users know why `τ` jumped.
- Display `queue_depth` (out of 10) in the telemetry grid or status strip to make backpressure visible before chunks stall.
- Reflect active `provider` and `tau` from the server status when reconnecting to an already running pipeline.

## Controls and input workflow

### Settings appear editable while a stream is running
`#tau`, `#provider`, `#geminiKey`, `#adaptive`, `#esc`, `#gate`, and `#bounded` remain enabled while `LIVE STREAMING` is active, even though `/api/start` is the only place those settings are sent. Dragging `#tau` while running moves the chart's threshold line temporarily until the next `frame` event overwrites `dynamicTau`.

Fix:
- Lock or visually dim start-only configuration fields while a pipeline is running, with a tooltip explaining that changes apply on the next run.

### Dense control bar
The top `.control-card` packs the URL input, Start/Stop buttons, three preset buttons, the `τ` slider, provider selector, API key field, and four checkboxes into one card.

Fix:
- Group pipeline tuning options (`#tau`, `#adaptive`, `#esc`, `#gate`, `#bounded`, and backend URL) inside a collapsible "Pipeline Settings" drawer that stays closed by default or remembers its open state in `localStorage`.
- Add a "Clear" button inside `#url` and support pressing `Enter` in `#url` to trigger `#btnStart`.
- Add a local-storage option or session toggle for `#geminiKey` with a reveal/hide eye button.

### Preset buttons lack active feedback
Clicking a `.preset-btn` copies `data-url` into `#url` without indicating which preset is active.

Fix:
- Highlight the matching `.preset-btn` when `#url` matches its `data-url`, and allow double-clicking a preset to start immediately or show a clear hint.

## Video viewport and scene interpretation

### Idle viewport behavior
`#liveFeedImg` sets `src="/api/feed"` on initial page load even when no pipeline is running. That leaves `#placeholderText` reading `"Connecting to stream..."` while idle, and `.stream-badge-overlay` renders a blinking `.red-dot` next to `STANDBY`.

Fix:
- Leave `#liveFeedImg` without an active `src` while `IDLE`, show a neutral idle state in `#placeholder` ("Select a stream or upload a video to begin"), and hide `.red-dot` unless `isRunning` is true.

### Viewport controls and fullscreen captions
`.video-controls-overlay` only has Refresh (`#btnRefreshFeed`) and Fullscreen (`#btnFullscreen`). When entering fullscreen on `#viewport`, `#ciBody` (Current Scene Interpretation) sits outside `#viewport` and disappears from view.

Fix:
- Add an optional caption overlay inside `#viewport` (toggled via a button in `.video-controls-overlay`) so fullscreen viewers can read live scene descriptions.
- Add a frame snapshot button (capture current `<img>` frame to PNG) and an aspect-fit toggle (`contain` vs `cover`).

### Current scene interpretation banner
`#ciBody` starts with `"Monitoring stream... Analysis updates in real time as frames are processed."` even when idle, and only shows the most recent description.

Fix:
- Show an idle prompt when stopped, display the provider/latency metadata next to `#ciTimestamp`, and add a copy button plus prev/next arrows to step through recent descriptions without scrolling the timeline.

## SSIM chart and telemetry metrics

### Canvas resolution and visual clarity
`#ssimChart` sets `canvas.width = canvas.parentElement.clientWidth - 28` and `canvas.height = 80` without `window.devicePixelRatio` scaling, making lines and dots blurry on high-DPI screens. The chart also omits Y-axis labels, plots points from the left edge leaving empty space until 60 frames arrive, and relies solely on green vs red color (`#10b981` vs `#f43f5e`) to distinguish kept and dropped frames.

Fix:
- Scale the canvas backing store by `window.devicePixelRatio` inside `resizeCanvas()` and use `ResizeObserver` on `.chart-card` so layout shifts or sidebar toggles resize the chart cleanly.
- Add Y-axis tick labels (`1.0`, `0.6`, `0.2`) and an inline label for the active `τ` value on the dashed threshold line.
- Right-align incoming points or plot a rolling time window, add hover tooltips showing exact SSIM, `τ`, and timestamp, and vary point shapes (such as filled circles for kept frames and hollow circles or crosses for dropped frames) so status does not rely on color alone.

### Metric card labeling and truncation
- `#statLatency` displays `p95` as the headline number while the card label says `Inference Latency`, which can mislead readers expecting an average or `p50`. Label it `Latency (p95)` or show `p50` as primary and `p95` as secondary.
- `#statSource` truncates URLs to 16 characters with `substring(0, 16) + '...'` and no `title` attribute, hiding the full source path or video ID. Add a `title` tooltip with the full `s.url` and format YouTube/file sources more cleanly (for example, showing the filename or video ID).
- Add a metric card or sub-readout for `Queue Depth` (`s.queue_depth`) and `Frame Savings` (percentage of frames skipped before VLM inference).

## Perception feed and timeline

### Truncated descriptions in feed rows
`.row-body` sets `white-space: nowrap; overflow: hidden; text-overflow: ellipsis;` (`static/index.html` lines 861-863). Long LLM scene descriptions get cut off mid-sentence with no way to expand them.

Fix:
- Allow `description` (`tag-llm`) rows to wrap cleanly across multiple lines, or make rows expandable on click to reveal the full text, token count, latency, and raw event payload.

### Height and scroll behavior
`.timeline-card` sets `height: calc(100vh - 230px); min-height: 540px;`. On shorter desktop viewports or when stacked on mobile, this either clips or creates an awkward nested scroll container. Furthermore, `autoScroll` stays locked on even if the user scrolls up to inspect older events.

Fix:
- Match the right column height dynamically to the left column on desktop (`align-items: stretch` or flex sizing) and let the feed use a bounded max-height on narrow screens.
- Automatically pause `autoScroll` when the user scrolls away from the bottom of `#timelineFeed`, and show a floating "Jump to latest" pill when new events arrive while paused.

### Filtering, counts, and export
- Filter chips (`All`, `LLM only`, `Gate`, `Audio`, `System`) do not show counts per category, cannot be combined (such as filtering to `billed` events only), and do not update `#emptyPlaceholder` when a search query matches zero rows.
- Clearing the timeline (`#btnClearTimeline`) replaces the empty state without the SVG icon used in the initial markup.
- There is no way to export the captured feed.

Fix:
- Display live counts inside each filter chip and add a `Billed only` toggle chip.
- Show a distinct "No matching events" state when filters hide all rows, with a button to clear the search query.
- Add an export menu to download the current feed as JSON or CSV, and add a copy button on hover for individual description rows.

## Header and status indicators

### Missing WebSocket connection state
`#statusPill` only shows whether the pipeline is `IDLE` or `LIVE STREAMING`. If the backend restarts or the WebSocket drops, the user gets no visual warning.

Fix:
- Track `ws.onopen`, `ws.onclose`, and `ws.onerror` to display a connection badge (Connected, Reconnecting, Offline) in the header.

### Clock vs elapsed stream time
`#clock` displays the local wall-clock time (`d.toTimeString().split(' ')[0]`), which adds little value during a run.

Fix:
- Replace `#clock` with (or add alongside it) an elapsed stream timer (`00:00:00` counting up while `LIVE`) and the active `run_id` when running.

## Accessibility and keyboard support

### Missing labels and ARIA semantics
- `#url`, `#tau`, `#provider`, `#geminiKey`, and `#filterInput` have no `<label for="...">` or `aria-label`.
- Icon-only buttons (`#btnRefreshFeed`, `#btnFullscreen`, `#btnClearTimeline`) rely only on `title` attributes.
- `#errBanner` lacks `role="alert"` and `aria-live="assertive"`.
- `#ciBody` lacks `aria-live="polite"`.
- Filter chips in `#filterChips` lack `aria-pressed="true|false"`.

Fix:
- Add explicit `<label>` elements (or `aria-label` where visually compact) to all inputs, selects, and icon buttons.
- Add `role="alert"` to `#errBanner`, `aria-live="polite"` to `#ciBody`, and toggle `aria-pressed` on filter chips.

### Focus rings and color contrast
- Only `input[type="text"]` and `input[type="password"]` define `:focus` styles. Buttons, checkboxes, `<select>`, range sliders, `.preset-btn`, and `.chip` lack `:focus-visible` outlines.
- `--ink-faint` (`#475569`) against `--bg-dark` (`#0a0d14`) or card backgrounds (`rgba(13, 17, 27, 0.7)`) falls below WCAG AA 4.5:1 contrast for small 10-11px labels (`.preset-label`, `.metric-sub`, `.tag-silent`).

Fix:
- Add a global `:focus-visible` outline (`2px solid var(--primary); outline-offset: 2px;`) across all interactive controls.
- Lighten `--ink-faint` (for example to `#64748b` or `#718096`) and ensure badge/tag text meets at least 4.5:1 contrast.
- Add a `@media (prefers-reduced-motion: reduce)` rule to disable pulsing rings and animations for users who prefer reduced motion.

### Keyboard shortcuts
There are no keyboard shortcuts for common operator actions.

Fix:
- Add `/` to focus `#filterInput`, `Escape` to clear the filter when focused, and `Ctrl+Enter` (or `Cmd+Enter`) to start or stop the stream.

## Responsive layout and mobile support

- Below `1100px`, `.grid-layout` collapses to one column, yet `.timeline-card` retains `min-height: 540px`, creating a tall scroll box on small viewports.
- `.input-wrapper` uses `flex: 1 1 450px`, which forces awkward wrapping on viewports narrower than `500px`.
- Controls like `.timeline-search`, `.icon-btn`, `.chip`, and `.preset-btn` use compact padding (`3px 10px` or `5px 8px`), making them small touch targets on mobile.

Fix:
- Add `@media (max-width: 640px)` rules to reduce header padding, hide or abbreviate the subtitle, stack `.url-input-row` cleanly with `flex: 1 1 100%`, and cap `.timeline-card` height at `60vh` on mobile.
- Increase touch target sizes on coarse pointers (`@media (pointer: coarse)`) to at least `36px` to `44px` height.

## Code organization and asset resilience

- `static/index.html` combines 1,681 lines of CSS, HTML, and JavaScript in one file. `server.py` already mounts `/static` via `StaticFiles`, so splitting styles into `static/styles.css` and logic into `static/app.js` requires no server changes.
- Remove inline `onerror` and `onload` handlers from `#liveFeedImg` and bind them with `addEventListener` inside `app.js`.
- Google Fonts (`Inter` and `JetBrains Mono`) are loaded externally in `<head>`; ensure system font fallbacks look balanced in offline or air-gapped environments.
