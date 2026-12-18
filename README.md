# VIGIL: Vision Gating with Intermittent Listening

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue)](https://python.org)

Cost-bounded multimodal LLM perception over continuous video and audio streams.
Final-year research project, MS Ramaiah Institute of Technology, 2026.

Paste a stream URL (RTSP, YouTube Live, HLS, webcam index, or local video path) or upload a video file. VIGIL filters redundant frames and silence at the edge, then sends only changed moments and speech to a vision-language model so token costs stay bounded over long runs.

## System architecture

VIGIL places four stages between the camera and the multimodal model:

```
 capture ──▶ gate ──▶ bounded queue ──▶ workers ──▶ provider
 (threads)   (SSIM     (backpressure)   (async)      (black-box API)
              + VAD)                          │
                                              ▼
                                      bounded memory
                                   (anchor + summary + last k)
```

The video and audio gates use no neural networks. Visual gating computes structural similarity (SSIM) on 128x128 grayscale thumbnails with an adaptive threshold (`adaptive_tau` enabled by default, bounded between `0.80` and `0.98`), and audio gating uses WebRTC VAD. When loud speech occurs and escalation is enabled, the visual threshold relaxes to `0.98` for 30 seconds. A circuit breaker (`circuit_breaker_threshold = 5`, `circuit_breaker_cooldown_s = 30.0`) pauses calls when a provider fails repeatedly.

<p align="center">
  <img src="figures/fig4_architecture.png" alt="VIGIL System Architecture" width="550" />
</p>

## Benchmark findings on the sample clip

<p align="center">
  <img src="figures/fig2_cumulative_tokens.png" alt="Cumulative Token Growth" width="48%" />
  <img src="figures/fig1_threshold_sweep.png" alt="Threshold Sweep" width="48%" />
</p>

On the bundled 60-second synthetic clip (`sample/demo_clip.avi`) using `MockProvider`:

1. Token usage drops from 50,570 tokens in the ungated append-only baseline (Run A) to 11,141 tokens with SSIM gating and bounded memory (Run C), a 78.0% reduction (4.54x).
2. At `tau = 0.92`, Run C retains 100.0% temporal recall across the 4 annotated events while dropping frame retention to 30.0%.
3. In the acceptance harness (`verify.py`), bounded queuing (`asyncio.Queue(maxsize=10)`) applies backpressure to capture when workers slow down, keeping HTTP 429 faults at zero.

Note: `report/benchmark.md` and the figures above are measured with `MockProvider` on `sample/demo_clip.avi`. Real VLM accuracy and multi-hour live stream evaluations require annotated real-world footage and a live provider (`gemini`, `ollama`, or `vllm`).

<p align="center">
  <img src="figures/fig3_conditions.png" alt="Comparison Across Conditions A-D" width="600" />
</p>

## Quickstart

### Prerequisites

- Python 3.11 or newer
- `ffmpeg` on `PATH` for audio extraction
- Node.js or Deno on `PATH` (optional, used by `yt-dlp` for YouTube Live resolution)

### Local setup

```bash
git clone https://github.com/Shashankckotagi/vigil-web.git
cd vigil-web

python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Verify and run tests

Run the full pytest suite (60 tests across `tests/test_vigil.py`, `tests/test_events.py`, `tests/test_server_and_providers.py`, and `tests/test_ui_and_server.py`):

```bash
pytest -v
```

Run the 16-check offline verification harness (no network or API key required):

```bash
python verify.py --quick
```

### Launch the web dashboard

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser. The dashboard includes:
- Live Monitor: MJPEG video feed (`/api/feed`), drag-and-drop or button file upload (`/api/upload`), a 2x2 preset switcher, HiDPI SSIM waveform, kept-frame audio/vision metrics, scene interpretation history with optional fullscreen captions, and a filterable Perception Feed with JSON/CSV export.
- Cost & Telemetry: Live token consumption and USD/INR estimates backed by `pricing.json`.
- Run History: Completed run manifests and CSV downloads from `logs/` (`/api/runs`, `/api/runs/{run_id}/csv`).
- Models & Config: Provider selection (`mock`, `gemini`, `ollama`, `vllm`), `tau` threshold, memory mode, and optional remote backend URL + bearer token settings.

## Providers and configuration

VIGIL reads runtime configuration from environment variables (see `vigil/config.py` and `server.py`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `VIGIL_PROVIDER` | `mock` | Inference backend: `mock`, `gemini`, `ollama`, or `vllm` |
| `GEMINI_API_KEY` | `""` | API key for `gemini` |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model ID |
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama base URL |
| `OLLAMA_MODEL` | `qwen2.5vl:7b` | Ollama vision model |
| `VIGIL_VLLM_ENDPOINT` | `http://localhost:8000/v1` | OpenAI-compatible vLLM base URL |
| `VIGIL_VLLM_MODEL` | `qwen2.5-vl-7b-instruct` | vLLM model ID |
| `VIGIL_VLLM_API_KEY` | `EMPTY` | Bearer key for vLLM if required |
| `VIGIL_TAU` | `0.92` | Initial SSIM threshold |
| `VIGIL_ADAPTIVE_TAU` | `true` | Enable rolling adaptive `tau` |
| `VIGIL_FPS` | `2.0` | Capture sampling rate |
| `VIGIL_ALLOW_MOCK` | `true` | Set to `false` in production to reject `mock` runs |
| `VIGIL_ALLOW_WEBCAM` | `true` | Set to `false` in production to block numeric webcam indices |
| `VIGIL_API_TOKEN` | `""` | Optional bearer token protecting API and WebSocket routes |
| `VIGIL_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
| `VIGIL_MAX_UPLOAD_MB` | `500` | Maximum video upload size in MB |
| `VIGIL_UPLOAD_TTL_HOURS` | `24` | Startup cleanup age for `uploads/` |

## Server endpoints

- `GET /`: Web dashboard (`static/index.html`)
- `GET /healthz`: Server, `ffmpeg`, and `yt_dlp` readiness check
- `GET /metrics`: Prometheus text metrics
- `POST /api/start`: Start a pipeline (`url`, `tau`, `adaptive`, `escalation`, `audio`, `gate`, `bounded`, `provider`, `run_id`, `api_key`)
- `POST /api/stop`: Stop the active pipeline
- `GET /api/status`: Current pipeline, gate, memory, and metric snapshot
- `GET /api/feed`: Shared-encode MJPEG stream of captured frames
- `POST /api/upload`: Chunked video upload into `uploads/`
- `GET /api/pricing`: Model pricing configuration from `pricing.json`
- `GET /api/runs` & `GET /api/runs/{run_id}/csv`: Saved run manifests and CSV logs
- `WS /ws`: Real-time pipeline event stream

## Deployment

Build and run the multi-stage non-root container using `Dockerfile`:

```bash
docker build -t vigil .
docker run -p 8000:8000 \
  -e VIGIL_PROVIDER=gemini \
  -e VIGIL_ALLOW_MOCK=false \
  -e VIGIL_ALLOW_WEBCAM=false \
  -e GEMINI_API_KEY=your_key \
  -e VIGIL_API_TOKEN=your_secret_token \
  vigil
```

Deployment manifests are included for Render (`render.yaml`, configured for `gemini` with `/healthz` and mock/webcam disabled) and Netlify (`netlify.toml`, publishing `static/` to connect to a remote backend URL).

## Documentation

- [Five-minute quickstart (`QUICKSTART.md`)](QUICKSTART.md)
- [Mocked features and production readiness (`MOCKED.md`)](MOCKED.md)
- [Project status and extension guide (`PROJECT_STATUS.md`)](PROJECT_STATUS.md)
- [UI improvement plan (`UI_IMPROVEMENTS.md`)](UI_IMPROVEMENTS.md)
- [Backend and infrastructure audit (`BACKEND_INFRA_AUDIT.md`)](BACKEND_INFRA_AUDIT.md)
- [Frontend audit (`FRONTEND_AUDIT.md`)](FRONTEND_AUDIT.md)
- [Roadmap (`ROADMAP.md`)](ROADMAP.md)
- [Full research report (`README_FINAL.md`)](README_FINAL.md)
- [Model tier configs and adapters (`models/README.md`)](models/README.md)
