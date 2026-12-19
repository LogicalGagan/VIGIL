# Environment configuration and system requirements

VIGIL reads its configuration from environment variables at startup via `Config.from_env()` in `vigil/config.py` and server settings in `server.py`.

## System dependencies outside pip

`requirements.txt` installs the Python packages (`numpy`, `opencv-python`, `scikit-image`, `webrtcvad`, `httpx`, `fastapi`, `uvicorn`, `pydantic`, `python-multipart`, `yt-dlp`, `pandas`, `matplotlib`, `pytest`). Several system tools must be installed separately on the machine:

- `ffmpeg`: Decodes audio into 16 kHz mono PCM in `StreamSource._audio_loop` (`vigil/source.py`). Without `ffmpeg` on `PATH` (or `imageio-ffmpeg`), the pipeline runs video only.
- `node` or `deno`: `yt-dlp` uses either JavaScript runtime in `resolve_url()` (`vigil/source.py`) to decrypt YouTube stream signatures.
- `libgl1` and `libglib2.0-0` (Linux): Required by `opencv-python` when running in minimal containers (such as `python:3.11-slim` in `Dockerfile`), unless you swap `opencv-python` for `opencv-python-headless`.
- C/C++ build tools (`build-essential`, `gcc`, `g++`, `make`, `python3-dev` on Linux): Needed when installing `webrtcvad` from source if no prebuilt wheel matches your Python version.
- Local inference servers (optional): Install `ollama` if using `VIGIL_PROVIDER=ollama`, or run an OpenAI-compatible `vllm` server if using `VIGIL_PROVIDER=vllm`.

## Environment variables

### Provider and model settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `VIGIL_PROVIDER` | `mock` | Active inference backend: `mock`, `gemini`, `ollama`, or `vllm`. |
| `VIGIL_ENV` | unset | Set to `production` to disable `mock` unless `VIGIL_ALLOW_MOCK=true`. |
| `VIGIL_ALLOW_MOCK` | `true` (`false` in production) | Explicitly allow or block `MockProvider`. |
| `VIGIL_TEMPERATURE` | `0.2` | Sampling temperature passed to Gemini, Ollama, and vLLM. |
| `VIGIL_MAX_OUTPUT_TOKENS` | `256` | Maximum generated tokens per chunk description. |
| `GEMINI_API_KEY` | empty | Google Gemini API key sent in `x-goog-api-key`. |
| `GEMINI_MODEL` | `gemini-4-hydrogen` | Gemini model ID for `generateContent`. |
| `GEMINI_THINKING_LEVEL` | `low` | Gemini 3/4 reasoning depth (`minimal`, `low`, `medium`, `high`, `xhigh`). |
| `GEMINI_MEDIA_RESOLUTION` | `MEDIA_RESOLUTION_MEDIUM` | Gemini 3/4 image token budget (`MEDIA_RESOLUTION_LOW`, `MEDIA_RESOLUTION_MEDIUM`, `MEDIA_RESOLUTION_HIGH`). |
| `OLLAMA_HOST` | `http://localhost:11434` | Base URL for the Ollama server. |
| `OLLAMA_MODEL` | `qwen2.5vl:7b` | Ollama vision model name. |
| `OLLAMA_KEEP_ALIVE` | `10m` | How long Ollama keeps the model in memory after a request. |
| `OLLAMA_NUM_CTX` | `4096` | Context window size passed to Ollama `options.num_ctx`. |
| `VIGIL_VLLM_ENDPOINT` | `http://localhost:8000/v1` | Base URL for an OpenAI-compatible vLLM server. |
| `VIGIL_VLLM_MODEL` | `qwen2.5-vl-7b-instruct` | Model name sent in `/chat/completions`. |
| `VIGIL_VLLM_API_KEY` | `EMPTY` | Bearer token for vLLM requests. |

### Capture, gating, and logging

| Variable | Default | Purpose |
| --- | --- | --- |
| `VIGIL_TAU` | `0.92` | Baseline SSIM threshold; frames with score below `tau` are kept. |
| `VIGIL_ADAPTIVE_TAU` | `true` | Enable sliding-window adaptive thresholding (`mean - k * std`). |
| `VIGIL_ADAPTIVE_K` | `1.5` | Standard deviation multiplier for adaptive `tau`. |
| `VIGIL_FPS` | `2.0` | Frames per second sampled from the video source. |
| `VIGIL_REPLAY_SPEED` | `1.0` | Playback speed multiplier for local video files. |
| `VIGIL_LOG_DIR` | `logs` | Directory where per-run CSV logs and JSON manifests are written. |
| `VIGIL_EMIT_VERBOSE_EVENTS` | `true` | Emit per-frame and collapsed run events over WebSocket. |

### Web server and security

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8000` | Port used by `uvicorn` inside `Dockerfile`. |
| `VIGIL_LOG_LEVEL` | `INFO` | Python logging level for `server.py`. |
| `VIGIL_API_TOKEN` | empty | Optional bearer token protecting API routes, `/metrics`, and `/ws`. |
| `VIGIL_CORS_ORIGINS` | `*` | Comma-separated list of allowed CORS origins. |
| `VIGIL_ALLOW_WEBCAM` | `true` | Allow integer webcam indices (such as `"0"`) in `/api/start`. |
| `VIGIL_MAX_UPLOAD_MB` | `500` | Maximum video upload size accepted by `POST /api/upload`. |
| `VIGIL_UPLOAD_TTL_HOURS` | `24` | Age threshold for cleaning up `uploads/` on server startup. |
| `VIGIL_MAX_WS_CLIENTS` | `50` | Maximum concurrent WebSocket connections on `/ws`. |
| `VIGIL_MAX_FEED_CLIENTS` | `10` | Maximum concurrent MJPEG viewers on `/api/feed`. |

## Models used in the project

### Cloud models (Gemini)

- `gemini-4-hydrogen`: Default general-purpose multimodal model in `Config` and `models_registry.yaml`.
- `gemini-4-carbon`, `gemini-4-neon`, and `gemini-4-argon`: Reasoning models configured in `pricing.json` and `models_registry.yaml`.
- `gemini-4-live` and `gemini-helium`: Streaming and refreshed models listed in `pricing.json` and `models_registry.yaml`.
- `gemini-2.5-flash`, `gemini-1.5-flash`, `gemini-1.5-pro`: Legacy models retained in `pricing.json` and `models_registry.yaml` for historical cost comparison.

### On-premises and edge models

- `qwen2.5vl:7b` / `qwen2.5-vl-7b-instruct`: Primary local/enterprise VLM used by `OllamaProvider`, `VllmProvider`, and `QwenVLAdapter`.
- `llama3.2_vision_11b`: Meta Llama 3.2 Vision 11B config in `models/llms/llama3.2_vision_11b/` and `models/configs/models_registry.yaml`.
- `moondream2` (`moondream:latest`): Lightweight 1.86B edge VLM used by `MoondreamAdapter` and profiled under `models/llms/moondream2_edge/`.

### Offline computer vision mode

- `mock` (`MockProvider` in `vigil/providers.py`): Runs OpenCV frame-difference, contour, and brightness heuristics with zero network calls or API cost.
