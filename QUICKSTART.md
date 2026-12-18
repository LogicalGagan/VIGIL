# Quickstart: five minutes, no API key

```bash
pip install -r requirements.txt
pytest -v                           # 60 unit, server, and UI tests
python verify.py --quick            # 16-check offline acceptance harness
make demo                           # runs A, B, C, D on sample/demo_clip.avi
make sweep                          # threshold sweep across tau values
make figures                        # generates figures/ and results table
uvicorn server:app --port 8000      # open http://localhost:8000
```

You can also run the full benchmark report suite:

```bash
python benchmark.py --input sample/demo_clip.avi --annotations sample/annotations.csv --provider mock --out report/
```

In the web dashboard (`http://localhost:8000`), select `Local Computer Vision (Zero Cost)` (`mock`), choose the `Bundled Demo Clip` preset (`sample/demo_clip.avi`) or upload a video file, and press `Start Stream`. Frames kept, frames dropped, retention, the live MJPEG feed, and the rolling SSIM chart update in real time while events fill the Perception Feed. Adaptive `tau` (`adaptive_tau`) is enabled by default and can be toggled inside `Pipeline Settings`.

To test a live stream, paste a YouTube Live, HLS, or RTSP URL:

```text
https://www.youtube.com/watch?v=<a live stream id>
```

Switch the provider to `ollama` (local, free), `vllm` (OpenAI-compatible local server), or `gemini` (requires `GEMINI_API_KEY`, configurable via environment variable or the dashboard UI) once the local run behaves as expected. If the server sets `VIGIL_API_TOKEN`, enter the bearer token in the header settings modal before starting a stream.

Next: read [MOCKED.md](MOCKED.md) for production readiness details, [ROADMAP.md](ROADMAP.md) for open work items, and [PROJECT_STATUS.md](PROJECT_STATUS.md) for an overview of the modules.
