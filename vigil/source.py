"""Capture stage.

Reads an unbounded video+audio source and pushes timestamped items into two
thread-safe queues. Video runs in one daemon thread, audio in an ffmpeg
subprocess read by a second thread. Both stamp items from a single
time.monotonic() origin so the chunker can align them.

Supported inputs:
  - YouTube live / VOD URL (resolved through yt-dlp to an HLS manifest)
  - direct RTSP / HTTP / .m3u8 URL
  - local file path (replayed at real-time rate for reproducible runs)
  - integer webcam index as a string, e.g. "0"

Live HLS manifests expire after a few hours. resolve() is therefore called
again whenever reads start failing; this is normal operation, not an error
path, and is the reason an unbounded run survives overnight.
"""
from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

log = logging.getLogger("vigil.source")


@dataclass
class VideoItem:
    t: float            # seconds since run start
    frame: np.ndarray   # BGR uint8


@dataclass
class AudioItem:
    t: float            # seconds since run start
    pcm: bytes          # 16-bit mono little-endian at config.audio_sample_rate


class SourceError(RuntimeError):
    pass


def resolve_url(url: str, target_height: int = 480) -> str:
    """Turn a page URL into something OpenCV/ffmpeg can open.

    Local paths, webcam indices and direct media URLs pass straight through.
    Anything that looks like a site page goes to yt-dlp.
    """
    if os.path.exists(url):
        return url
    if url.isdigit():
        return url
    low = url.lower()
    direct = (".m3u8", ".mp4", ".mkv", ".ts", ".flv", ".webm")
    if low.startswith("rtsp://") or low.endswith(direct):
        return url

    try:
        import yt_dlp
    except ImportError as e:  # pragma: no cover
        raise SourceError("yt-dlp is required to resolve page URLs") from e

    # Check for available JS runtime (Node, Deno, Bun) to decrypt YouTube signatures
    js_runtimes = {}
    if shutil.which("node"):
        js_runtimes["node"] = {}
    elif shutil.which("deno"):
        js_runtimes["deno"] = {}

    opts = {
        "quiet": True,
        "no_warnings": True,
        "format": f"best[height<={target_height}]/bestvideo[height<={target_height}]+bestaudio/best",
        "noplaylist": True,
        "extractor_args": {
            "youtube": {
                "player_client": ["android", "ios", "web"]
            }
        }
    }
    if js_runtimes:
        opts["js_runtimes"] = js_runtimes

    info = None
    # First try: standard extraction with player client configuration.
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as e:
        log.warning("yt-dlp standard extraction failed: %s", e)

    # Fallback try: extract without format restrictions.
    if info is None or not (info.get("url") or info.get("formats")):
        try:
            fallback_opts = {
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "extractor_args": {
                    "youtube": {
                        "player_client": ["android", "web"]
                    }
                }
            }
            if js_runtimes:
                fallback_opts["js_runtimes"] = js_runtimes
            with yt_dlp.YoutubeDL(fallback_opts) as ydl2:
                info = ydl2.extract_info(url, download=False)
        except Exception as e:
            log.warning("yt-dlp fallback extraction failed: %s", e)

    if info is None:
        raise SourceError(f"yt-dlp could not retrieve metadata for {url}")

    # If info has a direct playable url (and it's not a storyboard or manifest-less image)
    direct_url = info.get("url")
    if direct_url and not any(direct_url.endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp", ".mhtml")):
        return direct_url

    # Walk formats and pick the best playable video stream whose height is at most target_height.
    # Exclude storyboard (mhtml/images) and audio-only formats.
    formats = info.get("formats", [])
    valid_video_formats = []
    for f in formats:
        furl = f.get("url")
        if not furl:
            continue
        ext = f.get("ext", "")
        vcodec = f.get("vcodec", "none")
        if vcodec == "none" or ext in ("mhtml", "jpg", "jpeg", "png", "webp"):
            continue
        h = f.get("height") or 0
        valid_video_formats.append((h, furl))

    if valid_video_formats:
        # Sort ascending by height
        valid_video_formats.sort(key=lambda x: x[0])
        # Find best height <= target_height
        matching = [furl for h, furl in valid_video_formats if h <= target_height]
        if matching:
            return matching[-1]
        # Otherwise lowest resolution above target_height
        return valid_video_formats[0][1]

    # Last resort fallback: any format with an actual url that isn't storyboard
    for f in formats:
        furl = f.get("url")
        ext = f.get("ext", "")
        if furl and ext not in ("mhtml", "jpg", "jpeg", "png", "webp"):
            return furl

    raise SourceError(f"yt-dlp returned no playable video stream for {url}")


def find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _ensure_ssl_certs() -> None:
    """Point OpenCV/FFmpeg TLS verification at a valid CA bundle on Linux/WSL."""
    if os.environ.get("SSL_CERT_FILE") and os.path.exists(os.environ["SSL_CERT_FILE"]):
        return
    for candidate in (
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/cert.pem",
    ):
        if os.path.exists(candidate):
            os.environ["SSL_CERT_FILE"] = candidate
            os.environ.setdefault("REQUESTS_CA_BUNDLE", candidate)
            return
    try:
        import certifi
        ca = certifi.where()
        if ca and os.path.exists(ca):
            os.environ["SSL_CERT_FILE"] = ca
            os.environ.setdefault("REQUESTS_CA_BUNDLE", ca)
    except Exception:
        pass


def _probe_stream_geometry(url: str, ffmpeg_bin: str) -> tuple[int, int, float] | None:
    """Return (width, height, fps) via ffprobe or ffmpeg banner."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            out = subprocess.check_output(
                [
                    ffprobe, "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height,r_frame_rate",
                    "-of", "csv=p=0:s=,", url,
                ],
                stderr=subprocess.DEVNULL, text=True, timeout=15,
            ).strip()
            parts = out.split(",")
            if len(parts) >= 2:
                w, h = int(parts[0]), int(parts[1])
                fps = 25.0
                if len(parts) >= 3 and "/" in parts[2]:
                    num, den = parts[2].split("/", 1)
                    if float(den) > 0:
                        fps = float(num) / float(den)
                elif len(parts) >= 3 and parts[2]:
                    fps = float(parts[2])
                if w > 0 and h > 0:
                    return w, h, fps
        except Exception:
            pass
    try:
        res = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-i", url],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, timeout=15,
        )
        m = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", res.stderr or "")
        if m:
            w, h = int(m.group(1)), int(m.group(2))
            fps_m = re.search(r"(\d+(?:\.\d+)?)\s*fps", res.stderr or "")
            fps = float(fps_m.group(1)) if fps_m else 25.0
            if w > 0 and h > 0:
                return w, h, fps
    except Exception:
        pass
    return None


class _FFmpegVideoCapture:
    """Subprocess FFmpeg raw-frame capture fallback when OpenCV fails on HTTPS/HLS."""

    def __init__(self, url: str, ffmpeg_bin: str, target_height: int = 480):
        _ensure_ssl_certs()
        geom = _probe_stream_geometry(url, ffmpeg_bin)
        if geom:
            src_w, src_h, self._fps = geom
            if src_h > target_height > 0:
                self._height = target_height
                self._width = max(2, int(round(src_w * (target_height / src_h) / 2)) * 2)
                vf = f"scale={self._width}:{self._height}"
            else:
                self._width, self._height = src_w, src_h
                vf = None
        else:
            self._height = target_height if target_height > 0 else 480
            self._width = max(2, int(round(self._height * 16 / 9 / 2)) * 2)
            self._fps = 25.0
            vf = f"scale={self._width}:{self._height}:force_original_aspect_ratio=decrease,pad={self._width}:{self._height}:(ow-iw)/2:(oh-ih)/2"

        cmd = [ffmpeg_bin, "-nostdin", "-loglevel", "error", "-i", url, "-an"]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]

        self._frame_bytes = self._width * self._height * 3
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            bufsize=self._frame_bytes * 2,
        )

    def isOpened(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FPS:
            return self._fps
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        return 0.0

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if not self._proc or not self._proc.stdout:
            return False, None
        buf = bytearray()
        while len(buf) < self._frame_bytes:
            chunk = self._proc.stdout.read(self._frame_bytes - len(buf))
            if not chunk:
                return False, None
            buf.extend(chunk)
        frame = np.frombuffer(buf, dtype=np.uint8).reshape((self._height, self._width, 3)).copy()
        return True, frame

    def release(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass


class StreamSource:
    """Threaded capture with automatic re-resolution of expired manifests."""

    def __init__(self, url: str, cfg, with_audio: bool = True,
                 on_error: Optional[Callable[[str], None]] = None):
        self.url = url
        self.cfg = cfg
        self._on_error = on_error
        self.is_webcam = url.isdigit()
        self.is_file = os.path.exists(url)
        self._ffmpeg_bin = find_ffmpeg()
        self.with_audio = (
            with_audio
            and not self.is_webcam
            and self._ffmpeg_bin is not None
        )
        if with_audio and not self.is_webcam and not self.with_audio:
            log.warning("ffmpeg not found on PATH; running video-only")

        self.video_q: "queue.Queue[VideoItem]" = queue.Queue(maxsize=120)
        self.audio_q: "queue.Queue[AudioItem]" = queue.Queue(maxsize=400)

        self._stop = threading.Event()
        self._t0: Optional[float] = None
        self._threads: list[threading.Thread] = []
        self._ff: Optional[subprocess.Popen] = None
        self._resolved: Optional[str] = None
        self._resolve_lock = threading.Lock()
        self.error_message: Optional[str] = None

        self.frames_captured = 0
        self.reconnects = 0
        self._next_stream_sample = 0.0
        self.ended = threading.Event()   # set when a finite file runs out
        self.latest_frame: Optional[np.ndarray] = None

    def _re_resolve(self) -> str:
        """Thread-safe stream URL re-resolution for expired live manifests."""
        with self._resolve_lock:
            resolved = resolve_url(self.url, self.cfg.target_height)
            self._resolved = resolved
            self.reconnects += 1
            return resolved
    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        _ensure_ssl_certs()
        self._t0 = time.monotonic()
        self._resolved = resolve_url(self.url, self.cfg.target_height)
        log.info("resolved source (%s)", "file" if self.is_file else "stream")

        tv = threading.Thread(target=self._video_loop, name="vigil-video",
                              daemon=True)
        tv.start()
        self._threads.append(tv)

        if self.with_audio:
            ta = threading.Thread(target=self._audio_loop, name="vigil-audio",
                                  daemon=True)
            ta.start()
            self._threads.append(ta)

    def stop(self) -> None:
        self._stop.set()
        if self._ff and self._ff.poll() is None:
            try:
                self._ff.terminate()
                self._ff.wait(timeout=3)
            except Exception:
                try:
                    self._ff.kill()
                except Exception:
                    pass
        for t in self._threads:
            t.join(timeout=3)

    @property
    def elapsed(self) -> float:
        if self._t0 is None:
            return 0.0
        wall = time.monotonic() - self._t0
        if self.is_file:
            return wall * max(self.cfg.replay_speed, 0.01)
        return wall

    # -- video ------------------------------------------------------------
    def _open_capture(self):
        _ensure_ssl_certs()
        target = self._resolved or self.url
        if target.isdigit():
            idx = int(target)
            if sys.platform.startswith("linux"):
                cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(idx)
                if not cap.isOpened():
                    dev = f"/dev/video{idx}"
                    if not os.path.exists(dev):
                        raise SourceError(
                            f"Webcam device {dev} not found. Attach a camera (on WSL2, use usbipd) or use a video/stream URL."
                        )
                    raise SourceError(f"OpenCV could not open webcam index {idx}")
                return cap
            cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                raise SourceError(f"OpenCV could not open webcam index {idx}")
            return cap

        low = target.lower()
        is_network = low.startswith(("http://", "https://", "rtsp://", "rtsps://"))
        if is_network:
            cap = cv2.VideoCapture(target, cv2.CAP_FFMPEG)
            if cap.isOpened():
                return cap
            cap.release()
            if self._ffmpeg_bin:
                log.info("OpenCV could not open stream; falling back to ffmpeg pipe")
                ffcap = _FFmpegVideoCapture(target, self._ffmpeg_bin, self.cfg.target_height)
                if ffcap.isOpened():
                    return ffcap
                ffcap.release()
            raise SourceError("Could not open live video stream (OpenCV and ffmpeg failed)")

        cap = cv2.VideoCapture(target)
        if not cap.isOpened():
            raise SourceError("OpenCV could not open the resolved source")
        return cap

    def _video_loop(self) -> None:
        interval = 1.0 / max(self.cfg.capture_fps, 0.01)
        attempts = 0
        cap = None
        try:
            cap = self._open_capture()
            next_sample = time.monotonic()
            consecutive_fail = 0

            # For a finite file we pace replay by the file's own frame rate
            # rather than reading as fast as the disk allows. Without this a
            # 6-hour clip finishes in minutes, every run samples a different
            # set of frames, and timings cannot be compared between runs.
            src_fps = 0.0
            frame_idx = 0
            if self.is_file:
                try:
                    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
                except Exception:
                    src_fps = 0.0
                if not (src_fps > 0):
                    src_fps = 25.0
                    log.warning("file reports no FPS; assuming %.1f", src_fps)
                log.info("replaying file at %.2fx (source %.1f fps)",
                         self.cfg.replay_speed, src_fps)

            while not self._stop.is_set():
                ok, frame = cap.read()
                if ok and frame is not None:
                    self.latest_frame = frame

                if not ok:
                    consecutive_fail += 1
                    # A finite file simply ended.
                    if self.is_file:
                        log.info("input file exhausted")
                        self.ended.set()
                        return
                    if consecutive_fail < 3:
                        time.sleep(0.2)
                        continue
                    # Live manifests expire; re-resolve and reopen.
                    attempts += 1
                    if attempts > self.cfg.reconnect_max_attempts:
                        log.error("giving up after %d reconnect attempts",
                                  attempts)
                        self.ended.set()
                        return
                    backoff = self.cfg.reconnect_backoff_s * attempts
                    log.warning("stream read failed; re-resolving in %.1fs "
                                "(attempt %d)", backoff, attempts)
                    time.sleep(backoff)
                    try:
                        cap.release()
                    except Exception:
                        pass
                    try:
                        self._re_resolve()
                        cap = self._open_capture()
                        consecutive_fail = 0
                        log.info("reconnected (total %d)", self.reconnects)
                    except Exception as e:
                        log.warning("reconnect failed: %s", e)
                    continue

                consecutive_fail = 0
                attempts = 0

                if self.is_file:
                    # Stream time comes from the file, not the clock.
                    frame_idx += 1
                    stream_t = frame_idx / src_fps
                    target_wall = (self._t0
                                   + stream_t / max(self.cfg.replay_speed, 0.01))
                    delay = target_wall - time.monotonic()
                    if delay > 0:
                        # Sleep in slices so stop() stays responsive.
                        end = time.monotonic() + delay
                        while not self._stop.is_set():
                            remaining = end - time.monotonic()
                            if remaining <= 0:
                                break
                            time.sleep(min(0.05, remaining))
                    if stream_t < self._next_stream_sample:
                        continue
                    self._next_stream_sample = stream_t + interval
                    t_item = stream_t
                else:
                    # For live network streams (HLS/RTSP), pace frame reading so we don't
                    # blast through bursty network segments in milliseconds and freeze.
                    # Pacing at ~25fps gives a smooth live video feed without segment pauses.
                    time.sleep(0.033)
                    now = time.monotonic()
                    if now < next_sample:
                        continue
                    next_sample = now + interval
                    t_item = now - self._t0

                item = VideoItem(t=t_item, frame=frame)
                self.frames_captured += 1
                try:
                    self.video_q.put(item, timeout=1.0)
                except queue.Full:
                    # Consumer is behind. Dropping here is the capture-side
                    # face of backpressure; it is counted, never silent.
                    log.debug("video queue full; frame dropped at capture")
        except SourceError as exc:
            log.error("video capture error: %s", exc)
            self.error_message = str(exc)
            if self._on_error:
                self._on_error(self.error_message)
            self.ended.set()
        except Exception as exc:
            log.exception("video loop crashed")
            self.error_message = str(exc)
            if self._on_error:
                self._on_error(self.error_message)
            self.ended.set()
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    # -- audio ------------------------------------------------------------
    def _audio_loop(self) -> None:
        sr = self.cfg.audio_sample_rate
        bytes_per_chunk = int(sr * 2 * (self.cfg.vad_frame_ms / 1000.0))
        audio_frame_idx = 0
        frame_dur_s = self.cfg.vad_frame_ms / 1000.0
        audio_attempts = 0

        try:
            while not self._stop.is_set() and not self.ended.is_set():
                cmd = [
                    self._ffmpeg_bin or "ffmpeg", "-nostdin", "-loglevel", "error",
                    "-i", self._resolved,
                    "-vn", "-f", "s16le", "-acodec", "pcm_s16le",
                    "-ar", str(sr), "-ac", "1", "-",
                ]
                try:
                    self._ff = subprocess.Popen(
                        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                        bufsize=bytes_per_chunk * 4,
                    )
                except FileNotFoundError:
                    log.warning("ffmpeg unavailable; no audio")
                    return

                while not self._stop.is_set():
                    # Drain stdout continuously so ffmpeg never blocks on a full pipe.
                    buf = self._ff.stdout.read(bytes_per_chunk)
                    if not buf:
                        if self.is_file:
                            return
                        if self._ff.poll() is not None:
                            break
                        time.sleep(0.2)
                        continue

                    audio_attempts = 0
                    if len(buf) < bytes_per_chunk:
                        buf = buf + b"\x00" * (bytes_per_chunk - len(buf))
                    if self.is_file:
                        audio_frame_idx += 1
                        t_item = audio_frame_idx * frame_dur_s
                        target_wall = (self._t0
                                       + t_item / max(self.cfg.replay_speed, 0.01))
                        delay = target_wall - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                    else:
                        t_item = time.monotonic() - self._t0
                    item = AudioItem(t=t_item, pcm=buf)
                    try:
                        self.audio_q.put(item, timeout=0.5)
                    except queue.Full:
                        pass

                if self._ff and self._ff.poll() is None:
                    try:
                        self._ff.terminate()
                        self._ff.wait(timeout=2)
                    except Exception:
                        pass

                if self.is_file or self._stop.is_set() or self.ended.is_set():
                    return

                audio_attempts += 1
                if audio_attempts > self.cfg.reconnect_max_attempts:
                    log.warning("audio loop giving up after %d reconnect attempts",
                                audio_attempts)
                    return
                backoff = min(self.cfg.reconnect_backoff_s * audio_attempts, 15.0)
                log.warning("audio stream ended; restarting ffmpeg in %.1fs (attempt %d)",
                            backoff, audio_attempts)
                if self._stop.wait(timeout=backoff):
                    return
                try:
                    self._re_resolve()
                except Exception as e:
                    log.warning("audio manifest re-resolution failed: %s", e)
        except Exception:
            log.exception("audio loop crashed")
