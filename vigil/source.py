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
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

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


class StreamSource:
    """Threaded capture with automatic re-resolution of expired manifests."""

    def __init__(self, url: str, cfg, with_audio: bool = True):
        self.url = url
        self.cfg = cfg
        self._ffmpeg_bin = find_ffmpeg()
        self.with_audio = with_audio and self._ffmpeg_bin is not None
        if with_audio and not self.with_audio:
            log.warning("ffmpeg not found on PATH; running video-only")

        self.video_q: "queue.Queue[VideoItem]" = queue.Queue(maxsize=120)
        self.audio_q: "queue.Queue[AudioItem]" = queue.Queue(maxsize=400)

        self._stop = threading.Event()
        self._t0: Optional[float] = None
        self._threads: list[threading.Thread] = []
        self._ff: Optional[subprocess.Popen] = None
        self._resolved: Optional[str] = None
        self.is_file = os.path.exists(url)

        self.frames_captured = 0
        self.reconnects = 0
        self._next_stream_sample = 0.0
        self.ended = threading.Event()   # set when a finite file runs out
        self.latest_frame: Optional[np.ndarray] = None

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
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
    def _open_capture(self) -> cv2.VideoCapture:
        target = int(self._resolved) if self._resolved.isdigit() else self._resolved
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
                        self._resolved = resolve_url(self.url,
                                                     self.cfg.target_height)
                        cap = self._open_capture()
                        self.reconnects += 1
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
        except Exception:
            log.exception("video loop crashed")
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
                self._stop.wait(timeout=backoff)
        except Exception:
            log.exception("audio loop crashed")
