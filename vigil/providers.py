"""Model backends behind one async interface.

The project targets black-box APIs: the only levers are what we send and how
often. That constraint is the research setting, so the interface deliberately
exposes nothing but text in, text out, and the provider's own token counts.

  MockProvider    no network. Deterministic. Used by tests and by anyone
                  developing the pipeline without burning quota.
  OllamaProvider  local vision model. Free, slower, good for long runs.
  GeminiProvider  the real measurement target. usageMetadata is where every
                  token number in the results comes from.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass

log = logging.getLogger("vigil.providers")


@dataclass
class Completion:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    error: str | None = None


class ProviderError(RuntimeError):
    pass


class FatalProviderError(ProviderError):
    """Non-retryable client/auth error (HTTP 400, 401, 403, 404)."""


class RateLimitError(ProviderError):
    """Raised on HTTP 429 or transient 5xx so the pipeline can back off."""

    def __init__(self, message: str, retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


def _parse_retry_after(resp) -> float | None:
    """Extract Retry-After seconds from HTTP headers or Gemini error details."""
    raw = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
    if raw:
        try:
            return max(float(raw.strip()), 0.0)
        except ValueError:
            pass
    try:
        data = resp.json()
        details = data.get("error", {}).get("details", [])
        for item in details:
            delay = item.get("retryDelay")
            if isinstance(delay, str):
                m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)s\s*$", delay)
                if m:
                    return max(float(m.group(1)), 0.0)
    except Exception:
        pass
    return None


def _make_async_client(timeout_s: float):
    import httpx
    timeout = httpx.Timeout(float(timeout_s), connect=10.0)
    limits = httpx.Limits(max_keepalive_connections=10, max_connections=20)
    return httpx.AsyncClient(timeout=timeout, limits=limits)


class BaseProvider:
    name = "base"

    async def describe(self, prompt: str, images: list[str]) -> Completion:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


class MockProvider(BaseProvider):
    name = "mock"

    def __init__(self, cfg=None, latency: float = 0.15, seed: int = 0):
        self.cfg = cfg
        self.latency = latency
        self.seed = seed
        self.calls = 0

    def _analyze_actual_frames(self, images: list[str]) -> str | None:
        """Extract real computer vision insights from the chunk's frames."""
        if not images:
            return None
        try:
            import base64
            import cv2
            import numpy as np

            decoded = []
            for img_b64 in images[-2:]:
                raw = base64.b64decode(img_b64)
                arr = np.frombuffer(raw, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    decoded.append(img)

            if not decoded:
                return None

            last = decoded[-1]
            h, w, _ = last.shape
            gray = cv2.cvtColor(last, cv2.COLOR_BGR2GRAY)
            mean_b = float(np.mean(gray))
            lighting = "bright daylight" if mean_b > 135 else (
                "moderate ambient light" if mean_b > 65 else "dim / night scene"
            )

            if len(decoded) >= 2:
                prev_gray = cv2.cvtColor(decoded[0], cv2.COLOR_BGR2GRAY)
                diff = cv2.absdiff(prev_gray, gray)
                _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                motion_px = cv2.countNonZero(thresh)
                ratio = motion_px / float(w * h)

                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                sig = [c for c in contours if cv2.contourArea(c) > 120]

                if ratio > 0.12:
                    regions = []
                    for c in sig[:3]:
                        x, y, cw, ch = cv2.boundingRect(c)
                        rx = "left" if x < w / 3 else ("center" if x < 2 * w / 3 else "right")
                        ry = "upper" if y < h / 3 else ("mid" if y < 2 * h / 3 else "lower")
                        regions.append(f"{ry}-{rx}")
                    region_str = ", ".join(dict.fromkeys(regions)) if regions else "broad frame"
                    return f"Significant movement detected ({ratio * 100:.1f}% scene change) in {region_str}. {lighting.capitalize()}."
                elif ratio > 0.025:
                    return f"Active motion observed ({ratio * 100:.1f}% change, {len(sig)} dynamic object{'s' if len(sig) != 1 else ''}). {lighting.capitalize()}."
                elif ratio > 0.003:
                    return f"Subtle motion in view ({ratio * 100:.2f}% shift). View remains largely stable under {lighting}."
                else:
                    return f"Stable scene; no significant visual movement detected. Scene under {lighting}."
            else:
                return f"Stream active ({w}x{h}). Ambient illumination: {lighting}."
        except Exception:
            return None

    async def describe(self, prompt: str, images: list[str]) -> Completion:
        t0 = time.monotonic()
        await asyncio.sleep(self.latency)
        self.calls += 1

        # Run OpenCV frame analysis when frames decode; report absence deterministically
        text = self._analyze_actual_frames(images)
        if not text:
            text = "No decodable video frames in chunk."

        # Rough but stable token proxy: ~4 chars/token, ~258 tokens per image.
        tokens_in = len(prompt) // 4 + 258 * len(images)
        return Completion(text=text, tokens_in=tokens_in,
                          tokens_out=max(len(text) // 4, 1),
                          latency_s=time.monotonic() - t0)


class OllamaProvider(BaseProvider):
    name = "ollama"

    def __init__(self, cfg):
        self.cfg = cfg
        self._client = _make_async_client(cfg.request_timeout_s)

    async def describe(self, prompt: str, images: list[str]) -> Completion:
        import httpx
        t0 = time.monotonic()
        payload = {
            "model": self.cfg.ollama_model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": getattr(self.cfg, "ollama_keep_alive", "10m"),
            "options": {
                "temperature": float(getattr(self.cfg, "temperature", 0.2)),
                "num_predict": int(getattr(self.cfg, "max_output_tokens", 256)),
                "num_ctx": int(getattr(self.cfg, "ollama_num_ctx", 4096)),
            },
        }
        if images:
            payload["images"] = images
        url = f"{self.cfg.ollama_host.rstrip('/')}/api/generate"
        try:
            r = await self._client.post(url, json=payload)
        except httpx.TimeoutException as e:
            raise ProviderError(f"ollama timeout: {e}") from e
        except Exception as e:
            raise ProviderError(f"ollama unreachable: {e}") from e
        if r.status_code in (429, 500, 502, 503, 504):
            raise RateLimitError(
                f"ollama HTTP {r.status_code}",
                retry_after_s=_parse_retry_after(r),
            )
        if r.status_code in (400, 401, 403, 404):
            raise FatalProviderError(f"ollama HTTP {r.status_code}: {r.text[:200]}")
        if r.status_code >= 400:
            raise ProviderError(f"ollama HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        return Completion(
            text=(data.get("response") or "").strip(),
            tokens_in=int(data.get("prompt_eval_count") or 0),
            tokens_out=int(data.get("eval_count") or 0),
            latency_s=time.monotonic() - t0,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class GeminiProvider(BaseProvider):
    name = "gemini"

    def __init__(self, cfg):
        if not cfg.gemini_api_key:
            raise ProviderError("GEMINI_API_KEY is not set")
        self.cfg = cfg
        self._client = _make_async_client(cfg.request_timeout_s)
        self._url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{cfg.gemini_model}:generateContent"
        )

    async def describe(self, prompt: str, images: list[str]) -> Completion:
        import httpx
        t0 = time.monotonic()
        parts: list[dict] = [{"text": prompt}]
        for b64 in images:
            parts.append({"inlineData": {"mimeType": "image/jpeg",
                                         "data": b64}})
        gen_cfg: dict = {
            "temperature": float(getattr(self.cfg, "temperature", 0.2)),
            "maxOutputTokens": int(getattr(self.cfg, "max_output_tokens", 256)),
        }
        model_l = (self.cfg.gemini_model or "").lower()
        is_gen3_plus = model_l.startswith(("gemini-3", "gemini-4", "gemini-helium"))
        thinking_level = (getattr(self.cfg, "gemini_thinking_level", "") or "").strip().lower()
        if thinking_level and thinking_level != "none" and is_gen3_plus:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
        media_res = (getattr(self.cfg, "gemini_media_resolution", "") or "").strip().upper()
        if media_res and images and is_gen3_plus:
            gen_cfg["mediaResolution"] = media_res

        body = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        try:
            r = await self._client.post(
                self._url, json=body,
                headers={"x-goog-api-key": self.cfg.gemini_api_key},
            )
        except httpx.TimeoutException as e:
            raise ProviderError(f"gemini timeout: {e}") from e
        except Exception as e:
            raise ProviderError(f"gemini unreachable: {e}") from e

        if r.status_code in (429, 500, 502, 503, 504):
            raise RateLimitError(
                f"gemini HTTP {r.status_code}",
                retry_after_s=_parse_retry_after(r),
            )
        if r.status_code in (400, 401, 403, 404):
            raise FatalProviderError(f"gemini HTTP {r.status_code}: {r.text[:300]}")
        if r.status_code >= 400:
            raise ProviderError(f"gemini HTTP {r.status_code}: {r.text[:300]}")

        try:
            data = r.json()
        except Exception as e:
            raise ProviderError(f"gemini returned invalid JSON: {e}") from e
        text = ""
        try:
            cand = data["candidates"][0]
            cand_parts = cand["content"]["parts"]
            answer_parts = [p for p in cand_parts if not p.get("thought")]
            chosen = answer_parts if answer_parts else cand_parts
            text = "".join(p.get("text", "") for p in chosen).strip()
        except (KeyError, IndexError, TypeError):
            block = (data.get("promptFeedback") or {}).get("blockReason")
            log.warning("unexpected gemini response (block=%s): %s",
                        block, json.dumps(data)[:300])
        usage = data.get("usageMetadata", {}) or {}
        return Completion(
            text=text,
            tokens_in=int(usage.get("promptTokenCount") or 0),
            tokens_out=int(usage.get("candidatesTokenCount") or 0),
            latency_s=time.monotonic() - t0,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class VllmProvider(BaseProvider):
    """OpenAI-compatible vLLM vision provider (for Qwen2.5-VL and similar servers)."""

    name = "vllm"

    def __init__(self, cfg):
        self.cfg = cfg
        self._client = _make_async_client(cfg.request_timeout_s)
        self._url = f"{cfg.vllm_endpoint.rstrip('/')}/chat/completions"

    async def describe(self, prompt: str, images: list[str]) -> Completion:
        import httpx
        t0 = time.monotonic()
        content: list[dict] = [{"type": "text", "text": prompt}]
        for b64 in images:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        payload = {
            "model": self.cfg.vllm_model,
            "messages": [{"role": "user", "content": content}],
            "temperature": float(getattr(self.cfg, "temperature", 0.2)),
            "max_tokens": int(getattr(self.cfg, "max_output_tokens", 256)),
        }
        headers = {"Authorization": f"Bearer {self.cfg.vllm_api_key}"}
        try:
            r = await self._client.post(self._url, json=payload, headers=headers)
        except httpx.TimeoutException as e:
            raise ProviderError(f"vllm timeout: {e}") from e
        except Exception as e:
            raise ProviderError(f"vllm unreachable: {e}") from e
        if r.status_code in (429, 500, 502, 503, 504):
            raise RateLimitError(
                f"vllm HTTP {r.status_code}",
                retry_after_s=_parse_retry_after(r),
            )
        if r.status_code in (400, 401, 403, 404):
            raise FatalProviderError(f"vllm HTTP {r.status_code}: {r.text[:300]}")
        if r.status_code >= 400:
            raise ProviderError(f"vllm HTTP {r.status_code}: {r.text[:300]}")

        data = r.json()
        text = ""
        try:
            text = (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError):
            pass
        usage = data.get("usage", {}) or {}
        return Completion(
            text=text,
            tokens_in=int(usage.get("prompt_tokens") or 0),
            tokens_out=int(usage.get("completion_tokens") or 0),
            latency_s=time.monotonic() - t0,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def make_provider(cfg) -> BaseProvider:
    name = (cfg.provider or "mock").lower()
    if name == "gemini":
        return GeminiProvider(cfg)
    if name == "ollama":
        return OllamaProvider(cfg)
    if name == "vllm":
        return VllmProvider(cfg)
    if name == "mock":
        env = os.environ.get("VIGIL_ENV", "").strip().lower()
        default_allow = "false" if env == "production" else "true"
        allow_mock = os.environ.get("VIGIL_ALLOW_MOCK", default_allow).strip().lower() in ("1", "true", "yes")
        if not allow_mock:
            raise ProviderError("mock provider is disabled in production or when VIGIL_ALLOW_MOCK=false")
        return MockProvider(cfg)
    raise ProviderError(f"unknown provider: {cfg.provider}")
