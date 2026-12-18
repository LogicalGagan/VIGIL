"""
Qwen 2.5-VL Model Adapter (Enterprise On-Premises Tier).
Connects to an OpenAI-compatible vLLM /v1/chat/completions endpoint.
"""

import base64
import time
from typing import Any, Dict, List, Optional

import httpx

from .base_adapter import BaseModelAdapter, PerceptionResult


class QwenVLAdapter(BaseModelAdapter):
    """Adapter for Qwen2.5-VL via OpenAI-compatible ChatCompletions API."""

    def __init__(
        self,
        endpoint_url: str = "http://localhost:8000/v1",
        model_id: str = "qwen2.5-vl-7b-instruct",
        api_key: str = "EMPTY",
        timeout_s: float = 60.0,
    ):
        super().__init__(model_id=model_id)
        self.endpoint_url = endpoint_url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.Client(timeout=timeout_s)

    def health_check(self) -> bool:
        """Check if the OpenAI-compatible vLLM endpoint is reachable."""
        try:
            resp = self._client.get(
                f"{self.endpoint_url}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def analyze_frame(
        self,
        frame_bytes: bytes,
        prompt: str,
        context_history: Optional[List[str]] = None,
    ) -> PerceptionResult:
        start_t = time.monotonic()
        full_prompt = prompt
        if context_history:
            ctx = "\n".join(f"- {item}" for item in context_history)
            full_prompt = f"Context:\n{ctx}\n\n{prompt}"

        content: List[Dict[str, Any]] = [{"type": "text", "text": full_prompt}]
        if frame_bytes:
            b64_img = base64.b64encode(frame_bytes).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
            })

        payload = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 256,
        }
        resp = self._client.post(
            f"{self.endpoint_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"vLLM HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        text = ""
        try:
            text = (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError):
            pass

        usage = data.get("usage", {}) or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

        return PerceptionResult(
            description=text,
            confidence=1.0 if text else 0.0,
            detected_objects=[],
            latency_seconds=time.monotonic() - start_t,
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
            raw_response=data,
        )
