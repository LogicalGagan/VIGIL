"""
Moondream2 Model Adapter (Edge Lightweight Tier).
Connects to local Ollama /api/generate endpoint for edge vision processing.
"""

import base64
import time
from typing import Any, Dict, List, Optional

import httpx

from .base_adapter import BaseModelAdapter, PerceptionResult


class MoondreamAdapter(BaseModelAdapter):
    """Adapter for Moondream2 via Ollama /api/generate."""

    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        model_id: str = "moondream:latest",
        timeout_s: float = 60.0,
    ):
        super().__init__(model_id=model_id)
        self.ollama_url = ollama_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout_s)

    def health_check(self) -> bool:
        """Verify Ollama service is reachable."""
        try:
            resp = self._client.get(f"{self.ollama_url}/api/tags")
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

        payload: Dict[str, Any] = {
            "model": self.model_id,
            "prompt": full_prompt,
            "stream": False,
        }
        if frame_bytes:
            payload["images"] = [base64.b64encode(frame_bytes).decode("ascii")]

        resp = self._client.post(f"{self.ollama_url}/api/generate", json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        text = (data.get("response") or "").strip()
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)

        return PerceptionResult(
            description=text,
            confidence=1.0 if text else 0.0,
            detected_objects=[],
            latency_seconds=time.monotonic() - start_t,
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            raw_response=data,
        )
