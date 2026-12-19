"""
Gemini 2.5 Flash Model Adapter (Cloud Foundation SOTA Tier).
Connects to Google Gemini REST API for multimodal reasoning.
"""

import base64
import os
import time
from typing import Any, Dict, List, Optional

import httpx

from .base_adapter import BaseModelAdapter, PerceptionResult


class GeminiAdapter(BaseModelAdapter):
    """Adapter for Google Gemini REST generateContent endpoint."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_id: str = "gemini-4-hydrogen",
        timeout_s: float = 60.0,
    ):
        super().__init__(model_id=model_id)
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.timeout_s = timeout_s
        self._url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_id}:generateContent"
        )
        self._client = httpx.Client(timeout=self.timeout_s)

    def health_check(self) -> bool:
        """Verify API key configuration."""
        return bool(self.api_key)

    def analyze_frame(
        self,
        frame_bytes: bytes,
        prompt: str,
        context_history: Optional[List[str]] = None,
    ) -> PerceptionResult:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")

        start_t = time.monotonic()
        full_prompt = prompt
        if context_history:
            ctx = "\n".join(f"- {item}" for item in context_history)
            full_prompt = f"Context:\n{ctx}\n\n{prompt}"

        parts: List[Dict[str, Any]] = [{"text": full_prompt}]
        if frame_bytes:
            b64_img = base64.b64encode(frame_bytes).decode("ascii")
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64_img}})

        gen_cfg: Dict[str, Any] = {"temperature": 0.2, "maxOutputTokens": 256}
        if self.model_id.lower().startswith(("gemini-3", "gemini-4", "gemini-helium")):
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "low"}
            if frame_bytes:
                gen_cfg["mediaResolution"] = "MEDIA_RESOLUTION_MEDIUM"

        body = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        resp = self._client.post(
            self._url,
            json=body,
            headers={"x-goog-api-key": self.api_key},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        text = ""
        try:
            cand = data["candidates"][0]
            cand_parts = cand["content"]["parts"]
            answer_parts = [p for p in cand_parts if not p.get("thought")]
            chosen = answer_parts if answer_parts else cand_parts
            text = "".join(p.get("text", "") for p in chosen).strip()
        except (KeyError, IndexError, TypeError):
            pass

        usage = data.get("usageMetadata", {}) or {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        completion_tokens = int(usage.get("candidatesTokenCount") or 0)
        total_tokens = int(usage.get("totalTokenCount") or (prompt_tokens + completion_tokens))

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
