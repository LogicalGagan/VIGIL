"""
Base Model Adapter Interface for VIGIL Perception Engine.
Decouples upstream stream ingestion and downstream filtering from the underlying VLM backend.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Dict, Any, List

@dataclass
class PerceptionResult:
    """Standardized output schema across all VLM models."""
    description: str
    confidence: float
    detected_objects: List[str]
    latency_seconds: float
    token_usage: Dict[str, int]
    raw_response: Optional[Dict[str, Any]] = None

class BaseModelAdapter(ABC):
    """Abstract interface that every Vision-Language Model adapter must implement."""

    def __init__(self, model_id: str, config: Optional[Dict[str, Any]] = None):
        self.model_id = model_id
        self.config = config or {}

    @abstractmethod
    def health_check(self) -> bool:
        """Verify endpoint connectivity and model availability."""
        pass

    @abstractmethod
    def analyze_frame(
        self,
        frame_bytes: bytes,
        prompt: str,
        context_history: Optional[List[str]] = None
    ) -> PerceptionResult:
        """
        Analyze a single video keyframe or chunk with optional temporal memory context.
        """
        pass
