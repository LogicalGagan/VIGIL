"""
VIGIL Model Adapters Package
Showcases the unified model perception interfaces across Cloud, On-Premise GPU, and Edge tiers.
"""

from .base_adapter import BaseModelAdapter, PerceptionResult
from .qwen_adapter import QwenVLAdapter
from .moondream_adapter import MoondreamAdapter
from .gemini_adapter import GeminiAdapter

__all__ = [
    "BaseModelAdapter",
    "PerceptionResult",
    "QwenVLAdapter",
    "MoondreamAdapter",
    "GeminiAdapter",
]
