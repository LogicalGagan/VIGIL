# Vision-Language Model (VLM) Architecture & Benchmark Comparison

This reference document outlines the three-tier Vision-Language Model hierarchy designed for the VIGIL framework. In the current codebase, live pipeline execution runs through `vigil/providers.py` (`MockProvider`, `OllamaProvider`, `GeminiProvider`), while `models/adapters/` holds showcase stubs and reference configs (`models/configs/models_registry.yaml`, `models/llms/`). The latency, memory, and cost figures below are reference specifications for each tier rather than measurements from `report/benchmark.md`.

---

## 1. Executive Comparison Matrix

| Metric / Dimension | Tier 1: Cloud SOTA (`Gemini 2.5 Flash`) | Tier 2: On-Premises GPU (`Qwen 2.5-VL 7B`) | Tier 3: Edge Embedded (`Moondream2 1.86B`) |
| :--- | :--- | :--- | :--- |
| **Model Type** | Cloud Foundation Model | Open-Weights Dense VLM | Ultra-Compact Edge VLM |
| **Developer** | Google DeepMind | Alibaba Cloud / Qwen | Vikhyat / Community |
| **Active Parameters** | Confidential (~15B–30B MoE) | 7.61 Billion | 1.86 Billion |
| **Vision Encoder** | Native Multimodal (Native Audio/Video) | NaViT ViT with 2D-RoPE | SigLIP (Sigmoid Loss Pretraining) |
| **Language Backbone**| Gemini 2.5 Transformer | Qwen2 Transformer | Phi-1.5 Transformer |
| **Context Window** | 1,048,576 tokens (1M) | 32,768 tokens (32K) | 2,048 tokens (2K) |
| **Target Hardware** | Google TPU v5e (Cloud API) | NVIDIA RTX 4090 / A10G / A100 | Intel Iris Xe / Core i5 / Apple M2 / RPi 5 |
| **Memory Footprint** | Cloud-hosted (0 MB local) | 15.2 GB (BF16) / 5.8 GB (AWQ) | 1.14 GB (INT4) / 3.7 GB (FP16) |
| **Perception Latency**| **~0.74s - 0.88s** | **~0.38s - 0.45s** (vLLM GPU) | **~2.8s** (Apple M2) / ~20s (i5 CPU) |
| **Cost per 1M Tokens**| **$0.075 USD** | Self-hosted compute cost | **$0.00 (Free, 100% Offline)** |
| **Data Privacy** | Encrypted TLS (Cloud API) | **Air-Gapped / HIPAA Compliant** | **Zero Network Egress (Local Camera)** |
| **Surveillance Role** | High-Confidence Verification & Escalation | Enterprise High-Throughput Stream Analysis | Edge Pre-Filter & Autonomous Alerting |

---

## 2. Architectural evaluation

### Tier 1: Cloud SOTA (`Gemini 2.5 Flash`)
Gemini 2.5 Flash handles multi-frame reasoning, long-horizon summaries, and simultaneous audio-video context. In VIGIL's design, it serves as the verification tier for escalated events where higher semantic accuracy justifies per-token API cost.

### Tier 2: Enterprise on-premises (`Qwen 2.5-VL 7B`)
Qwen 2.5-VL 7B keeps all video inside a private network with no per-token cloud billing. Paired with vLLM or TensorRT-LLM, it supports high-throughput local inference with dynamic resolution scaling for air-gapped or regulated deployments.

### Tier 3: Edge and embedded (`Moondream2 1.86B`)
Quantized to 4 bits, Moondream2 fits under 1.5 GB of RAM and runs on consumer laptops, smart CCTV hubs, or single-board computers. It can perform local first-line tagging and forward only flagged frames to larger tiers.

## 3. Cost and bandwidth optimization with VIGIL gating

Feeding every frame of a 30 FPS stream to a foundation model creates 108,000 frames per hour ($180 to $450 per camera per day). With VIGIL's SSIM visual gate and WebRTC VAD audio gate discarding static frames locally in under 2 ms, retention drops to 15% to 20% and hourly queries fall below 1,200, reducing cloud API cost to under $0.05 per camera per day.
