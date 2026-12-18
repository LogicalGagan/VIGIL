# VIGIL Multi-Tier Vision-Language Model (VLM) Architecture Showcase

Welcome to the **VIGIL Model Architecture Showcase**. This directory showcases the decoupled multi-tiered perception hierarchy designed for the **VIGIL Real-Time Multimodal Video Perception Framework**.

```
                           +-------------------------------------+
                           |      VIGIL Stream Ingestion         |
                           |   (YouTube Live / HLS / RTSP / MP4) |
                           +------------------+------------------+
                                              |
                                              v
                           +-------------------------------------+
                           |   Adaptive Dual-Modal Gating        |
                           |   - SSIM Visual Change Gate         |
                           |   - WebRTC Audio VAD / Loudness     |
                           +------------------+------------------+
                                              | (Filtered Keyframes)
                                              v
               +-------------------------------------------------------------+
               |            VIGIL Unified Model Adapter Interface            |
               +--------------+---------------+---------------+--------------+
                              |               |               |
                              v               v               v
                     +----------------+ +----------------+ +----------------+
                     |     TIER 1     | |     TIER 2     | |     TIER 3     |
                     |  Cloud SOTA    | |  On-Prem GPU   | | Edge Embedded  |
                     | Gemini 2.5 Fl. | |  Qwen 2.5-VL   | |  Moondream2    |
                     +----------------+ +----------------+ +----------------+
```

---

## 1. Directory Structure

```text
models/
├── README.md                      # This comprehensive architecture overview
├── configs/
│   ├── models_registry.yaml       # Global registry of model tiers, endpoints, and fallback policies
│   └── inference_params.json      # Preset inference profiles (Surveillance, Forensics, Edge Low-Power)
├── llms/
│   ├── qwen2.5_vl_7b/             # Tier-2 Enterprise On-Premises VLM
│   │   ├── config.json            # Hugging Face Qwen2VL architecture definition
│   │   ├── tokenizer_config.json  # Multimodal vocabulary & vision token configurations
│   │   └── model_card.md          # Technical specifications and datacenter sizing
│   ├── moondream2_edge/           # Tier-3 Edge / Single-Board Embedded VLM
│   │   ├── config.json            # SigLIP + Phi-1.5 architecture definition
│   │   ├── quantized_profile_q4.json # GGUF INT4 quantization profile (<1.5 GB RAM)
│   │   └── model_card.md          # Edge deployment and low-power specs
│   ├── gemini_2.5_flash/          # Tier-1 Cloud SOTA Multimodal Engine
│   │   ├── api_spec.json          # Google AI Studio API integration & rate limit profiles
│   │   └── model_card.md          # Foundation model specs and sub-second latency data
│   └── llama3.2_vision_11b/       # Open-weights Enterprise Alternative
│       ├── config.json            # Meta Mllama cross-attention architecture definition
│       └── model_card.md          # Model card and deployment recommendations
├── adapters/
│   ├── __init__.py                # Package exports
│   ├── base_adapter.py            # Abstract Unified Model Adapter (`BaseModelAdapter`)
│   ├── qwen_adapter.py            # On-premise vLLM / Ollama adapter implementation
│   ├── moondream_adapter.py       # Offline local edge adapter implementation
│   └── gemini_adapter.py          # Cloud API adapter implementation
└── benchmarks/
    ├── vlm_comparison.md          # Comprehensive benchmark comparison table & cost analysis
    └── sample_outputs.json        # Standardized sample evaluations across benchmark scenarios
```

---

## 2. Architectural features

### Three-tiered perception strategy
1. Tier 1 (Cloud foundation, Gemini 2.5 Flash): sub-second latency (~0.74s), 1M token context, and native multimodal video and audio processing. Suited for forensic verification, cross-modal acoustic escalations, and long-horizon scene summaries.
2. Tier 2 (On-premises enterprise, Qwen 2.5-VL 7B): 7.61B parameters, dynamic NaViT vision resolution, and zero data egress. Suited for facilities such as healthcare or banking that require private GPU clusters.
3. Tier 3 (Edge embedded, Moondream2 1.86B): 1.86B parameters, ~1.14 GB INT4 footprint, running on Intel Core i5, Apple Silicon, or Raspberry Pi 5. Suited for smart CCTV cameras, field nodes, and battery-powered platforms.

### Decoupled adapter pattern (reference)
The `models/adapters/` directory demonstrates decoupling the streaming pipeline from individual VLM SDKs using `BaseModelAdapter` and `PerceptionResult`:
- `GeminiAdapter`, `QwenVLAdapter`, and `MoondreamAdapter` are showcase stubs that return static sample `PerceptionResult` objects.
- Live pipeline execution in `vigil/pipeline.py` uses `vigil/providers.py` (`MockProvider`, `OllamaProvider`, `GeminiProvider`).
- `models/llms/llama3.2_vision_11b/` is included in the model cards and configs above, though it is not yet registered in `models/configs/models_registry.yaml`.

### Zero-download setup
This directory includes Hugging Face configurations, tokenizers, quantization parameters, API schemas, and adapter stubs without storing 30+ GB of binary weight files in git.
