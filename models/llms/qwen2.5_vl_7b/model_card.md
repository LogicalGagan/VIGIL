# Model Card: Qwen 2.5-VL 7B (Vision-Language Model)

## 1. Overview & Architecture
- **Model Name:** Qwen2.5-VL-7B-Instruct
- **Developer:** Alibaba Cloud / Qwen Team
- **Model Family:** Qwen Vision-Language Series
- **Parameters:** ~7.61 Billion (7B language backbone + 600M Vision Transformer)
- **Modalities:** Multi-image, Video stream chunks, Native text
- **Context Length:** Up to 32,768 tokens (handles long video context)
- **Visual Encoding:** Dynamic Resolution NaViT Vision Transformer with 2D-RoPE (Rotary Position Embeddings)

## 2. Role in VIGIL Architecture
In the VIGIL hierarchical perception framework, **Qwen 2.5-VL 7B** serves as the **Tier-2 On-Premises Enterprise VLM**:
- **Zero Data Leakage:** Fully hosted on-premises or private enterprise cloud (HIPAA / GDPR compliant).
- **Fine-Grained Video Scene Understanding:** Capable of reading text overlays, identifying fine vehicle license plates, observing micro-interactions (e.g. object handoffs, perimeter incursions).
- **Quantization Support:**
  - `bfloat16`: 15.2 GB VRAM (Full precision, datacenter GPU)
  - `AWQ 4-bit`: 5.8 GB VRAM (Dual RTX 3060 or single RTX 3080/4090)
  - `GGUF Q4_K_M`: 4.9 GB system RAM (Local offload)

## 3. Recommended Inference Parameters
```yaml
temperature: 0.2
top_p: 0.8
repetition_penalty: 1.05
max_new_tokens: 256
min_pixels: 3136       # 56x56
max_pixels: 12845056   # Dynamic high-resolution bounding
```

## 4. Hardware Sizing
- **Datacenter Deployment:** 1x NVIDIA A10G / L4 (24GB VRAM) or A100.
- **Workstation Deployment:** 1x NVIDIA RTX 4080 (16GB) or RTX 3090 (24GB).
- **Throughput:** ~12-18 video chunks/sec under batching with vLLM engine.
