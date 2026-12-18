# Model Card: Moondream2 (Edge Lightweight VLM)

## 1. Overview & Architecture
- **Model Name:** Moondream2
- **Developer:** Vikhyat / Open Source Community
- **Model Family:** Ultra-Lightweight Vision-Language Foundation Model
- **Parameters:** ~1.86 Billion parameters
- **Vision Backbone:** SigLIP (Sigmoid Loss for Language-Image Pre-Training) image encoder
- **Language Backbone:** Phi-1.5 optimized transformer decoder
- **Model Footprint:** ~1.1 GB in INT4 GGUF / 3.7 GB in FP16

## 2. Role in VIGIL Architecture
In the VIGIL framework, **Moondream2** serves as the **Tier-3 Edge / Embedded Perception Engine**:
- **Fully Offline Autonomous Operation:** Zero internet connection required; completely functions on isolated smart surveillance cameras or edge NVRs.
- **Ultra-Low Memory Footprint:** Runs comfortably in ~1.5 GB total RAM, leaving remaining compute for video ingestion and OS services.
- **Fast Event Triaging:** Rapidly detects presence of persons, animals, unusual movement, or fire/smoke hazards before escalating complex queries up the hierarchy.

## 3. Recommended Edge Profile
```yaml
execution_backend: "ollama" # or llama.cpp / onnxruntime-genai
model_tag: "moondream:latest"
quantization: "Q4_K_M"
context_window: 2048
prompt_template: "Describe the activity, key subjects, and any unusual changes in this surveillance video frame."
```

## 4. Hardware Sizing
- **Target Systems:** Single-board computers (Raspberry Pi 5, Jetson Orin Nano), standard laptops with integrated graphics (Intel Iris Xe, AMD Radeon 780M), smart NVR edge appliances.
- **Power Envelope:** 15W - 35W TDP, ideal for solar or battery-backed field surveillance poles.
