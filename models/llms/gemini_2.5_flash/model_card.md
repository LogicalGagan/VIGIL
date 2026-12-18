# Model Card: Gemini 2.5 Flash (Cloud Foundation VLM)

## 1. Overview & Architecture
- **Model Name:** Gemini 2.5 Flash
- **Developer:** Google DeepMind
- **Model Family:** Gemini Multimodal Foundation Series
- **Modalities:** Native multimodal from ground-up (Interleaved Video, Audio, Image, Text)
- **Context Length:** 1,000,000+ tokens
- **Inference Latency:** Sub-second response time (~0.7s - 0.9s per video chunk)

## 2. Role in VIGIL Architecture
In the VIGIL framework, **Gemini 2.5 Flash** acts as the **Tier-1 Cloud Foundation & Complex Reasoning Engine**:
- **High-Order Semantic Analysis:** Handles complex reasoning such as identifying causality ("Is the bag left unattended intentionally or accidentally?"), license plate recognition under motion blur, and synthesizing long-horizon event summaries.
- **Cross-Modal Escalation:** When VIGIL's acoustic gate (VAD / loudness burst) triggers an escalation event, high-resolution keyframes are escalated to Gemini 2.5 Flash for authoritative scene verification.
- **Cost Effectiveness:** Priced at $0.075 / million input tokens, allowing 24/7 intelligent surveillance analysis with VIGIL's gating at under pennies per day.

## 3. Configuration & Authentication
- **Environment Variable:** `GEMINI_API_KEY`
- **SDK Support:** `google-genai` / `google-generativeai` / REST API
- **Default Prompt Strategy:** Structured JSON output with temporal anchors, object coordinates, and confidence levels.
