---
title: MedSimplify Qwen-2.5-3B API
emoji: 🏥
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
---

# MedSimplify — Fine-Tuned Qwen-2.5-3B-Instruct (Med-EASi QLoRA)

Serves the fine-tuned **Qwen/Qwen2.5-3B-Instruct** LoRA adapter (`best_model`) trained on `cbasu/Med-EASi` with anti-leakage hygiene.

## Setup
Set the Space secret / variable **`HF_ADAPTER_REPO`** to your Hugging Face model repo ID containing `best_model` files (e.g., `your-username/qwen25-3b-medeasi-qlora`).
*(Alternatively, upload the `adapter_config.json`, `adapter_model.safetensors`, and tokenizer files directly into a `./best_model` folder in this Space.)*

## API Endpoint
- `api_name="simplify_text"` — accepts `(clinical_text: str, max_new_tokens: int = 160)` and returns the raw simplified text.
