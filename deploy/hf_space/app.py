import os
import traceback
import spaces
import torch
import gradio as gr
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
ADAPTER_REPO = os.environ.get("HF_ADAPTER_REPO", "").strip()
LOCAL_ADAPTER_DIR = "./best_model"
MAX_NEW_TOKENS_DEFAULT = int(os.environ.get("MAX_NEW_TOKENS", "160"))

# Pick local ./best_model if uploaded inside the Space; otherwise load from HF Hub repo
ADAPTER_SOURCE = (
    LOCAL_ADAPTER_DIR
    if os.path.exists(os.path.join(LOCAL_ADAPTER_DIR, "adapter_config.json"))
    else ADAPTER_REPO
)

if not ADAPTER_SOURCE:
    raise RuntimeError(
        "No LoRA adapter configured! Either upload your best_model files into ./best_model "
        "in this Space, or set the HF_ADAPTER_REPO environment variable (e.g. username/qwen25-3b-medeasi-qlora)."
    )

# Pre-download both repos on CPU at startup so @spaces.GPU calls never burn GPU quota downloading weights
print(f"Pre-downloading base model: {BASE_MODEL_ID}", flush=True)
BASE_LOCAL = snapshot_download(BASE_MODEL_ID)
ADAPTER_LOCAL = (
    ADAPTER_SOURCE
    if os.path.isdir(ADAPTER_SOURCE)
    else snapshot_download(ADAPTER_SOURCE)
)

print(f"Loading tokenizer from: {ADAPTER_LOCAL}", flush=True)
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_LOCAL)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading base model on CPU...", flush=True)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_LOCAL,
    dtype=torch.bfloat16,
    device_map={"": "cpu"},
)

print("Attaching & merging LoRA adapter on CPU (avoids ZeroGPU CUDA startup crash)...", flush=True)
# Explicit device="cpu" prevents spaces/zero/torch/patching.py from invoking CUDA during safe_load_file
peft_model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_LOCAL,
    device_map={"": "cpu"},
    torch_device="cpu",
)
model = peft_model.merge_and_unload()
model.eval()
print("Merged Qwen-2.5-3B-Instruct ready on CPU RAM — ZeroGPU will run fast CUDA inference!", flush=True)


def format_prompt_utils(expert_text: str) -> str:
    """Exact prompt format matching utils.py used during Qwen-2.5-3B QLoRA training."""
    return (
        "Simplify the following medical text for a patient without adding extra information. "
        "Output only the simplified text.\n\n"
        f"Medical text: {expert_text}\nSimplified:"
    )


@spaces.GPU(duration=60)
def simplify_text(clinical_text: str, max_new_tokens: int = MAX_NEW_TOKENS_DEFAULT) -> str:
    text = (clinical_text or "").strip()
    if not text:
        return ""
    max_tokens = max(16, min(int(max_new_tokens or MAX_NEW_TOKENS_DEFAULT), 256))
    try:
        model.to("cuda")
        prompt = format_prompt_utils(text)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to("cuda")
        input_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        return tokenizer.decode(outputs[0, input_len:], skip_special_tokens=True).strip()
    except Exception:
        print("Inference error:\n" + traceback.format_exc(), flush=True)
        raise


demo = gr.Interface(
    fn=simplify_text,
    inputs=[
        gr.Textbox(label="Clinical Medical Text", lines=5, placeholder="Enter clinical sentence..."),
        gr.Slider(label="Max New Tokens", minimum=32, maximum=256, value=MAX_NEW_TOKENS_DEFAULT, step=16),
    ],
    outputs=gr.Textbox(label="Simplified Output (Raw Qwen-2.5-3B QLoRA)", lines=5),
    title="MedSimplify — Fine-Tuned Qwen-2.5-3B-Instruct (Med-EASi)",
    description=(
        f"Active model: {BASE_MODEL_ID} + merged LoRA adapter ({ADAPTER_SOURCE}). "
        "Research prototype only — not for clinical diagnosis or treatment decisions."
    ),
    api_name="simplify_text",
)

if __name__ == "__main__":
    demo.launch()
