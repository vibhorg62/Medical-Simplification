import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List

class Settings(BaseSettings):
    # Local checkpoint or Hugging Face model ID (used when REMOTE_MODEL_URL is empty)
    MODEL_PATH: str = "./models/bart-base-medeasi-finetuned"
    # Optional local PEFT/LoRA adapter directory (for QLoRA CausalLM / Seq2Seq checkpoints)
    ADAPTER_PATH: str = ""
    # Architecture override: "auto", "seq2seq" (BART/FLAN-T5/T5), or "causal_lm" (Qwen-2.5-3B-Instruct)
    MODEL_ARCHITECTURE: str = "auto"
    # Optional remote inference URL:
    # - FastAPI tunnel (Colab localhost.run): https://xxxx.lhr.life
    # - Permanent free HF ZeroGPU Gradio Space: https://<user>-<space>.hf.space
    REMOTE_MODEL_URL: str = ""
    # "auto" | "fastapi" | "gradio" (auto-detects *.hf.space as gradio)
    REMOTE_API_TYPE: str = "auto"
    REMOTE_MODEL_NAME: str = ""
    REMOTE_MODEL_TYPE: str = ""
    # Optional free HF Read token so ZeroGPU uses your account quota instead of shared cloud IP quota
    HF_TOKEN: str = ""
    REMOTE_TIMEOUT_SECONDS: int = 120

    # Prompt prefix (empty for BART and Qwen chat-template; use task instruction for FLAN-T5/T5)
    TASK_PREFIX: str = ""
    MAX_INPUT_CHARS: int = 1000
    MAX_NEW_TOKENS: int = 160  # Aligned with paper decoding protocol (Section III-C)
    NUM_BEAMS: int = 4
    EARLY_STOPPING: bool = True
    # Raw model output by default so outputs & metrics faithfully reflect the trained model
    USE_LEXICON_POSTPROCESS: bool = False
    DEVICE: str = ""
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*"
    ]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def get_device(self) -> str:
        if self.DEVICE:
            return self.DEVICE
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def resolve_remote_api_type(self) -> str:
        api_type = self.REMOTE_API_TYPE.lower().strip()
        if api_type in ("fastapi", "gradio"):
            return api_type
        if ".hf.space" in self.REMOTE_MODEL_URL.lower():
            return "gradio"
        return "fastapi"

    def is_remote_mode(self) -> bool:
        return bool(self.REMOTE_MODEL_URL and self.REMOTE_MODEL_URL.strip())

    def resolve_architecture(self) -> str:
        arch = self.MODEL_ARCHITECTURE.lower().strip()
        if arch in ("seq2seq", "causal_lm"):
            return arch
        path_lower = self.MODEL_PATH.lower().strip()
        if any(k in path_lower for k in ("qwen", "llama", "mistral", "gemma", "phi")):
            return "causal_lm"
        return "seq2seq"

    def is_fine_tuned(self) -> bool:
        """
        Determines whether the configured model path appears to be a local fine-tuned
        checkpoint or adapter rather than a standard pretrained baseline.
        """
        if self.ADAPTER_PATH and self.ADAPTER_PATH.strip():
            return True
        path_lower = self.MODEL_PATH.lower().strip()
        if path_lower in (
            "t5-small",
            "google-t5/t5-small",
            "google/flan-t5-xl",
            "facebook/bart-base",
            "facebook/bart-large",
            "qwen/qwen2.5-3b-instruct",
        ):
            return False
        if (
            os.path.isdir(self.MODEL_PATH)
            or "finetuned" in path_lower
            or "fine-tuned" in path_lower
            or "qlora" in path_lower
            or "medeasi" in path_lower
        ):
            return True
        return False

    def get_model_type_label(self) -> str:
        path_lower = self.MODEL_PATH.lower().strip()
        if "qwen" in path_lower:
            if self.is_fine_tuned():
                return "Fine-Tuned Qwen-2.5-3B-Instruct (QLoRA, Med-EASi)"
            return "Pretrained Zero-Shot (Qwen-2.5-3B-Instruct)"
        if "flan-t5" in path_lower:
            if self.is_fine_tuned():
                return "Fine-Tuned FLAN-T5 (QLoRA, Med-EASi)"
            return "Pretrained Zero-Shot (FLAN-T5)"
        if "bart-large" in path_lower:
            if self.is_fine_tuned():
                return "Fine-Tuned BART-Large (Med-EASi Supervised)"
            return "Pretrained Baseline (BART-Large)"
        if "bart" in path_lower and self.is_fine_tuned():
            return "Fine-Tuned BART-Base (Med-EASi Supervised)"
        if "bart" in path_lower:
            return "Pretrained Baseline (BART-Base)"
        if self.is_fine_tuned():
            return "Custom / Fine-Tuned Checkpoint"
        if "t5" in path_lower:
            return "Pretrained Baseline (T5-Small)"
        return "Seq2Seq Model"

settings = Settings()
