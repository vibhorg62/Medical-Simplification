import os
import json
import logging
import re
import httpx
from typing import Optional, Dict, Any
from app.config import settings

logger = logging.getLogger(__name__)

QWEN_SYSTEM_PROMPT = (
    "You are a careful medical text simplifier. Rewrite the clinical statement in clear, "
    "plain, easy-to-understand English for a patient or general reader. "
    "Preserve all numbers, decimals, measurement units, medication dosages, negations, "
    "uncertainty, and pending test statuses exactly. Do not add unsupported diagnoses or commentary. "
    "Output only the simplified text."
)


def _parse_gradio_sse(sse_text: str) -> str:
    """
    Parses Gradio 4/5 SSE output from GET /gradio_api/call/<api_name>/<event_id>.
    Raises RuntimeError if an error event is received or output is missing.
    """
    current_event = None
    for raw_line in sse_text.splitlines():
        line = raw_line.strip()
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            payload = line.split(":", 1)[1].strip()
            if current_event == "error":
                raise RuntimeError(f"HF Space inference error: {payload}")
            if current_event == "complete":
                parsed = json.loads(payload)
                if isinstance(parsed, list) and parsed:
                    return str(parsed[0]).strip()
                raise RuntimeError(f"Unexpected HF Space completion payload: {payload}")
    raise RuntimeError("HF Space stream ended without a completion event.")


class ModelManager:
    """
    Manages lifecycle, loading, and text generation inference honestly across:
      1. Permanent Hugging Face ZeroGPU Gradio Space (REMOTE_MODEL_URL=https://*.hf.space)
      2. Remote FastAPI GPU server (REMOTE_MODEL_URL=https://*.lhr.life or custom URL)
      3. Local CausalLM + optional PEFT/LoRA adapter (Qwen-2.5-3B-Instruct on GPU hosts)
      4. Local Seq2SeqLM (BART-base / BART-large / FLAN-T5 / T5)
    torch/transformers are lazy-imported so cloud deployments in remote mode stay lightweight.
    """
    def __init__(self):
        self.tokenizer: Optional[Any] = None
        self.model: Optional[Any] = None
        self.device: str = settings.get_device()
        self.model_path: str = settings.MODEL_PATH
        self.adapter_path: str = settings.ADAPTER_PATH
        self.task_prefix: str = settings.TASK_PREFIX
        self.architecture: str = settings.resolve_architecture()
        self.remote_url: str = settings.REMOTE_MODEL_URL.strip().rstrip("/")
        self.remote_api_type: str = settings.resolve_remote_api_type()
        self.inference_mode: str = "remote" if self.remote_url else "local"
        self.remote_model_type: Optional[str] = None
        self.remote_device: Optional[str] = None
        self.is_loaded: bool = False
        self.load_error: Optional[str] = None

    def load_model(self) -> None:
        self.remote_url = settings.REMOTE_MODEL_URL.strip().rstrip("/")
        self.remote_api_type = settings.resolve_remote_api_type()
        self.model_path = settings.MODEL_PATH
        self.adapter_path = settings.ADAPTER_PATH.strip()
        self.task_prefix = settings.TASK_PREFIX
        self.architecture = settings.resolve_architecture()
        self.device = settings.get_device()

        # Mode 1: Remote Endpoint (HF ZeroGPU Gradio Space or FastAPI Tunnel)
        if self.remote_url:
            self.inference_mode = "remote"
            if self.remote_api_type == "gradio":
                self._load_remote_gradio()
            else:
                self._load_remote_fastapi()
            return

        # Mode 2 & 3: Local Checkpoint (lazy-imports torch & transformers)
        self.inference_mode = "local"
        self.remote_model_type = None
        self.remote_device = None

        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM

            logger.info(
                f"Loading local {self.architecture} model from '{self.model_path}' on device '{self.device}'..."
            )
            is_local_path = self.model_path.startswith((".", "/", "\\")) or os.path.isabs(self.model_path)
            if is_local_path and not os.path.exists(self.model_path):
                self.is_loaded = False
                self.load_error = f"Checkpoint directory does not exist yet: {self.model_path}"
                logger.warning(self.load_error)
                return

            tokenizer_source = (
                self.adapter_path
                if self.adapter_path and os.path.isdir(self.adapter_path)
                else self.model_path
            )
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)

            if self.architecture == "causal_lm":
                if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                base = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                )
                if self.adapter_path:
                    from peft import PeftModel
                    logger.info(f"Loading PEFT/LoRA adapter from '{self.adapter_path}'...")
                    self.model = PeftModel.from_pretrained(base, self.adapter_path)
                else:
                    self.model = base
            else:
                base = AutoModelForSeq2SeqLM.from_pretrained(self.model_path)
                if self.adapter_path:
                    from peft import PeftModel
                    logger.info(f"Loading PEFT/LoRA adapter from '{self.adapter_path}'...")
                    self.model = PeftModel.from_pretrained(base, self.adapter_path)
                else:
                    self.model = base

            self.model.to(self.device)
            self.model.eval()
            self.is_loaded = True
            self.load_error = None
            logger.info(
                f"Model successfully loaded: {self.model_path}"
                f"{f' + adapter ({self.adapter_path})' if self.adapter_path else ''} on {self.device}"
            )
        except Exception as e:
            self.is_loaded = False
            self.load_error = str(e)
            logger.error(f"Failed to load model from '{self.model_path}': {e}", exc_info=True)

    def _load_remote_fastapi(self) -> None:
        try:
            logger.info(f"Checking remote FastAPI server at '{self.remote_url}/health'...")
            with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                resp = client.get(f"{self.remote_url}/health")
                resp.raise_for_status()
                data = resp.json()

            if not data.get("model_loaded", False):
                raise RuntimeError(f"Remote server reachable but model not loaded: {data}")

            self.model_path = str(data.get("model_name") or f"remote:{self.remote_url}")
            self.remote_model_type = str(data.get("model_type") or "Remote Inference Server")
            self.remote_device = str(data.get("device") or "remote")
            self.architecture = str(data.get("architecture") or self.architecture)
            self.task_prefix = str(data.get("task_prefix", ""))
            self.is_loaded = True
            self.load_error = None
            logger.info(f"Connected to remote model: {self.model_path} ({self.remote_model_type}) on {self.remote_device}")
        except Exception as e:
            self.is_loaded = False
            self.load_error = f"Remote model server unreachable ({self.remote_url}): {e}"
            logger.error(self.load_error)

    def _gradio_headers(self) -> Dict[str, str]:
        token = (settings.HF_TOKEN or "").strip()
        return {"Authorization": f"Bearer {token}"} if token else {}

    def _load_remote_gradio(self) -> None:
        try:
            logger.info(f"Checking Hugging Face Gradio Space at '{self.remote_url}'...")
            headers = self._gradio_headers()
            with httpx.Client(timeout=25.0, follow_redirects=True, headers=headers) as client:
                info_resp = client.get(f"{self.remote_url}/gradio_api/info")
                info_resp.raise_for_status()
                info = info_resp.json()

            endpoints = info.get("named_endpoints", {})
            if "/simplify_text" not in endpoints and "simplify_text" not in endpoints:
                logger.warning(f"HF Space endpoints found: {list(endpoints.keys())}")

            self.model_path = settings.REMOTE_MODEL_NAME.strip() or f"HF Space ({self.remote_url})"
            self.remote_model_type = (
                settings.REMOTE_MODEL_TYPE.strip()
                or "Hugging Face Space (ZeroGPU Gradio API)"
            )
            self.remote_device = "zerogpu"
            self.architecture = "causal_lm"
            self.task_prefix = ""
            self.is_loaded = True
            self.load_error = None
            logger.info(f"Connected to HF Gradio Space: {self.remote_url}")
        except Exception as e:
            self.is_loaded = False
            self.load_error = f"HF Space unreachable ({self.remote_url}): {e}"
            logger.error(self.load_error)

    def _simplify_remote_fastapi(self, trimmed_text: str) -> str:
        try:
            with httpx.Client(timeout=float(settings.REMOTE_TIMEOUT_SECONDS), follow_redirects=True) as client:
                resp = client.post(
                    f"{self.remote_url}/simplify",
                    json={"text": trimmed_text, "max_new_tokens": settings.MAX_NEW_TOKENS},
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as e:
            raise RuntimeError(
                f"Remote model inference failed ({self.remote_url}): {e}."
            )

        out = str(data.get("simplified_text", "")).strip()
        if not out:
            raise RuntimeError("Remote model returned an empty simplification.")
        return out

    def _simplify_remote_gradio(self, trimmed_text: str) -> str:
        try:
            headers = self._gradio_headers()
            with httpx.Client(timeout=float(settings.REMOTE_TIMEOUT_SECONDS), follow_redirects=True, headers=headers) as client:
                start_resp = client.post(
                    f"{self.remote_url}/gradio_api/call/simplify_text",
                    json={"data": [trimmed_text, settings.MAX_NEW_TOKENS]},
                )
                start_resp.raise_for_status()
                event_id = start_resp.json()["event_id"]

                stream_resp = client.get(
                    f"{self.remote_url}/gradio_api/call/simplify_text/{event_id}"
                )
                stream_resp.raise_for_status()
                out = _parse_gradio_sse(stream_resp.text)
        except Exception as e:
            raise RuntimeError(
                f"Hugging Face Space inference failed ({self.remote_url}): {e}. "
                "The Space may be waking up or out of free ZeroGPU quota — please retry in a moment."
            )

        if not out:
            raise RuntimeError("Hugging Face Space returned an empty simplification.")
        return out

    def _simplify_causal_lm(self, trimmed_text: str) -> str:
        import torch

        messages = [
            {"role": "system", "content": QWEN_SYSTEM_PROMPT},
            {"role": "user", "content": f"Simplify this clinical statement:\n{trimmed_text}"},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = f"{QWEN_SYSTEM_PROMPT}\n\n{trimmed_text}\n\nSimplified:"

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=settings.MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated = outputs[0][prompt_len:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def _simplify_seq2seq(self, trimmed_text: str) -> str:
        import torch

        prompt = f"{self.task_prefix}{trimmed_text}" if self.task_prefix else trimmed_text

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=settings.MAX_NEW_TOKENS,
                num_beams=settings.NUM_BEAMS,
                early_stopping=settings.EARLY_STOPPING,
                no_repeat_ngram_size=3,
            )

        simplified_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        if self.task_prefix:
            prefix_clean = self.task_prefix.strip()
            if simplified_text.lower().startswith(prefix_clean.lower()):
                simplified_text = simplified_text[len(prefix_clean):].strip()

        simplified_text = re.sub(r"^[\s:\"'\-]+", "", simplified_text).strip()
        simplified_text = re.sub(r"[\"']+$", "", simplified_text).strip()
        return simplified_text

    def simplify(self, text: str) -> str:
        trimmed_text = text.strip()
        if not trimmed_text:
            raise ValueError("Input text cannot be empty.")

        if self.inference_mode == "remote":
            if not self.is_loaded:
                raise RuntimeError(
                    f"Remote model is not connected ({self.remote_url}). Error: {self.load_error or 'Not initialized'}."
                )
            if self.remote_api_type == "gradio":
                simplified_text = self._simplify_remote_gradio(trimmed_text)
            else:
                simplified_text = self._simplify_remote_fastapi(trimmed_text)
        else:
            if not self.is_loaded or self.model is None or self.tokenizer is None:
                raise RuntimeError(
                    f"Model is not loaded. Checkpoint: '{self.model_path}'. Error: {self.load_error or 'Not initialized'}. "
                    "Ensure MODEL_PATH in your .env points to a valid Hugging Face model or local directory."
                )
            if self.architecture == "causal_lm":
                simplified_text = self._simplify_causal_lm(trimmed_text)
            else:
                simplified_text = self._simplify_seq2seq(trimmed_text)

        if not simplified_text:
            simplified_text = trimmed_text

        if settings.USE_LEXICON_POSTPROCESS:
            from app.simplifier import simplify_lexicon
            simplified_text = simplify_lexicon(simplified_text)

        return simplified_text

    def get_active_model_name(self) -> str:
        if self.inference_mode == "remote":
            return self.model_path
        if self.adapter_path:
            return f"{self.model_path} + {self.adapter_path}"
        return self.model_path

    def get_active_model_type(self) -> str:
        if self.inference_mode == "remote" and self.remote_model_type:
            return self.remote_model_type
        return settings.get_model_type_label()

    def get_active_device(self) -> str:
        if self.inference_mode == "remote" and self.remote_device:
            return f"remote-{self.remote_device}"
        return self.device

    def get_info(self) -> Dict[str, Any]:
        return {
            "model_path": self.get_active_model_name(),
            "device": self.get_active_device(),
            "is_loaded": self.is_loaded,
            "load_error": self.load_error,
            "model_type": self.get_active_model_type(),
            "architecture": self.architecture,
            "inference_mode": self.inference_mode,
            "remote_model_url": self.remote_url or None,
            "use_lexicon_postprocess": settings.USE_LEXICON_POSTPROCESS,
            "task_prefix": self.task_prefix,
            "max_input_chars": settings.MAX_INPUT_CHARS,
            "max_new_tokens": settings.MAX_NEW_TOKENS,
            "num_beams": settings.NUM_BEAMS,
        }


model_manager = ModelManager()
