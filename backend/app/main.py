import logging
from contextlib import asynccontextmanager
from typing import Dict, Any, List
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import settings
from app.model import model_manager
from app.readability import compute_readability
from app.safety_checks import run_safety_checks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("medsimplify.api")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once on startup
    logger.info("Initializing MedSimplify backend application...")
    model_manager.load_model()
    yield
    logger.info("MedSimplify backend shutting down...")

app = FastAPI(
    title="MedSimplify API",
    description="Research prototype backend for medical text simplification on Med-EASi (supports Qwen-2.5-3B QLoRA, FLAN-T5, and BART)",
    version="2.0.0",
    lifespan=lifespan
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request & Response Schemas
class SimplifyRequest(BaseModel):
    text: str = Field(..., description="The medical text or clinical report excerpt to simplify.")

class SafetyCheckItem(BaseModel):
    name: str
    status: str
    message: str
    details: str
    original_found: List[str] = []
    simplified_found: List[str] = []

class SafetyCheckResult(BaseModel):
    overall_status: str
    has_warnings: bool
    copy_similarity: float = 0.0
    is_exact_copy: bool = False
    checks: List[SafetyCheckItem]
    disclaimer: str

class SimplifyResponse(BaseModel):
    original_text: str
    simplified_text: str
    original_word_count: int
    simplified_word_count: int
    original_flesch_reading_ease: float
    simplified_flesch_reading_ease: float
    original_fk_grade: float
    simplified_fk_grade: float
    readability_delta: float
    fk_grade_delta: float
    reading_ease_status: str = "unchanged"
    grade_level_status: str = "unchanged"
    reading_ease_label: str = "Approximately unchanged"
    grade_level_label: str = "Approximately unchanged"
    is_improved: bool = False
    is_short_text: bool
    human_ref_fre: float = 45.19
    human_ref_fk_grade: float = 11.40
    fre_distance_from_ref: float = 0.0
    fk_distance_from_ref: float = 0.0
    readability_note: str
    safety_checks: SafetyCheckResult
    model_name: str
    model_type: str
    inference_mode: str = "local"
    architecture: str = "seq2seq"
    use_lexicon_postprocess: bool = False

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_type: str
    device: str
    task_prefix: str
    max_input_chars: int
    max_new_tokens: int = 160
    inference_mode: str = "local"
    architecture: str = "seq2seq"
    use_lexicon_postprocess: bool = False
    remote_model_url: Any = None
    load_error: Any = None

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Returns system status, active device, and actual loaded model diagnostics.
    """
    info = model_manager.get_info()
    return HealthResponse(
        status="healthy" if info["is_loaded"] else "degraded",
        model_loaded=info["is_loaded"],
        model_name=info["model_path"],
        model_type=info["model_type"],
        device=info["device"],
        task_prefix=info["task_prefix"],
        max_input_chars=info["max_input_chars"],
        max_new_tokens=info["max_new_tokens"],
        inference_mode=info["inference_mode"],
        architecture=info["architecture"],
        use_lexicon_postprocess=info["use_lexicon_postprocess"],
        remote_model_url=info["remote_model_url"],
        load_error=info["load_error"]
    )

@app.post("/simplify", response_model=SimplifyResponse)
async def simplify_text(request: SimplifyRequest):
    """
    Receives user-provided medical text, applies fine-tuned BART text generation, computes
    Flesch reading ease & grade level readability scores, and executes heuristic
    meaning preservation checks.
    """
    raw_text = request.text
    if not raw_text or not raw_text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Input text cannot be empty or solely whitespace."
        )

    trimmed_text = raw_text.strip()
    if len(trimmed_text) > settings.MAX_INPUT_CHARS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Input text exceeds maximum allowed length of {settings.MAX_INPUT_CHARS} characters (received {len(trimmed_text)})."
        )

    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "The simplification model is not currently loaded or failed initialization. "
                "Please verify your MODEL_PATH configuration in .env and restart the service."
            )
        )

    try:
        # Run real model generation
        simplified = model_manager.simplify(trimmed_text)

        # Compute linguistic readability metrics
        readability = compute_readability(trimmed_text, simplified)

        # Run heuristic safety & meaning preservation checks
        safety = run_safety_checks(trimmed_text, simplified)

        return SimplifyResponse(
            original_text=trimmed_text,
            simplified_text=simplified,
            original_word_count=readability["original_word_count"],
            simplified_word_count=readability["simplified_word_count"],
            original_flesch_reading_ease=readability["original_flesch_reading_ease"],
            simplified_flesch_reading_ease=readability["simplified_flesch_reading_ease"],
            original_fk_grade=readability["original_fk_grade"],
            simplified_fk_grade=readability["simplified_fk_grade"],
            readability_delta=readability["readability_delta"],
            fk_grade_delta=readability["fk_grade_delta"],
            reading_ease_status=readability["reading_ease_status"],
            grade_level_status=readability["grade_level_status"],
            reading_ease_label=readability["reading_ease_label"],
            grade_level_label=readability["grade_level_label"],
            is_improved=readability["is_improved"],
            is_short_text=readability["is_short_text"],
            human_ref_fre=readability["human_ref_fre"],
            human_ref_fk_grade=readability["human_ref_fk_grade"],
            fre_distance_from_ref=readability["fre_distance_from_ref"],
            fk_distance_from_ref=readability["fk_distance_from_ref"],
            readability_note=readability["readability_note"],
            safety_checks=SafetyCheckResult(**safety),
            model_name=model_manager.get_active_model_name(),
            model_type=model_manager.get_active_model_type(),
            inference_mode=model_manager.inference_mode,
            architecture=model_manager.architecture,
            use_lexicon_postprocess=settings.USE_LEXICON_POSTPROCESS
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Inference processing failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while generating simplified text. Please try again."
        )
