from unittest.mock import MagicMock, patch
from app.config import Settings
from app.model import ModelManager, _parse_gradio_sse
from app.readability import compute_readability
from app.safety_checks import run_safety_checks


def test_default_paper_alignment_settings():
    s = Settings(_env_file=None)
    assert s.MAX_NEW_TOKENS == 160
    assert s.USE_LEXICON_POSTPROCESS is False
    assert s.resolve_architecture() == "seq2seq"


def test_architecture_and_model_labels():
    qwen_zs = Settings(_env_file=None, MODEL_PATH="Qwen/Qwen2.5-3B-Instruct")
    assert qwen_zs.resolve_architecture() == "causal_lm"
    assert qwen_zs.is_fine_tuned() is False
    assert "Zero-Shot" in qwen_zs.get_model_type_label()
    assert "Qwen-2.5-3B-Instruct" in qwen_zs.get_model_type_label()

    qwen_ft = Settings(
        _env_file=None,
        MODEL_PATH="Qwen/Qwen2.5-3B-Instruct",
        ADAPTER_PATH="./qwen25-3b-medeasi-qlora",
    )
    assert qwen_ft.resolve_architecture() == "causal_lm"
    assert qwen_ft.is_fine_tuned() is True
    assert "QLoRA" in qwen_ft.get_model_type_label()

    flan = Settings(_env_file=None, MODEL_PATH="google/flan-t5-xl")
    assert flan.resolve_architecture() == "seq2seq"
    assert "FLAN-T5" in flan.get_model_type_label()


def test_readability_human_reference_calibration():
    orig = "The liver may be enlarged, hard, or tender; massive hepatomegaly with easily palpable nodules signifies advanced disease."
    simp = "Typically, the liver is enlarged and hard. It may feel tender and often lumpy."
    res = compute_readability(orig, simp)
    assert res["human_ref_fre"] == 45.19
    assert res["human_ref_fk_grade"] == 11.40
    assert res["fre_distance_from_ref"] == round(res["simplified_flesch_reading_ease"] - 45.19, 2)
    assert res["fk_distance_from_ref"] == round(res["simplified_fk_grade"] - 11.40, 2)


def test_conservative_copying_detector_exact_and_near_copy():
    src = "The liver may be enlarged, hard, or tender; massive hepatomegaly with easily palpable nodules signifies advanced disease."
    exact = run_safety_checks(src, src)
    assert exact["is_exact_copy"] is True
    assert exact["copy_similarity"] == 1.0
    copy_check = next(c for c in exact["checks"] if c["name"] == "Conservative Copying / Overlap")
    assert copy_check["status"] == "info"
    assert "exact copy" in copy_check["message"].lower()

    near_copy = "The liver may be enlarged, hard, or tender; massive hepatomegaly with easily palpable nodules means advanced disease."
    near = run_safety_checks(src, near_copy)
    assert near["is_exact_copy"] is False
    assert near["copy_similarity"] >= 0.85
    near_check = next(c for c in near["checks"] if c["name"] == "Conservative Copying / Overlap")
    assert near_check["status"] == "info"
    assert "minimal simplification" in near_check["message"].lower()

    rephrased = "The liver feels big, firm, and sore, and lumps mean the illness is serious."
    rep = run_safety_checks(src, rephrased)
    assert rep["copy_similarity"] < 0.85
    rep_check = next(c for c in rep["checks"] if c["name"] == "Conservative Copying / Overlap")
    assert rep_check["status"] == "passed"


def test_remote_mode_reports_real_remote_metadata():
    mgr = ModelManager()
    mock_health = MagicMock()
    mock_health.raise_for_status.return_value = None
    mock_health.json.return_value = {
        "model_loaded": True,
        "model_name": "Qwen/Qwen2.5-3B-Instruct + QLoRA (./qwen25-3b-medeasi-qlora)",
        "model_type": "Fine-Tuned Qwen-2.5-3B-Instruct (4-bit QLoRA, Med-EASi)",
        "architecture": "causal_lm",
        "device": "cuda",
        "task_prefix": "",
    }
    mock_simp = MagicMock()
    mock_simp.raise_for_status.return_value = None
    mock_simp.json.return_value = {"simplified_text": "The liver is bigger and harder."}

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.get.return_value = mock_health
    mock_client.post.return_value = mock_simp

    with patch("app.model.settings.REMOTE_MODEL_URL", "https://example.trycloudflare.com"), \
         patch("app.model.settings.USE_LEXICON_POSTPROCESS", False), \
         patch("app.model.httpx.Client", return_value=mock_client):
        mgr.load_model()
        assert mgr.is_loaded is True
        assert mgr.inference_mode == "remote"
        assert "Qwen2.5-3B-Instruct" in mgr.get_active_model_name()
        assert "Qwen-2.5-3B-Instruct" in mgr.get_active_model_type()
        assert mgr.get_active_device() == "remote-cuda"
        assert mgr.simplify("Hepatomegaly is present.") == "The liver is bigger and harder."


def test_hf_gradio_space_remote_mode_and_sse_parser():
    s = Settings(_env_file=None, REMOTE_MODEL_URL="https://demo-medsimplify.hf.space")
    assert s.resolve_remote_api_type() == "gradio"

    sse_ok = 'event: complete\ndata: ["The liver is swollen."]\n\n'
    assert _parse_gradio_sse(sse_ok) == "The liver is swollen."

    sse_err = 'event: error\ndata: "GPU quota exceeded"\n\n'
    try:
        _parse_gradio_sse(sse_err)
        assert False, "Expected RuntimeError on SSE error event"
    except RuntimeError as e:
        assert "HF Space inference error" in str(e)

    mgr = ModelManager()
    mock_info = MagicMock()
    mock_info.raise_for_status.return_value = None
    mock_info.json.return_value = {"named_endpoints": {"/simplify_text": {}}}

    mock_call = MagicMock()
    mock_call.raise_for_status.return_value = None
    mock_call.json.return_value = {"event_id": "evt123"}

    mock_stream = MagicMock()
    mock_stream.raise_for_status.return_value = None
    mock_stream.text = sse_ok

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.get.side_effect = [mock_info, mock_stream]
    mock_client.post.return_value = mock_call

    with patch("app.model.settings.REMOTE_MODEL_URL", "https://demo-medsimplify.hf.space"), \
         patch("app.model.settings.REMOTE_API_TYPE", "auto"), \
         patch("app.model.settings.REMOTE_MODEL_NAME", "Qwen/Qwen2.5-3B-Instruct + QLoRA (best_model)"), \
         patch("app.model.settings.REMOTE_MODEL_TYPE", "Fine-Tuned Qwen-2.5-3B-Instruct (QLoRA, Med-EASi)"), \
         patch("app.model.settings.USE_LEXICON_POSTPROCESS", False), \
         patch("app.model.httpx.Client", return_value=mock_client):
        mgr.load_model()
        assert mgr.is_loaded is True
        assert mgr.remote_api_type == "gradio"
        assert mgr.get_active_device() == "remote-zerogpu"
        assert mgr.simplify("Hepatomegaly is present.") == "The liver is swollen."

