import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app
from app.model import model_manager

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data
    assert "model_name" in data
    assert "device" in data
    assert "model_type" in data

def test_empty_input_rejection():
    # Empty string
    response = client.post("/simplify", json={"text": ""})
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()

    # Whitespace only
    response = client.post("/simplify", json={"text": "     \n  \t  "})
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()

def test_oversized_input_rejection():
    large_text = "Medical test word. " * 70  # > 1000 characters
    response = client.post("/simplify", json={"text": large_text})
    assert response.status_code == 400
    assert "exceeds maximum allowed length" in response.json()["detail"]

def test_model_unavailable_behavior():
    with patch.object(model_manager, "is_loaded", False):
        response = client.post("/simplify", json={"text": "Patient has acute bronchitis."})
        assert response.status_code == 503
        assert "not currently loaded" in response.json()["detail"]

def test_mocked_model_simplification_pipeline():
    mock_simplified = "The patient was given medicine to help lower high blood pressure."
    
    with patch.object(model_manager, "is_loaded", True), \
         patch.object(model_manager, "simplify", return_value=mock_simplified):
        
        response = client.post(
            "/simplify",
            json={"text": "The patient was administered medication to treat hypertension."}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["original_text"] == "The patient was administered medication to treat hypertension."
        assert data["simplified_text"] == mock_simplified
        assert data["original_word_count"] > 0
        assert data["simplified_word_count"] > 0
        assert "original_flesch_reading_ease" in data
        assert "simplified_flesch_reading_ease" in data
        assert "reading_ease_status" in data
        assert "grade_level_status" in data
        assert "safety_checks" in data
        assert "overall_status" in data["safety_checks"]
        assert "checks" in data["safety_checks"]
        assert len(data["model_name"]) > 0

def test_user_reported_case_api_pipeline():
    """
    Tests the API pipeline with the user's exact clinical sentence and model output:
    Source: 'The patient was afebrile and hemodynamically stable, with a leukocyte count of 14,800/µL and a lactate concentration of 2.1 mmol/L; blood cultures remained pending at the time of documentation.'
    Output: 'The patient was without fever and hemodynamically stable with a leukocyte count of 14,800/L and a lactate concentration of 2.1 mmol/L; blood cultures remained pending at the time of documentation.'
    """
    orig_text = (
        "The patient was afebrile and hemodynamically stable, with a leukocyte count "
        "of 14,800/µL and a lactate concentration of 2.1 mmol/L; blood cultures remained "
        "pending at the time of documentation."
    )
    mock_output = (
        "The patient was without fever and hemodynamically stable with a leukocyte count "
        "of 14,800/L and a lactate concentration of 2.1 mmol/L; blood cultures remained "
        "pending at the time of documentation."
    )

    with patch.object(model_manager, "is_loaded", True), \
         patch.object(model_manager, "simplify", return_value=mock_output):
        
        response = client.post("/simplify", json={"text": orig_text})
        assert response.status_code == 200
        data = response.json()

        # 1. Readability must NOT be reported as improved
        assert data["original_flesch_reading_ease"] == pytest.approx(49.17, abs=0.5)
        assert data["simplified_flesch_reading_ease"] == pytest.approx(44.97, abs=0.5)
        assert data["reading_ease_status"] == "worsened"
        assert data["is_improved"] is False

        # 2. Safety check MUST flag unit mismatch for 14,800/µL -> 14,800/L
        safety = data["safety_checks"]
        assert safety["has_warnings"] is True
        assert "Review recommended" in safety["overall_status"]
        
        unit_check = next((c for c in safety["checks"] if c["name"] == "Measurement Units & Dosages"), None)
        assert unit_check is not None
        assert unit_check["status"] == "warning"
        assert "/µL" in unit_check["details"] or "/µl" in unit_check["details"].lower()
        assert "/L" in unit_check["details"] or "/l" in unit_check["details"].lower()

        # 3. Disclaimer must state automated checks do not guarantee medical accuracy
        assert "not guarantee medical accuracy" in safety["disclaimer"].lower()
