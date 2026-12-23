import pytest
from app.readability import compute_readability, count_words

def test_count_words():
    assert count_words("") == 0
    assert count_words("   ") == 0
    assert count_words("The patient was administered medication.") == 5
    assert count_words("50mg of hydrochlorothiazide taken once-daily.") == 5

def test_compute_readability_metrics():
    original = "The patient was administered medication to alleviate symptoms associated with severe arterial hypertension."
    simplified = "The patient was given medicine to help lower symptoms of high blood pressure."
    
    result = compute_readability(original, simplified)
    
    assert "original_word_count" in result
    assert "simplified_word_count" in result
    assert "original_flesch_reading_ease" in result
    assert "simplified_flesch_reading_ease" in result
    assert "original_fk_grade" in result
    assert "simplified_fk_grade" in result
    assert "readability_delta" in result
    assert "fk_grade_delta" in result
    assert "reading_ease_status" in result
    assert "grade_level_status" in result
    assert "reading_ease_label" in result
    assert "grade_level_label" in result
    assert "is_improved" in result
    assert "is_short_text" in result
    assert "readability_note" in result

    # Simplified sentence should have higher reading ease and lower grade level
    assert result["simplified_flesch_reading_ease"] > result["original_flesch_reading_ease"]
    assert result["simplified_fk_grade"] < result["original_fk_grade"]
    assert result["readability_delta"] > 0
    assert result["fk_grade_delta"] < 0
    assert result["reading_ease_status"] == "improved"
    assert result["grade_level_status"] == "improved"
    assert result["is_improved"] is True

def test_readability_worsened_regression_example():
    """
    Specifically tests regression with the user's test input where Flesch Reading Ease
    decreases from 49.17 to 44.97.
    A decrease from 49.17 to 44.97 MUST NOT be reported as a readability improvement.
    """
    original = (
        "The patient was afebrile and hemodynamically stable, with a leukocyte count "
        "of 14,800/µL and a lactate concentration of 2.1 mmol/L; blood cultures remained "
        "pending at the time of documentation."
    )
    simplified = (
        "The patient was without fever and hemodynamically stable with a leukocyte count "
        "of 14,800/L and a lactate concentration of 2.1 mmol/L; blood cultures remained "
        "pending at the time of documentation."
    )

    result = compute_readability(original, simplified)

    assert result["original_flesch_reading_ease"] == pytest.approx(49.17, abs=0.5)
    assert result["simplified_flesch_reading_ease"] == pytest.approx(44.97, abs=0.5)
    assert result["readability_delta"] < 0

    # Must be marked as worsened, never improved
    assert result["reading_ease_status"] == "worsened"
    assert "worsened" in result["reading_ease_label"].lower()
    assert result["is_improved"] is False

    # Grade level also increased (10.0 -> 10.71)
    assert result["grade_level_status"] == "worsened"
    assert result["fk_grade_delta"] > 0

    # Note explains readability formulas are estimates, not evidence of clinical correctness
    assert "statistical" in result["readability_note"].lower()
    assert "not" in result["readability_note"].lower()
    assert "clinical correctness" in result["readability_note"].lower()

def test_readability_unchanged_status():
    text = "The doctor examined the patient's heart and lungs."
    result = compute_readability(text, text)
    assert result["readability_delta"] == 0.0
    assert result["reading_ease_status"] == "unchanged"
    assert result["grade_level_status"] == "unchanged"
    assert result["is_improved"] is False

def test_short_text_flag():
    short_orig = "Take two pills."
    short_simp = "Take 2 pills."
    result = compute_readability(short_orig, short_simp)
    assert result["is_short_text"] is True
    assert "Caution: Input or output is relatively short" in result["readability_note"]

def test_empty_string_resilience():
    result = compute_readability("", "")
    assert result["original_word_count"] == 0
    assert result["simplified_word_count"] == 0
    assert isinstance(result["readability_delta"], float)
    assert result["reading_ease_status"] == "unchanged"
