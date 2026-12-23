import pytest
from app.safety_checks import (
    run_safety_checks,
    extract_quantities,
    extract_numbers,
    extract_dosages,
    extract_units,
    extract_terms,
    extract_pending_terms,
    normalize_unicode_for_comparison,
    normalize_unit_for_comparison,
    NEGATION_TERMS
)

def test_extract_numbers():
    text = "Administer 50mg tablets or 2.5ml solution daily, with 14,800 leukocytes."
    nums = extract_numbers(text)
    assert "50" in nums
    assert "2.5" in nums
    # Preserves comma-separated number intact
    assert "14,800" in nums

def test_extract_dosages():
    text = "The doctor ordered 250mg amoxicillin and 5ml oral suspension, plus 0.5 mg digoxin."
    dosages = extract_dosages(text)
    assert any("250mg" in d.lower() or "250" in d for d in dosages)
    assert any("5ml" in d.lower() or "5" in d for d in dosages)
    assert any("0.5 mg" in d.lower() or "0.5" in d for d in dosages)

def test_negation_inversion_detection():
    # Source has 'no evidence', simplified drops negation -> CRITICAL WARNING
    original = "There was no evidence of acute myocardial infarction."
    simplified = "There was evidence of a heart attack."
    
    result = run_safety_checks(original, simplified)
    assert result["has_warnings"] is True
    assert "Review recommended" in result["overall_status"]
    
    neg_check = next((c for c in result["checks"] if c["name"] == "Negation & Inversion"), None)
    assert neg_check is not None
    assert neg_check["status"] == "warning"
    assert "missing in the simplified output" in neg_check["message"]

def test_negation_preserved():
    original = "The patient denies chest pain or shortness of breath."
    simplified = "The patient does not report any chest pain or difficulty breathing."
    
    result = run_safety_checks(original, simplified)
    neg_check = next((c for c in result["checks"] if c["name"] == "Negation & Inversion"), None)
    assert neg_check is not None
    assert neg_check["status"] == "passed"

def test_afebrile_semantic_equivalence():
    # 'afebrile' in source simplified to 'without fever' must NOT trigger a false negation added warning
    original = "The patient was afebrile and alert."
    simplified = "The patient was without fever and alert."
    
    result = run_safety_checks(original, simplified)
    neg_check = next((c for c in result["checks"] if c["name"] == "Negation & Inversion"), None)
    assert neg_check is not None
    assert neg_check["status"] == "passed"

def test_number_mismatch_detection():
    original = "Administer 100mg of lisinopril twice daily."
    simplified = "Take 50mg of blood pressure medication two times a day."
    
    result = run_safety_checks(original, simplified)
    assert result["has_warnings"] is True

def test_number_preserved():
    original = "Target blood pressure is 120/80 mmHg."
    simplified = "Goal blood pressure is 120 over 80 mmHg."
    
    result = run_safety_checks(original, simplified)
    num_check = next((c for c in result["checks"] if c["name"] == "Numbers & Quantities"), None)
    assert num_check is not None
    assert num_check["status"] == "passed"

def test_abbreviation_expansion_info():
    original = "Patient presented with severe HTN and SOB."
    simplified = "The patient came in with high blood pressure and shortness of breath."
    
    result = run_safety_checks(original, simplified)
    abbr_check = next((c for c in result["checks"] if c["name"] == "Clinical Abbreviations"), None)
    assert abbr_check is not None
    assert abbr_check["status"] == "info"


# =============================================================================
# Regression Tests for Unit and Numeric Preservation
# =============================================================================

def test_regression_leukocyte_microliter_to_liter():
    """
    Specifically tests regression where '14,800/µL' is changed to '14,800/L'.
    Must be detected as a unit-preservation discrepancy, not bypassed by digit matching.
    """
    original = (
        "The patient was afebrile and hemodynamically stable, with a leukocyte count "
        "of 14,800/µL and a lactate concentration of 2.1 mmol/L; blood cultures remained "
        "pending at the time of documentation."
    )
    # Output incorrectly changed /µL to /L (1,000,000x error)
    simplified = (
        "The patient was without fever and hemodynamically stable with a leukocyte count "
        "of 14,800/L and a lactate concentration of 2.1 mmol/L; blood cultures remained "
        "pending at the time of documentation."
    )
    
    result = run_safety_checks(original, simplified)
    assert result["has_warnings"] is True
    assert "Review recommended" in result["overall_status"]
    
    unit_check = next((c for c in result["checks"] if c["name"] == "Measurement Units & Dosages"), None)
    assert unit_check is not None
    assert unit_check["status"] == "warning"
    # Verify warning mentions unit change
    assert "/µL" in unit_check["details"] or "/µl" in unit_check["details"].lower()
    assert "/L" in unit_check["details"] or "/l" in unit_check["details"].lower()
    assert "14,800" in unit_check["details"]

def test_unit_and_dosage_preservation_cases():
    """
    Tests specific cases required: '2.1 mmol/L', '500 mg', and '0.5 mg'.
    Verifies that changing values or units triggers warnings, while preserved values pass.
    """
    # 1. '500 mg' changed to '0.5 mg' (1000-fold difference)
    res_500_to_05 = run_safety_checks(
        "Prescribed 500 mg amoxicillin orally.",
        "Take 0.5 mg amoxicillin by mouth."
    )
    assert res_500_to_05["has_warnings"] is True
    details = str(res_500_to_05["checks"])
    assert "500" in details and "0.5" in details

    # 2. '0.5 mg' changed to '500 mg'
    res_05_to_500 = run_safety_checks(
        "Prescribed 0.5 mg digoxin daily.",
        "Take 500 mg digoxin daily."
    )
    assert res_05_to_500["has_warnings"] is True

    # 3. '2.1 mmol/L' changed to '2.1' (unit dropped)
    res_dropped_unit = run_safety_checks(
        "Lactate concentration was 2.1 mmol/L.",
        "Lactate was 2.1."
    )
    assert res_dropped_unit["has_warnings"] is True
    unit_check = next((c for c in res_dropped_unit["checks"] if c["name"] == "Measurement Units & Dosages"), None)
    assert unit_check is not None
    assert unit_check["status"] == "warning"

    # 4. '2.1 mmol/L' changed to '2.1 mg/dL' (unit modified)
    res_changed_unit = run_safety_checks(
        "Lactate concentration was 2.1 mmol/L.",
        "Lactate level was 2.1 mg/dL."
    )
    assert res_changed_unit["has_warnings"] is True
    unit_check = next((c for c in res_changed_unit["checks"] if c["name"] == "Measurement Units & Dosages"), None)
    assert unit_check is not None
    assert unit_check["status"] == "warning"

    # 5. Correct preservation of all three
    res_preserved = run_safety_checks(
        "Administer 500 mg metformin, 0.5 mg lorazepam, with lactate 2.1 mmol/L.",
        "Give 500 mg metformin, 0.5 mg lorazepam, with lactate 2.1 mmol/L."
    )
    assert res_preserved["has_warnings"] is False
    unit_check = next((c for c in res_preserved["checks"] if c["name"] == "Measurement Units & Dosages"), None)
    assert unit_check is not None
    assert unit_check["status"] == "passed"

def test_unicode_preservation_and_normalization():
    """
    Tests Unicode normalization only for comparison without modifying clinical meaning:
    - Micro sign U+00B5 ('µ') vs Greek mu U+03BC ('μ')
    - Tolerance / comparison symbols: '°', '≤', '≥', '±'
    """
    # Micro sign vs Greek mu: equivalent representations of 14,800/µL
    orig_micro_sign = "Leukocyte count of 14,800/µL."   # U+00B5
    simp_greek_mu = "White blood cell count was 14,800/μL."  # U+03BC
    res_mu = run_safety_checks(orig_micro_sign, simp_greek_mu)
    unit_check = next((c for c in res_mu["checks"] if c["name"] == "Measurement Units & Dosages"), None)
    assert unit_check is not None
    # Should pass because µ and μ represent the exact same unit
    assert unit_check["status"] == "passed"

    # Comparison symbols: ≤ 5 mg vs <= 5 mg
    res_leq = run_safety_checks("Dose was ≤ 5 mg daily.", "Dose was <= 5 mg daily.")
    assert res_leq["has_warnings"] is False

    # Tolerance symbols: ± 0.2 mmol/L vs +/- 0.2 mmol/L
    res_pm = run_safety_checks("Variance ± 0.2 mmol/L.", "Variance +/- 0.2 mmol/L.")
    assert res_pm["has_warnings"] is False

    # Temperature with degree symbol: 38.5°C vs 38.5 °C
    res_deg = run_safety_checks("Temperature was 38.5°C.", "Temperature was 38.5 °C.")
    assert res_deg["has_warnings"] is False

def test_pending_test_results_safeguard():
    """
    Tests that pending, interim, or unfinalized lab results are monitored.
    If source indicates pending cultures, omitting or finalizing them triggers a warning.
    """
    orig_pending = "Blood cultures remained pending at the time of documentation."
    
    # 1. Omitted pending indicator -> WARNING
    simp_dropped = "Blood cultures were normal at the time of discharge."
    res_dropped = run_safety_checks(orig_pending, simp_dropped)
    assert res_dropped["has_warnings"] is True
    pending_check = next((c for c in res_dropped["checks"] if c["name"] == "Pending Tests & Preliminary Results"), None)
    assert pending_check is not None
    assert pending_check["status"] == "warning"

    # 2. Preserved pending indicator -> PASSED
    simp_kept = "Blood cultures remained pending when the note was written."
    res_kept = run_safety_checks(orig_pending, simp_kept)
    pending_check_kept = next((c for c in res_kept["checks"] if c["name"] == "Pending Tests & Preliminary Results"), None)
    assert pending_check_kept is not None
    assert pending_check_kept["status"] == "passed"

def test_non_digit_only_comparison():
    """
    Confirms that comparison does not rely on simple digit-only matching.
    '14,800/µL' and '14,800/L' share identical digits (14800) but have different units.
    """
    orig = "Result: 14,800/µL"
    simp = "Result: 14,800/L"
    res = run_safety_checks(orig, simp)
    assert res["has_warnings"] is True
    unit_check = next((c for c in res["checks"] if c["name"] == "Measurement Units & Dosages"), None)
    assert unit_check["status"] == "warning"
