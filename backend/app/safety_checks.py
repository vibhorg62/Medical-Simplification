import re
from typing import Dict, List, Any, Optional

# =============================================================================
# Clinical Term Dictionaries & Lexicons
# =============================================================================

# Clinical negation terms and clinical concepts indicating absence / negative findings
NEGATION_TERMS = {
    "no", "not", "none", "neither", "never", "without", "denies", "denied",
    "negative", "absent", "unlikely", "rule out", "ruled out", "cannot",
    "free of", "unremarkable", "non-reactive", "nonreactive", "afebrile",
    "asymptomatic", "non-tender", "nontender", "clear", "cleared", "resolved"
}

# Semantic equivalence map for negation phrasing (to avoid false-positive polarity warnings)
NEGATION_SEMANTIC_EQUIVALENTS = {
    "afebrile": ["without fever", "no fever", "free of fever"],
    "asymptomatic": ["without symptoms", "no symptoms", "free of symptoms"],
    "denies": ["does not report", "reports no", "has no", "did not report"],
    "non-tender": ["not tender", "no tenderness"],
    "nonreactive": ["negative", "not reactive"],
    "non-reactive": ["negative", "not reactive"]
}

# Uncertainty and clinical hedging terms
UNCERTAINTY_TERMS = {
    "may", "might", "possible", "possibly", "probable", "probably",
    "suspected", "potential", "questionable", "equivocal", "suggests",
    "suggestive", "indicates", "likely", "cannot exclude", "cannot rule out",
    "differential diagnosis"
}

# Pending, interim, or incomplete lab / diagnostic status terms
PENDING_TERMS = {
    "pending", "remained pending", "remains pending", "awaiting",
    "in progress", "not yet available", "preliminary", "interim",
    "to be determined", "tbd", "under investigation", "results pending",
    "cultures pending", "biopsy pending", "labs pending",
    "at the time of documentation"
}

# Common clinical abbreviations and plain-language expansions
COMMON_ABBREVIATIONS = {
    "bp": ["blood pressure"],
    "hr": ["heart rate", "pulse"],
    "htn": ["hypertension", "high blood pressure"],
    "dm": ["diabetes", "diabetes mellitus"],
    "mi": ["myocardial infarction", "heart attack"],
    "cva": ["cerebrovascular accident", "stroke"],
    "sob": ["shortness of breath", "breathlessness"],
    "cad": ["coronary artery disease"],
    "chf": ["congestive heart failure", "heart failure"],
    "copd": ["chronic obstructive pulmonary disease", "chronic lung disease"],
    "iv": ["intravenous", "vein"],
    "po": ["by mouth", "orally"],
    "prn": ["as needed"],
    "bid": ["twice a day", "twice daily"],
    "tid": ["three times a day", "three times daily"],
    "qd": ["every day", "daily"],
    "qid": ["four times a day"],
    "ecg": ["electrocardiogram", "heart tracing"],
    "ekg": ["electrocardiogram", "heart tracing"],
    "ct": ["computed tomography", "cat scan"],
    "mri": ["magnetic resonance imaging"],
    "wbc": ["white blood cell count", "leukocyte count"]
}

# Recognized medical measurement units (captures Unicode variations)
# Includes microliter variations (/µL, /μL, /uL, µL, μL, uL), molar, mass, volume, pressure, temperature
MEDICAL_UNIT_PATTERN = (
    r"(?:"
    r"cells\s*/\s*[µμu]?l|cells\s*/\s*mm[³3]|"
    r"/[µμu]?l|/mm[³3]|/mm3|"
    r"mmol/l|µmol/l|μmol/l|umol/l|mol/l|nmol/l|"
    r"mg/dl|g/dl|meq/l|mEq/L|"
    r"ng/ml|pg/ml|µg/ml|μg/ml|mcg/ml|mg/l|g/l|"
    r"iu/l|u/l|"
    r"[µμu]l|ml|dl|\bl\b|"
    r"kg|g|mg|mcg|[µμu]g|ug|ng|pg|"
    r"meq|iu|units?|"
    r"puffs?|drops?|tablets?|capsules?|patches?|"
    r"mmhg|bpm|beats/min|breaths/min|"
    r"°\s*[cf]|deg\s*[cf]|"
    r"%|percent"
    r")"
)

# Comprehensive Quantity RegEx:
# Captures prefix operators (<=, >=, ≤, ≥, ±, +/-, <, >, +, -),
# numbers (with commas e.g. 14,800, decimals e.g. 2.1, 0.5),
# and optional attached or space-separated medical units.
QUANTITY_REGEX = re.compile(
    r'(?<![a-zA-Z0-9])'
    r'(?:(?P<prefix>[≤≥<>±\+\-]|<=|>=|\+/-)\s*)?'
    r'(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)'
    r'(?:\s*(?P<unit>' + MEDICAL_UNIT_PATTERN + r'(?![a-zA-Z0-9])))?',
    re.IGNORECASE
)

# Standalone unit extractor pattern (for standalone mentions)
STANDALONE_UNIT_REGEX = re.compile(
    r'(?<![a-zA-Z0-9])(' + MEDICAL_UNIT_PATTERN + r')(?![a-zA-Z0-9])',
    re.IGNORECASE
)


# =============================================================================
# Normalization & Extraction Helpers
# =============================================================================

def normalize_unicode_for_comparison(text: str) -> str:
    """
    Normalizes equivalent Unicode representations ONLY for comparison purposes.
    Preserves clinical meaning without modifying displayed text.
    
    Equivalences normalized:
    - Micro signs: U+03BC (Greek μ) and U+00B5 (Micro sign µ) both represent micro (10^-6)
    - Comparison: ≤ and <=, ≥ and >=, ± and +/-
    - Dashes/minus: − (U+2212) and – (U+2013) to -
    - Degrees: ° (U+00B0)
    - Non-breaking and thin spaces
    """
    if not text:
        return ""
    t = text
    # Micro sign normalization: Greek small mu and capital mu -> micro sign (µ)
    t = t.replace("\u03bc", "\u00b5").replace("\u039c", "\u00b5")
    # Minus and dash normalization
    t = t.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    # Comparison and tolerance operators
    t = t.replace("\u2264", "<=").replace("\u2265", ">=").replace("\u00b1", "+/-")
    # Degree symbols
    t = t.replace("\u02da", "°").replace("\u00ba", "°")
    # Whitespace normalization
    t = re.sub(r"[\u00a0\u2009\u202f\xa0\s]+", " ", t).strip()
    return t

# Alias for backwards compatibility
normalize_for_comparison = normalize_unicode_for_comparison

def normalize_unit_for_comparison(unit: str) -> str:
    """
    Normalizes a unit string for equivalence comparison without altering clinical semantics.
    E.g. '/µL', '/μL', and '/uL' all represent per-microliter and normalize to '/µl'.
    However, '/µL' does NOT normalize to '/l' (per liter), as that is a 1,000,000-fold discrepancy.
    """
    if not unit:
        return ""
    u = unit.lower().strip()
    # Normalize Greek mu to micro sign
    u = u.replace("\u03bc", "\u00b5")
    # Normalize spacing around slashes
    u = re.sub(r"\s*/\s*", "/", u)
    
    # Microliter representations: /ul, /µl, /μl -> /µl
    u = re.sub(r"^/u(l|L)$", r"/µ\1", u)
    u = re.sub(r"^u(l|L)$", r"µ\1", u)
    u = re.sub(r"^cells\s*/\s*[uµμ]l$", "cells/µl", u)
    u = re.sub(r"^/mm[³3]$", "/mm3", u)
    u = re.sub(r"^cells\s*/\s*mm[³3]$", "cells/mm3", u)
    
    # Microgram representations: mcg, ug, µg, μg -> µg
    if u in ("mcg", "µg", "ug"):
        u = "µg"
    elif u in ("mcg/ml", "µg/ml", "ug/ml"):
        u = "µg/ml"
    
    # Millimoles / Liter
    if u in ("mmol/l", "mmol / l"):
        u = "mmol/l"
        
    # Degrees
    u = re.sub(r"^(?:deg\s*|°\s*)([cf])$", r"°\1", u)
    
    # Plural units to singular for comparison
    if u in ("units", "tablets", "capsules", "puffs", "drops", "patches"):
        u = u[:-1]
        
    return u

def normalize_prefix_for_comparison(prefix: Optional[str]) -> str:
    """Normalizes comparison / tolerance operators for comparison."""
    if not prefix:
        return ""
    p = prefix.strip()
    p = p.replace("\u2264", "<=").replace("\u2265", ">=").replace("\u00b1", "+/-")
    p = p.replace("\u2212", "-")
    return p

def extract_quantities(text: str) -> List[Dict[str, Any]]:
    """
    Extracts structured quantities (numbers with optional comparison prefixes and attached units)
    from text while preserving full original Unicode characters.
    """
    items = []
    for m in QUANTITY_REGEX.finditer(text):
        raw = m.group(0).strip()
        num_str = m.group("number")
        unit_raw = m.group("unit") or ""
        prefix_raw = m.group("prefix") or ""
        
        # Clean comma formatting for numeric comparison
        val_clean = num_str.replace(",", "").strip()
        try:
            val = float(val_clean)
        except ValueError:
            val = None

        items.append({
            "raw": raw,
            "number_str": num_str,
            "value": val,
            "unit_raw": unit_raw,
            "unit_norm": normalize_unit_for_comparison(unit_raw),
            "prefix_raw": prefix_raw,
            "prefix_norm": normalize_prefix_for_comparison(prefix_raw)
        })
    return items

def extract_numbers(text: str) -> List[str]:
    """
    Extracts all numeric tokens from text, properly recognizing comma-formatted numbers
    (e.g. '14,800') and decimals (e.g. '2.1', '0.5') rather than splitting them.
    """
    quantities = extract_quantities(text)
    return [q["number_str"] for q in quantities]

def extract_percentages(text: str) -> List[str]:
    """Extract percentage expressions like 15%, 0.5 percent."""
    return re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%|percent)\b", text, re.IGNORECASE)

def extract_dosages(text: str) -> List[str]:
    """Extract medication dosages such as 500mg, 500 mg, 0.5 mg, 10 ml, 2 puffs."""
    dosages = []
    quantities = extract_quantities(text)
    dosage_units = {
        "mg", "mcg", "µg", "μg", "ug", "g", "kg", "ml", "meq",
        "units", "unit", "puffs", "puff", "tablets", "tablet", "capsules", "capsule"
    }
    for q in quantities:
        if q["unit_norm"] in dosage_units or (q["unit_raw"].lower() in dosage_units):
            dosages.append(q["raw"])
    return dosages

def extract_dates(text: str) -> List[str]:
    """Extract date or duration expressions."""
    patterns = [
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b",
        r"\b\d+\s+(?:days?|weeks?|months?|years?|hours?|hrs?)\b"
    ]
    matches = []
    for pat in patterns:
        matches.extend(re.findall(pat, text, re.IGNORECASE))
    return matches

def extract_units(text: str) -> List[str]:
    """Extract recognized measurement units from text while preserving exact Unicode."""
    found = []
    for m in STANDALONE_UNIT_REGEX.finditer(text):
        found.append(m.group(0).strip())
    return found

def extract_terms(text: str, term_set: set) -> List[str]:
    """Extract words present in the given term set, with Unicode support."""
    words = re.findall(r"\b[\w'-]+\b", text.lower())
    return [w for w in words if w in term_set]

def extract_abbreviations(text: str) -> List[str]:
    """Find known abbreviations present in the text."""
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    return [w for w in words if w in COMMON_ABBREVIATIONS]

def extract_pending_terms(text: str) -> List[str]:
    """Extract phrases indicating pending or interim status."""
    text_lower = text.lower()
    found = []
    for term in PENDING_TERMS:
        if re.search(r"\b" + re.escape(term) + r"\b", text_lower):
            found.append(term)
    return found


# =============================================================================
# Quantity and Unit Comparison Safeguard
# =============================================================================

def compare_quantities_and_units(orig_text: str, simp_text: str) -> Dict[str, Any]:
    """
    Performs detailed comparison between source and simplified quantities and units.
    Does NOT rely on crude digit-only comparison.
    
    Verifies:
    1. Quantity-level alignment: checks if a number changed its associated unit (e.g. 14,800/µL -> 14,800/L).
    2. Dosage modifications: checks if a numeric value was altered for a given unit (e.g. 500 mg -> 0.5 mg).
    3. Dropped units: checks if a unit was removed while the number remained (e.g. 2.1 mmol/L -> 2.1).
    4. Dropped or introduced numbers: checks if numbers in source are absent in output.
    5. Unicode equivalence: normalizes equivalent Unicode units (e.g. µ and μ) only for comparison.
    """
    orig_q = extract_quantities(orig_text)
    simp_q = extract_quantities(simp_text)
    
    unit_issues: List[str] = []
    number_issues: List[str] = []
    
    # Track which simplified quantities have been matched
    matched_simp_indices = set()
    
    for o in orig_q:
        o_val = o["value"]
        o_unit_norm = o["unit_norm"]
        o_prefix_norm = o["prefix_norm"]
        
        # 1. Exact match on value + normalized unit + normalized prefix
        exact_match_idx = None
        for i, s in enumerate(simp_q):
            if i in matched_simp_indices:
                continue
            if s["value"] == o_val and s["unit_norm"] == o_unit_norm and s["prefix_norm"] == o_prefix_norm:
                exact_match_idx = i
                break
                
        if exact_match_idx is not None:
            matched_simp_indices.add(exact_match_idx)
            continue
            
        # 2. Check if the value exists in simplified output, but with a CHANGED or DROPPED unit
        same_val_diff_unit_idx = None
        for i, s in enumerate(simp_q):
            if i in matched_simp_indices:
                continue
            if s["value"] == o_val:
                same_val_diff_unit_idx = i
                break
                
        if same_val_diff_unit_idx is not None:
            s_match = simp_q[same_val_diff_unit_idx]
            matched_simp_indices.add(same_val_diff_unit_idx)
            
            if o_unit_norm and not s_match["unit_norm"]:
                unit_issues.append(
                    f"Measurement unit dropped: Source '{o['raw']}' was simplified to '{s_match['raw']}' without units."
                )
            elif o_unit_norm != s_match["unit_norm"]:
                unit_issues.append(
                    f"Measurement unit altered: '{o['raw']}' in source was changed to '{s_match['raw']}' in output "
                    f"(unit '{o['unit_raw']}' changed to '{s_match['unit_raw']}')."
                )
            elif o_prefix_norm != s_match["prefix_norm"]:
                unit_issues.append(
                    f"Comparison symbol changed for '{o['raw']}': prefix '{o['prefix_raw']}' altered in output."
                )
            continue
            
        # 3. Check if the unit exists in simplified output, but with an ALTERED numeric value (e.g. 500 mg -> 0.5 mg)
        same_unit_diff_val_idx = None
        if o_unit_norm:
            for i, s in enumerate(simp_q):
                if i in matched_simp_indices:
                    continue
                if s["unit_norm"] == o_unit_norm and s["value"] != o_val:
                    same_unit_diff_val_idx = i
                    break
                    
        if same_unit_diff_val_idx is not None:
            s_match = simp_q[same_unit_diff_val_idx]
            matched_simp_indices.add(same_unit_diff_val_idx)
            number_issues.append(
                f"Numeric value altered for unit '{o['unit_raw']}': '{o['raw']}' in source replaced by '{s_match['raw']}' in output."
            )
            continue
            
        # 4. If neither value nor unit matched, this quantity was omitted
        if o_unit_norm:
            unit_issues.append(f"Quantity with unit '{o['raw']}' is missing from output.")
        else:
            number_issues.append(f"Number '{o['number_str']}' in source is missing from output.")
            
    # Check for leftover unmatched quantities introduced in simplified output
    for i, s in enumerate(simp_q):
        if i not in matched_simp_indices:
            if s["unit_norm"]:
                unit_issues.append(f"New measurement/quantity '{s['raw']}' introduced in output.")
            else:
                number_issues.append(f"New number '{s['number_str']}' introduced in output.")
                
    return {
        "unit_issues": unit_issues,
        "number_issues": number_issues,
        "orig_quantities": [q["raw"] for q in orig_q],
        "simp_quantities": [q["raw"] for q in simp_q],
        "orig_numbers": [q["number_str"] for q in orig_q],
        "simp_numbers": [q["number_str"] for q in simp_q]
    }


# =============================================================================
# Main Safety Checks Evaluator
# =============================================================================

def run_safety_checks(original_text: str, simplified_text: str) -> Dict[str, Any]:
    """
    Executes rigorous rule-based heuristic checks comparing source text and simplified output.
    
    Safeguard Categories:
    1. Numbers & Quantities (handles comma formatting, decimals, symbols)
    2. Measurement Units & Dosages (preserves Unicode, detects unit errors like /µL -> /L, 500mg -> 0.5mg)
    3. Negation & Polarity (detects lost or introduced negation, recognizes semantic equivalents like afebrile)
    4. Clinical Uncertainty & Hedging (detects lost or added uncertainty)
    5. Pending Tests & Preliminary Results (flags omitted or finalized pending statuses)
    6. Dates, Timeframes & Percentages
    7. Clinical Abbreviations & Technical Expansions
    
    Returns structured results with an overall status and detailed check items.
    """
    checks = []
    has_warning = False

    try:
        # Run detailed quantity and unit comparison
        q_comp = compare_quantities_and_units(original_text, simplified_text)
        
        # ---------------------------------------------------------------------
        # 1. Numbers & Quantities
        # ---------------------------------------------------------------------
        number_issues = q_comp["number_issues"]
        if number_issues:
            has_warning = True
            checks.append({
                "name": "Numbers & Quantities",
                "status": "warning",
                "message": "Numeric discrepancy detected between source and output.",
                "details": "; ".join(number_issues),
                "original_found": q_comp["orig_numbers"],
                "simplified_found": q_comp["simp_numbers"]
            })
        else:
            checks.append({
                "name": "Numbers & Quantities",
                "status": "passed",
                "message": "All numerical values match or none were present.",
                "details": f"Preserved numbers: {', '.join(q_comp['orig_numbers']) if q_comp['orig_numbers'] else 'None'}",
                "original_found": q_comp["orig_numbers"],
                "simplified_found": q_comp["simp_numbers"]
            })

        # ---------------------------------------------------------------------
        # 2. Measurement Units & Dosages
        # ---------------------------------------------------------------------
        unit_issues = q_comp["unit_issues"]
        orig_dosages = extract_dosages(original_text)
        simp_dosages = extract_dosages(simplified_text)
        
        # Check for missing dosages in addition to quantity checks
        for d in orig_dosages:
            d_norm = normalize_for_comparison(d).lower()
            if not any(d_norm in normalize_for_comparison(sd).lower() for sd in simp_dosages):
                if not any(d in issue for issue in unit_issues):
                    unit_issues.append(f"Original dosage '{d}' may have been altered or omitted.")

        if unit_issues:
            has_warning = True
            checks.append({
                "name": "Measurement Units & Dosages",
                "status": "warning",
                "message": "Measurement unit or dosage discrepancy detected.",
                "details": "; ".join(unit_issues),
                "original_found": q_comp["orig_quantities"],
                "simplified_found": q_comp["simp_quantities"]
            })
        elif q_comp["orig_quantities"]:
            checks.append({
                "name": "Measurement Units & Dosages",
                "status": "passed",
                "message": "All measurement units and clinical quantities preserved.",
                "details": f"Verified units and quantities: {', '.join(q_comp['orig_quantities'])}",
                "original_found": q_comp["orig_quantities"],
                "simplified_found": q_comp["simp_quantities"]
            })
        else:
            checks.append({
                "name": "Measurement Units & Dosages",
                "status": "passed",
                "message": "No specific measurement units or dosages detected in input.",
                "details": "None detected",
                "original_found": [],
                "simplified_found": []
            })

        # ---------------------------------------------------------------------
        # 3. Negation & Polarity
        # ---------------------------------------------------------------------
        orig_negations = extract_terms(original_text, NEGATION_TERMS)
        simp_negations = extract_terms(simplified_text, NEGATION_TERMS)
        
        # Account for semantic equivalents (e.g. afebrile -> without fever)
        orig_has_afebrile = "afebrile" in original_text.lower()
        simp_has_without_fever = "without fever" in simplified_text.lower() or "no fever" in simplified_text.lower()
        
        negation_lost = bool(orig_negations and not simp_negations)
        if negation_lost and orig_has_afebrile and simp_has_without_fever:
            negation_lost = False  # afebrile correctly translated to without fever

        negation_added = bool(not orig_negations and simp_negations)
        if negation_added and orig_has_afebrile and simp_has_without_fever:
            negation_added = False

        if negation_lost:
            has_warning = True
            checks.append({
                "name": "Negation & Inversion",
                "status": "warning",
                "message": "Critical: Source negation terms are missing in the simplified output.",
                "details": f"Source contained negative terms ({', '.join(orig_negations)}), but none were detected in output. Meaning may be reversed.",
                "original_found": orig_negations,
                "simplified_found": simp_negations
            })
        elif negation_added:
            has_warning = True
            checks.append({
                "name": "Negation & Inversion",
                "status": "warning",
                "message": "Negation introduced in simplified text that was not present in source.",
                "details": f"Output contains negative terms ({', '.join(simp_negations)}), but source was affirmative. Check for meaning reversal.",
                "original_found": orig_negations,
                "simplified_found": simp_negations
            })
        else:
            checks.append({
                "name": "Negation & Inversion",
                "status": "passed",
                "message": "Negation polarity appears consistent between source and output.",
                "details": f"Source negations: {', '.join(orig_negations) if orig_negations else 'None'}; Output negations: {', '.join(simp_negations) if simp_negations else 'None'}",
                "original_found": orig_negations,
                "simplified_found": simp_negations
            })

        # ---------------------------------------------------------------------
        # 4. Clinical Uncertainty / Hedging
        # ---------------------------------------------------------------------
        orig_uncertainty = extract_terms(original_text, UNCERTAINTY_TERMS)
        simp_uncertainty = extract_terms(simplified_text, UNCERTAINTY_TERMS)

        uncertainty_details = []
        if orig_uncertainty and not simp_uncertainty:
            uncertainty_details.append(
                f"Uncertainty terms ({', '.join(orig_uncertainty)}) in source may have been converted to definitive statements."
            )
        elif not orig_uncertainty and simp_uncertainty:
            uncertainty_details.append(
                f"Uncertainty terms ({', '.join(simp_uncertainty)}) added in simplified text."
            )

        if uncertainty_details:
            checks.append({
                "name": "Clinical Uncertainty / Hedging",
                "status": "info",
                "message": "Change in clinical certainty phrasing detected.",
                "details": "; ".join(uncertainty_details),
                "original_found": orig_uncertainty,
                "simplified_found": simp_uncertainty
            })
        else:
            checks.append({
                "name": "Clinical Uncertainty / Hedging",
                "status": "passed",
                "message": "Clinical hedging / certainty phrasing appears consistent.",
                "details": f"Source: {', '.join(orig_uncertainty) if orig_uncertainty else 'None'}; Output: {', '.join(simp_uncertainty) if simp_uncertainty else 'None'}",
                "original_found": orig_uncertainty,
                "simplified_found": simp_uncertainty
            })

        # ---------------------------------------------------------------------
        # 5. Pending Tests & Preliminary Results
        # ---------------------------------------------------------------------
        orig_pending = extract_pending_terms(original_text)
        simp_pending = extract_pending_terms(simplified_text)

        if orig_pending and not simp_pending:
            has_warning = True
            checks.append({
                "name": "Pending Tests & Preliminary Results",
                "status": "warning",
                "message": "Pending / interim test result indicator was omitted or altered in the simplified output.",
                "details": (
                    f"Source indicated unfinalized/pending test status ({', '.join(orig_pending)}), "
                    "but no pending indicator was detected in the output. Readers may assume results were completed or definitive."
                ),
                "original_found": orig_pending,
                "simplified_found": simp_pending
            })
        elif orig_pending and simp_pending:
            checks.append({
                "name": "Pending Tests & Preliminary Results",
                "status": "passed",
                "message": "Pending / preliminary test status preserved in output.",
                "details": f"Preserved pending status: {', '.join(orig_pending)}",
                "original_found": orig_pending,
                "simplified_found": simp_pending
            })
        else:
            checks.append({
                "name": "Pending Tests & Preliminary Results",
                "status": "passed",
                "message": "No pending test results detected in input.",
                "details": "None detected",
                "original_found": [],
                "simplified_found": []
            })

        # ---------------------------------------------------------------------
        # 6. Dates, Timeframes & Percentages
        # ---------------------------------------------------------------------
        orig_pct = extract_percentages(original_text)
        simp_pct = extract_percentages(simplified_text)
        orig_dates = extract_dates(original_text)
        simp_dates = extract_dates(simplified_text)

        date_pct_issues = []
        if set(orig_pct) != set(simp_pct) and (orig_pct or simp_pct):
            date_pct_issues.append("Percentages differ between source and output")
        if set(orig_dates) != set(simp_dates) and (orig_dates or simp_dates):
            date_pct_issues.append("Timeframes or dates differ between source and output")

        if date_pct_issues:
            has_warning = True
            checks.append({
                "name": "Dates, Timeframes & Percentages",
                "status": "warning",
                "message": "Discrepancy in dates or percentages detected.",
                "details": "; ".join(date_pct_issues),
                "original_found": orig_pct + orig_dates,
                "simplified_found": simp_pct + simp_dates
            })
        else:
            checks.append({
                "name": "Dates, Timeframes & Percentages",
                "status": "passed",
                "message": "Dates, timeframes, and percentages are consistent or none detected.",
                "details": "No mismatches detected",
                "original_found": orig_pct + orig_dates,
                "simplified_found": simp_pct + simp_dates
            })

        # ---------------------------------------------------------------------
        # 7. Clinical Abbreviations & Technical Expansions
        # ---------------------------------------------------------------------
        orig_abbrs = extract_abbreviations(original_text)
        abbr_expansions = []
        simp_lower = simplified_text.lower()
        for abbr in orig_abbrs:
            expansions = COMMON_ABBREVIATIONS.get(abbr, [])
            expanded = any(exp in simp_lower for exp in expansions)
            if expanded:
                abbr_expansions.append(f"'{abbr.upper()}' expanded into plain language")
            elif abbr not in simp_lower:
                abbr_expansions.append(f"'{abbr.upper()}' replaced or omitted")

        if orig_abbrs:
            checks.append({
                "name": "Clinical Abbreviations",
                "status": "info",
                "message": f"Detected abbreviations: {', '.join([a.upper() for a in set(orig_abbrs)])}.",
                "details": "; ".join(abbr_expansions) if abbr_expansions else "Abbreviations retained in output.",
                "original_found": list(set(orig_abbrs)),
                "simplified_found": []
            })

        # ---------------------------------------------------------------------
        # 8. Conservative Copying / Lexical Overlap (Paper Section IV-B & Table II)
        # ---------------------------------------------------------------------
        import difflib
        norm_orig = re.sub(r"\s+", " ", original_text.strip().lower())
        norm_simp = re.sub(r"\s+", " ", simplified_text.strip().lower())
        copy_similarity = round(
            float(difflib.SequenceMatcher(None, norm_orig, norm_simp).ratio()), 4
        )
        is_exact_copy = (norm_orig == norm_simp and bool(norm_orig))
        copy_pct = round(copy_similarity * 100, 1)

        if is_exact_copy:
            checks.append({
                "name": "Conservative Copying / Overlap",
                "status": "info",
                "message": "Output is an exact copy of the source text (100% similarity).",
                "details": (
                    "Exact-copy baseline alert: High SARI/ROUGE scores can occur without genuine simplification "
                    "when a model copies source sentences verbatim. Consider checking readability calibration."
                ),
                "original_found": [],
                "simplified_found": [f"{copy_pct}% similar"]
            })
        elif copy_similarity >= 0.85:
            checks.append({
                "name": "Conservative Copying / Overlap",
                "status": "info",
                "message": f"High lexical similarity ({copy_pct}%) — minimal simplification detected.",
                "details": (
                    "The model retained most of the original wording and structure. "
                    "This mirrors the conservative copying behavior documented for BART-large and FLAN-T5-XL in the paper."
                ),
                "original_found": [],
                "simplified_found": [f"{copy_pct}% similar"]
            })
        else:
            checks.append({
                "name": "Conservative Copying / Overlap",
                "status": "passed",
                "message": f"Substantial rephrasing detected ({copy_pct}% source similarity).",
                "details": "Output differs meaningfully from the source text; review clinical meaning checks carefully.",
                "original_found": [],
                "simplified_found": [f"{copy_pct}% similar"]
            })

        overall_status = (
            "Review recommended: a measurement unit, number, pending result, or negation may have changed"
            if has_warning
            else "Automated heuristic checks passed (no obvious pattern mismatch detected)"
        )

        return {
            "overall_status": overall_status,
            "has_warnings": has_warning,
            "copy_similarity": copy_similarity,
            "is_exact_copy": is_exact_copy,
            "checks": checks,
            "disclaimer": (
                "These are rule-based heuristic pattern checks designed to identify common simplification errors "
                "(such as dropped units, altered dosages, inverted negation, or omitted pending test statuses). "
                "Passing automated checks does not guarantee medical accuracy, clinical completeness, or patient safety."
            )
        }

    except Exception as e:
        return {
            "overall_status": "Unable to complete all checks",
            "has_warnings": True,
            "checks": [
                {
                    "name": "Check Execution",
                    "status": "error",
                    "message": "An error occurred while evaluating heuristic safety checks.",
                    "details": str(e),
                    "original_found": [],
                    "simplified_found": []
                }
            ],
            "disclaimer": "Passing automated checks does not guarantee medical accuracy. An exception occurred during safety evaluation."
        }
