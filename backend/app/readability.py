import re
from typing import Dict, Any
import textstat

def count_words(text: str) -> int:
    """Accurately count words by splitting on alphanumeric clusters and contractions."""
    if not text or not text.strip():
        return 0
    words = re.findall(r"\b[\w'-]+\b", text)
    return len(words)

def compute_readability(original_text: str, simplified_text: str) -> Dict[str, Any]:
    """
    Computes readability metrics independently for both original and simplified text using textstat.
    
    Metrics returned:
    - original_word_count
    - simplified_word_count
    - original_flesch_reading_ease
    - simplified_flesch_reading_ease
    - original_fk_grade
    - simplified_fk_grade
    - readability_delta (simplified FRE - original FRE; positive = easier to read)
    - fk_grade_delta (simplified FKG - original FKG; negative = lower grade level required)
    - reading_ease_status ('improved' | 'worsened' | 'unchanged')
    - grade_level_status ('improved' | 'worsened' | 'unchanged')
    - reading_ease_label (human-readable qualitative description)
    - grade_level_label (human-readable qualitative description)
    - is_improved (boolean flag indicating if readability actually improved overall)
    - is_short_text (Flag indicating if the text contains fewer than 15 words)
    - readability_note (Educational context stating formulas are estimates, not evidence of correctness)
    """
    orig_words = count_words(original_text)
    simp_words = count_words(simplified_text)

    # Protect against textstat errors on very short / degenerate strings
    try:
        orig_fre = round(float(textstat.flesch_reading_ease(original_text)), 2)
    except Exception:
        orig_fre = 0.0

    try:
        simp_fre = round(float(textstat.flesch_reading_ease(simplified_text)), 2)
    except Exception:
        simp_fre = 0.0

    try:
        orig_fk = round(float(textstat.flesch_kincaid_grade(original_text)), 2)
    except Exception:
        orig_fk = 0.0

    try:
        simp_fk = round(float(textstat.flesch_kincaid_grade(simplified_text)), 2)
    except Exception:
        simp_fk = 0.0

    fre_delta = round(simp_fre - orig_fre, 2)
    fk_delta = round(simp_fk - orig_fk, 2)

    # Threshold-based status classification (avoids claiming tiny float oscillations are improvements)
    # Flesch Reading Ease: higher is easier
    if fre_delta > 0.5:
        fre_status = "improved"
        fre_label = "Improved (Easier to read)"
    elif fre_delta < -0.5:
        fre_status = "worsened"
        fre_label = "Worsened (Harder to read)"
    else:
        fre_status = "unchanged"
        fre_label = "Approximately unchanged"

    # Flesch-Kincaid Grade: lower is easier (requires fewer years of education)
    if fk_delta < -0.3:
        fk_status = "improved"
        fk_label = "Improved (Lower grade level)"
    elif fk_delta > 0.3:
        fk_status = "worsened"
        fk_label = "Worsened (Higher grade level)"
    else:
        fk_status = "unchanged"
        fk_label = "Approximately unchanged"

    # Strict overall improvement indicator:
    # A text cannot be considered improved if Reading Ease decreased or Grade Level increased.
    is_improved = (
        (fre_status == "improved" and fk_status != "worsened") or
        (fk_status == "improved" and fre_status != "worsened")
    )

    is_short = (orig_words < 15 or simp_words < 15)

    if is_short:
        note = (
            "Caution: Input or output is relatively short (<15 words). Standard readability "
            "formulas like Flesch Reading Ease and Flesch-Kincaid Grade Level are calibrated on longer "
            "paragraphs and may be volatile or less reliable for isolated sentences. "
            "Readability formulas are statistical linguistic estimates and provide no evidence of medical accuracy or clinical correctness."
        )
    else:
        note = (
            "Readability formulas (such as Flesch Reading Ease and Flesch-Kincaid Grade Level) are statistical "
            "surface-level linguistic estimates based on sentence length and syllable counts. "
            "They do not evaluate clinical correctness, factual accuracy, or patient comprehension. "
            "A higher reading ease score does not guarantee medical validity, and a decrease in reading ease indicates text that is statistically harder to read."
        )

    # Med-EASi human reference calibration benchmarks reported in the paper (Table I)
    human_ref_fre = 45.19
    human_ref_fk_grade = 11.40
    fre_distance_from_ref = round(simp_fre - human_ref_fre, 2)
    fk_distance_from_ref = round(simp_fk - human_ref_fk_grade, 2)

    return {
        "original_word_count": orig_words,
        "simplified_word_count": simp_words,
        "original_flesch_reading_ease": orig_fre,
        "simplified_flesch_reading_ease": simp_fre,
        "original_fk_grade": orig_fk,
        "simplified_fk_grade": simp_fk,
        "readability_delta": fre_delta,
        "fk_grade_delta": fk_delta,
        "reading_ease_status": fre_status,
        "grade_level_status": fk_status,
        "reading_ease_label": fre_label,
        "grade_level_label": fk_label,
        "is_improved": is_improved,
        "is_short_text": is_short,
        "human_ref_fre": human_ref_fre,
        "human_ref_fk_grade": human_ref_fk_grade,
        "fre_distance_from_ref": fre_distance_from_ref,
        "fk_distance_from_ref": fk_distance_from_ref,
        "readability_note": note
    }
