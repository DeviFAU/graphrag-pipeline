from typing import Dict
from app.validation.evidence_checker import check_evidence
from app.validation.confidence_scorer import score
from app.config import CONFIDENCE_THRESHOLD


def validate(question: str, answer: str, vector_context: str, graph_context: str) -> Dict:
    context  = f"{vector_context}\n\n{graph_context}"
    sup, unsup, flagged = check_evidence(answer, context)
    conf    = score(sup, unsup, flagged)
    passed  = conf >= CONFIDENCE_THRESHOLD

    warning = None
    if not passed:
        warning = f"⚠️ Low confidence ({conf:.0%}). Claims may not be fully supported by sources."
    elif unsup:
        warning = f"Note: {len(unsup)} claim(s) could not be directly verified."

    return {
        "confidence":          conf,
        "passed_validation":   passed,
        "warning":             warning,
        "supported_claims":    sup,
        "unsupported_claims":  unsup,
        "flagged_phrases":     flagged,
        "validation_notes":    f"{len(sup)} supported, {len(unsup)} unsupported, {len(flagged)} flagged.",
    }
