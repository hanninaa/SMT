"""Bounding-box continuation score used by the BiomedParse adapter."""

def compute_continuation_score(
    decision: str,
    prob_score: float | None = None,
    num_extra_flags: int = 0,
    num_candidates: int = 1,
) -> tuple[float, str]:
    """Programmatic continuation recommendation for a bbox gate result.

    Returns (score, action) where action is "proceed" | "uncertain" | "abstain".
    Keeps review_major edge cases out of the prompt layer.
    """
    gate_quality_map = {
        "accept": 1.0,
        "review_minor": 0.65,
        "review_major": 0.2,
        "reject": 0.0,
    }
    gate_quality = gate_quality_map.get(decision, 0.0)

    # None = unknown confidence, not zero confidence
    det = 0.5 if prob_score is None else max(0.0, min(1.0, float(prob_score)))

    flag_penalty = min(0.3, 0.1 * max(0, int(num_extra_flags)))
    candidate_penalty = 0.1 if (num_candidates > 1 and decision == "review_major") else 0.0

    score = gate_quality + 0.2 * det - flag_penalty - candidate_penalty
    score = max(0.0, min(1.0, score))

    if decision == "reject" or score < 0.4:
        action = "abstain"
    elif score < 0.75:
        action = "uncertain"
    else:
        action = "proceed"

    return round(score, 4), action
