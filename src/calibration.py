"""
Confidence calibration and Precision-vs-Coverage analysis for clinician-in-the-loop routing.

Computes sequence-level probability confidence from causal LM generation scores:
    confidence = 0.5 * exp(mean_logprob) + 0.5 * min_token_prob
and routes low-confidence outputs to human clinician review (`NEEDS_HUMAN_REVIEW`).
"""

import math
from pathlib import Path
from typing import Dict, List, Tuple


def sequence_confidence_from_scores(
    transition_scores: List[float],
    dose_guard_passed: bool = True,
) -> float:
    """
    Convert per-token log-probabilities into a calibrated [0, 1] confidence score.
    If deterministic dose_guard fails, forces confidence to 0.0 so a clinician always reviews.
    """
    if not dose_guard_passed:
        return 0.0
    if not transition_scores:
        return 0.5
    mean_lp = sum(transition_scores) / len(transition_scores)
    probs = [math.exp(min(0.0, lp)) for lp in transition_scores]
    geom_mean_prob = math.exp(min(0.0, mean_lp))
    min_prob = min(probs)
    return round(0.5 * geom_mean_prob + 0.5 * min_prob, 4)


def compute_precision_coverage_curve(
    records: List[Dict],
    num_thresholds: int = 21,
) -> Tuple[List[Dict], Dict]:
    """
    Given evaluation records with {'correct': bool, 'confidence': float}, sweep confidence
    thresholds to compute Precision (accuracy among auto-accepted) vs Coverage (% auto-accepted).
    """
    if not records:
        return [], {"auc_rc": 0.0, "precision_at_80_cov": 0.0}

    curve: List[Dict] = []
    for i in range(num_thresholds):
        tau = round(i / (num_thresholds - 1), 2)
        accepted = [r for r in records if r["confidence"] >= tau]
        cov = len(accepted) / len(records)
        if accepted:
            prec = sum(1 for r in accepted if r["correct"]) / len(accepted)
        else:
            prec = 1.0
        curve.append(
            {
                "threshold": tau,
                "coverage": round(cov, 4),
                "precision": round(prec, 4),
                "accepted_count": len(accepted),
                "routed_to_human": len(records) - len(accepted),
            }
        )

    # Sort by coverage ascending for trapezoidal Area Under Precision-Coverage Curve
    sorted_pts = sorted(curve, key=lambda x: x["coverage"])
    auc = 0.0
    for a, b in zip(sorted_pts[:-1], sorted_pts[1:]):
        dc = b["coverage"] - a["coverage"]
        auc += 0.5 * (a["precision"] + b["precision"]) * dc

    cov_80_candidates = [pt for pt in curve if pt["coverage"] >= 0.80]
    prec_80 = max((pt["precision"] for pt in cov_80_candidates), default=0.0)
    summary = {
        "full_coverage_precision": round(
            sum(1 for r in records if r["correct"]) / len(records), 4
        ),
        "precision_at_ge_80_coverage": round(prec_80, 4),
        "area_under_precision_coverage": round(auc, 4),
    }
    return curve, summary


def plot_precision_coverage(curve: List[Dict], out_path: Path, title: str = "Precision vs. Coverage") -> None:
    if not curve:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pts = sorted(curve, key=lambda x: x["coverage"])
    covs = [p["coverage"] * 100 for p in pts]
    precs = [p["precision"] * 100 for p in pts]

    plt.figure(figsize=(6.5, 4.2))
    plt.plot(covs, precs, marker="o", linewidth=2, label="SLM Confidence Routing")
    if pts:
        full_acc = next((p["precision"] * 100 for p in pts if p["coverage"] == 1.0), precs[-1])
        plt.axhline(full_acc, linestyle="--", color="gray", label=f"No Routing ({full_acc:.1f}%)")
    plt.xlabel("Coverage (% Auto-Drafted without Escalation)")
    plt.ylabel("Precision (% Exact Match on Auto-Drafted)")
    plt.title(title)
    plt.xlim(0, 102)
    plt.ylim(0, 105)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
