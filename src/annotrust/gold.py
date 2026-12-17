"""Opt-in calibration with item-level gold and V3 worker risk."""

import math

import numpy as np
from scipy.stats import binom

from annotrust.worker_quality import OPERATING_POINTS


def select_items(items, fraction=0.05, seed=20261217):
    if not 0 < fraction <= 1:
        raise ValueError("Gold fraction must be in (0, 1].")
    ordered = np.random.default_rng(seed).permutation(sorted(set(items)))
    return ordered[: max(20, math.ceil(len(ordered) * fraction))].tolist()


def calibrate(frame, gold, risks, target=2):
    if target not in OPERATING_POINTS or gold.empty or gold.index.has_duplicates or gold.isna().any():
        raise ValueError("Supply unique gold labels and a 1, 2 or 5 percent FPR target.")
    if not set(gold.index) <= set(frame.item_id):
        raise ValueError("Gold item IDs must occur in the annotation table.")
    answers = frame.loc[frame.item_id.isin(gold.index)].copy()
    answers["correct"] = answers.label.eq(answers.item_id.map(gold))
    counts = answers.groupby("annotator_id").correct.agg(["size", "sum"])
    reference = []
    rows = {}
    for worker, (risk, _) in risks.items():
        n, correct = map(int, counts.loc[worker]) if worker in counts.index else (0, 0)
        accuracy = correct / n if n else None
        score = float(risk)
        if n >= 3:
            score -= math.log10(max(float(binom.sf(n - correct - 1, n, 0.2)), 1e-300))
            if correct / n >= 0.8:
                reference.append(score)
        rows[worker] = dict(score=score, gold_answers=n, gold_accuracy=accuracy, low_confidence=n < 3)
    # Strict comparisons permit at most floor(n * target / 100) reference alerts.
    cutoff = sorted(reference, reverse=True)[len(reference) * target // 100] if reference else OPERATING_POINTS[target]
    for row in rows.values():
        row["alert"] = row["score"] > cutoff
    return dict(
        target_fpr=target / 100, threshold=cutoff, reference_workers=len(reference), gold_items=len(gold), workers=rows
    )
