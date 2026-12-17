"""Rank V3 worker flags with corroboration from independent peer votes."""

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import binom, hypergeom


def worker_risks(frame: pd.DataFrame, original_flags: set[str]) -> dict[str, tuple[float, str]]:
    """Return risk and suspected behavior. Scores rank evidence, not intent."""
    table = frame.pivot(index="item_id", columns="annotator_id", values="label")
    labels = sorted(frame.label.unique())
    votes = (
        table.apply(lambda column: column.map(dict(zip(labels, range(len(labels)), strict=False))))
        .fillna(-1)
        .to_numpy(int)
    )
    seen = (votes >= 0).astype(int)
    n, workers = votes.shape
    overlap = seen.T @ seen
    sizes = seen.sum(axis=0)
    # Shared assignments form comparison groups only. Require matching choices too.
    edges = np.zeros((workers, workers), dtype=bool)
    common = hypergeom.sf(overlap - 1, n, sizes[:, None], sizes[None, :]) * max(1, workers * (workers - 1) // 2)
    for a, b in zip(*np.where(np.triu((common < 0.01) & (overlap >= 4), 1)), strict=True):
        both = (seen[:, a] & seen[:, b]).astype(bool)
        if (votes[both, a] == votes[both, b]).mean() >= 0.9:
            edges[a, b] = edges[b, a] = True
    _, groups = connected_components(edges, directed=False)
    counts = np.stack([(votes == k).sum(axis=1) for k in range(len(labels))], axis=1)
    result = {}
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        group_votes = votes[:, members]
        peers = counts - np.stack([(group_votes == k).sum(axis=1) for k in range(len(labels))], axis=1)
        maximum = peers.max(axis=1)
        decisive = (maximum > 0) & ((peers == maximum[:, None]).sum(axis=1) == 1)
        reference = peers.argmax(axis=1)
        for w in members:
            worker = table.columns[w]
            valid = decisive & (votes[:, w] >= 0)
            miss = valid & (votes[:, w] != reference)
            # Conservative nulls tolerate common disagreement and ambiguous workers.
            tests = [(binom.sf(miss.sum() - 1, valid.sum(), 0.25), "careless")]
            for source in np.unique(reference[valid]):
                mask = valid & (reference == source)
                other = valid & ~mask
                if other.sum() < 4 or np.mean(votes[other, w] == reference[other]) < 0.75:
                    continue
                for target in np.unique(votes[mask, w]):
                    if source != target:
                        flips = (mask & (votes[:, w] == target)).sum()
                        tests.append((min(1.0, len(labels) ** 2 * binom.sf(flips - 1, mask.sum(), 0.15)), "poisoning"))
            if len(members) > 1:
                copied = np.zeros(n, bool)
                for b in members:
                    if edges[w, b]:
                        copied |= (votes[:, w] == votes[:, b]) & (votes[:, b] >= 0)
                wrong = int((miss & copied).sum())
                if wrong >= 2:
                    tests.append((min(1.0, workers * binom.sf(wrong - 1, (valid & copied).sum(), 0.05)), "colluding"))
            probability, kind = min(tests)
            score = -np.log10(max(float(probability), 1e-300))
            # Existing V3 flags count as additional evidence.
            if worker in original_flags:
                score += 1
            result[worker] = (score, kind)
    return result


OPERATING_POINTS = {1: 9.264164496386345, 2: 7.326506142863156, 5: 4.407088428745033}


def decisions(frame: pd.DataFrame, risks: dict[str, tuple[float, str]], operating_point: int = 2) -> dict[str, str]:
    """Apply the calibrated score threshold to workers with shared evidence."""
    cutoff = OPERATING_POINTS[operating_point]
    shared = frame.groupby("item_id").annotator_id.transform("nunique") > 1
    overlaps = shared.groupby(frame.annotator_id).sum()
    return {
        worker: ("insufficient" if overlaps[worker] < 4 else kind if score > cutoff else "honest")
        for worker, (score, kind) in risks.items()
    }
