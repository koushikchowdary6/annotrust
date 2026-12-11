"""Copy-group detection and worker evidence for the calibrated scan."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from annotrust.config import ScanConfig
from annotrust.dawid_skene import DawidSkeneResult, fit_dawid_skene
from annotrust.kappa import cohen_kappa
from annotrust.results import Flip, PairReport

Labels = NDArray[np.int64]


@dataclass(frozen=True)
class Evidence:
    agreement: float
    count: int
    flips: tuple[Flip, ...]


def components(size: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """Return connected components, including isolated workers."""
    parents = list(range(size))

    def root(node: int) -> int:
        while node != parents[node]:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    for first, second in edges:
        parents[root(second)] = root(first)
    groups: dict[int, list[int]] = defaultdict(list)
    for node in range(size):
        groups[root(node)].append(node)
    return list(groups.values())


def collapse(labels: Labels, groups: list[list[int]], classes: int) -> Labels:
    """Give each group one modal vote per item, omitting tied group votes."""
    columns = []
    for group in groups:
        votes = labels[:, group]
        counts = np.stack([(votes == label).sum(axis=1) for label in range(classes)], axis=1)
        winner = counts.argmax(axis=1)
        ties = (counts == counts.max(axis=1, keepdims=True)).sum(axis=1) > 1
        columns.append(np.where(ties, -1, winner))
    return np.stack(columns, axis=1)


def fit_groups(
    labels: Labels, worker_ids: list[str], classes: int, config: ScanConfig
) -> tuple[DawidSkeneResult, list[PairReport], list[Evidence], tuple[tuple[str, ...], ...]]:
    pairs = provisional_pairs(labels, worker_ids, classes, config)
    return fit_pair_groups(labels, worker_ids, classes, config, pairs)


def provisional_pairs(labels: Labels, worker_ids: list[str], classes: int, config: ScanConfig) -> list[PairReport]:
    # Exact copies get one provisional vote so a copied majority cannot vouch for itself.
    signatures: dict[bytes, list[int]] = defaultdict(list)
    for index, column in enumerate(labels.T):
        signatures[column.tobytes()].append(index)
    provisional = collapse(labels, list(signatures.values()), classes)
    fitted = fit_dawid_skene(provisional, classes, max_iter=config.max_iter, tol=config.tol, smoothing=config.smoothing)
    pairs, _ = copy_pairs(labels, fitted.posterior.argmax(axis=1), worker_ids, classes, config)
    return pairs


def fit_pair_groups(
    labels: Labels, worker_ids: list[str], classes: int, config: ScanConfig, pairs: list[PairReport]
) -> tuple[DawidSkeneResult, list[PairReport], list[Evidence], tuple[tuple[str, ...], ...]]:
    indices = {worker: index for index, worker in enumerate(worker_ids)}
    edges = [(indices[pair.annotator_a], indices[pair.annotator_b]) for pair in pairs if pair.flagged]
    groups = components(len(worker_ids), edges)
    matrix = collapse(labels, groups, classes)
    fitted = fit_dawid_skene(matrix, classes, max_iter=config.max_iter, tol=config.tol, smoothing=config.smoothing)
    evidence: list[Evidence | None] = [None] * len(worker_ids)
    for column, group in enumerate(groups):
        votes = matrix[:, column]
        log_reference = np.log(np.clip(fitted.posterior, 1e-300, 1.0))
        valid = votes >= 0
        log_reference[valid] -= np.log(np.clip(fitted.confusion[column][:, votes[valid]].T, 1e-12, 1.0))
        prediction = log_reference.argmax(axis=1)
        confidence = 1 / np.exp(log_reference - log_reference.max(axis=1, keepdims=True)).sum(axis=1)
        # An uncorroborated item supplies no worker-quality evidence.
        independent = ((matrix >= 0).sum(axis=1) - valid > 0) & (confidence >= 0.65)
        for index in group:
            keep = independent & (labels[:, index] >= 0)
            evidence[index] = worker_evidence(labels[keep, index], prediction[keep], classes)
    memberships = tuple(tuple(worker_ids[i] for i in group) for group in groups if len(group) > 1)
    return fitted, pairs, [value for value in evidence if value is not None], memberships


def copy_pairs(
    labels: Labels, reference: Labels, ids: list[str], classes: int, config: ScanConfig
) -> tuple[list[PairReport], list[tuple[int, int]]]:
    pairs: list[PairReport] = []
    edges = []
    observed = labels >= 0
    overlap_counts = observed.astype(np.int32).T @ observed.astype(np.int32)
    for i, j in zip(*np.where(np.triu(overlap_counts >= config.min_pair_overlap, 1)), strict=True):
        shared = observed[:, i] & observed[:, j]
        a, b, truth = labels[shared, i], labels[shared, j], reference[shared]
        overlap = len(a)
        kappa = cohen_kappa(a, b, classes)
        joint_wrong = int(((a == b) & (a != truth)).sum())
        both_wrong = int(((a != truth) & (b != truth)).sum())
        # Conditional independence null, allowing different accuracy and wrong-label preferences by class.
        expected_wrong = 0.0
        for actual in range(classes):
            on_class = truth == actual
            count = int(on_class.sum())
            if count:
                left = np.bincount(a[on_class], minlength=classes)
                right = np.bincount(b[on_class], minlength=classes)
                left[actual] = 0
                expected_wrong += float(left @ right) / count
        excess = (joint_wrong - expected_wrong) / overlap
        flagged = (
            kappa >= config.collusion_min_kappa and joint_wrong >= config.collusion_min_joint_wrong and excess >= 0.08
        )
        if flagged:
            edges.append((int(i), int(j)))
        pairs.append(
            PairReport(
                annotator_a=ids[i],
                annotator_b=ids[j],
                overlap=overlap,
                kappa=kappa,
                kappa_a_consensus=cohen_kappa(a, truth, classes),
                kappa_b_consensus=cohen_kappa(b, truth, classes),
                excess=excess,
                joint_wrong=joint_wrong,
                both_differ=both_wrong,
                wrong_agreement=joint_wrong / both_wrong if both_wrong else 0.0,
                score=excess,
                flagged=flagged,
                severity="high" if flagged else None,
                identical_rate=float((a == b).mean()),
                expected_joint_wrong=expected_wrong,
            )
        )
    pairs.sort(key=lambda pair: (not pair.flagged, -pair.score, pair.annotator_a, pair.annotator_b))
    return pairs, edges


def worker_evidence(votes: Labels, reference: Labels, classes: int) -> Evidence:
    counts = np.bincount(classes * reference + votes, minlength=classes**2).reshape(classes, classes)
    totals = counts.sum(axis=1)
    flips = []
    for source in range(classes):
        other = int(totals.sum() - totals[source])
        if not totals[source] or not other:
            continue
        wrong = counts[source].copy()
        wrong[source] = 0
        target = int(wrong.argmax())
        if wrong[target]:
            other_accuracy = float((counts.trace() - counts[source, source]) / other)
            flips.append(
                Flip(
                    str(source),
                    str(target),
                    float(wrong[target] / totals[source]),
                    float(wrong[target] / wrong.sum()),
                    other_accuracy,
                    float(totals[source]),
                )
            )
    return Evidence(float((votes == reference).mean()) if len(votes) else 0.0, len(votes), tuple(flips))


def classify(evidence: Evidence, config: ScanConfig) -> tuple[str | None, tuple[Flip, ...]]:
    if evidence.count < config.min_labels:
        return None, ()
    flips = tuple(
        flip
        for flip in evidence.flips
        if flip.source_count >= config.v2_min_source
        and evidence.count - flip.source_count >= config.v2_min_source
        and flip.concentration >= config.poison_min_concentration
        and flip.rate + flip.other_accuracy - 1 >= config.v2_asymmetry
        and flip.rate >= config.poison_min_rate
    )
    if flips:
        return "poisoning", flips
    return ("careless" if evidence.agreement <= config.v2_careless_accuracy else None), ()
