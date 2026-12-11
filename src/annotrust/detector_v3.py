"""Group correlated workers before screening agreement and confusion."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from annotrust.config import ScanConfig
from annotrust.dawid_skene import DawidSkeneResult
from annotrust.detector_v2 import Evidence, Labels, classify
from annotrust.poison import find_targeted_flips
from annotrust.results import Flip, PairReport


@dataclass(frozen=True)
class WorkerSignals:
    labels: int
    agreement: float
    flip_rate: float
    directional: tuple[Flip, ...]


def select_pairs(pairs: list[PairReport], config: ScanConfig) -> list[PairReport]:
    selected = []
    for pair in pairs:
        flagged = (
            pair.kappa >= config.v3_kappa
            and pair.excess >= config.v3_excess
            and pair.joint_wrong >= config.v3_joint_wrong
        )
        selected.append(replace(pair, flagged=flagged, severity="high" if flagged else None))
    return sorted(selected, key=lambda pair: (not pair.flagged, -pair.score, pair.annotator_a, pair.annotator_b))


def collect_signals(
    labels: Labels,
    classes: list[str],
    fitted: DawidSkeneResult,
    evidence: list[Evidence],
    config: ScanConfig,
    confusion: NDArray[np.float64],
) -> list[WorkerSignals]:
    consensus = fitted.posterior.argmax(axis=1)
    screen = replace(config, poison_min_rate=0, poison_min_source_count=6, poison_min_flip_count=3)
    signals = []
    for column, independent in enumerate(evidence):
        observed = labels[:, column] >= 0
        count = int(observed.sum())
        agreement = float((labels[observed, column] == consensus[observed]).mean()) if count else 0.0
        flips = find_targeted_flips(confusion[column], fitted.posterior[observed].sum(axis=0), classes, screen)
        _, directional = classify(independent, config)
        named = tuple(
            replace(flip, source=classes[int(flip.source)], target=classes[int(flip.target)]) for flip in directional
        )
        signals.append(WorkerSignals(count, agreement, flips[0].rate if flips else 0, named))
    return signals


def screen_worker(signals: WorkerSignals, config: ScanConfig) -> str | None:
    if signals.labels < config.min_labels:
        return None
    low_agreement = signals.agreement <= config.v3_careless_accuracy
    if not low_agreement and signals.flip_rate < config.v3_poison_rate:
        return None
    if signals.directional:
        return "poisoning"
    return "careless" if low_agreement else "suspect"
