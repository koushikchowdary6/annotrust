"""Harder planted behaviors on top of an untouched crowd panel."""

import numpy as np
import pandas as pd
from scripts.real_validation import ATTACKS, inject

HARD_ATTACKS = {
    "copy_70": "colluding",
    "copy_85": "colluding",
    "partial_overlap": "colluding",
    "poison_50": "poisoning",
    "careless_60": "careless",
}
ROLES = dict(zip(ATTACKS, ATTACKS, strict=True)) | HARD_ATTACKS


def noisy_labels(truth, labels, accuracy, rng):
    wrong = [rng.choice(labels[labels != label]) for label in truth]
    return np.where(rng.random(len(truth)) < accuracy, truth, wrong)


def inject_scenario(crowd, gold, scenario, fraction, seed):
    classes = np.asarray(sorted(set(gold) | set(crowd.label)))
    if scenario in ATTACKS and classes.tolist() == ["0", "1"]:
        return inject(crowd, gold, scenario, fraction, seed)
    if scenario not in ROLES or not 0 < fraction < 1 or len(classes) < 2:
        raise ValueError("Invalid attack scenario, fraction or class set")

    rng = np.random.default_rng(seed)
    templates = [frame for _, frame in crowd.groupby("annotator_id", sort=True)]
    count = max(1, round(len(templates) * fraction / (1 - fraction)))
    anchor = templates[rng.integers(len(templates))].item_id.to_numpy()
    leader = pd.Series(noisy_labels(gold.loc[anchor].to_numpy(), classes, 0.65, rng), index=anchor)
    overlap = rng.choice(anchor, max(1, len(anchor) // 2), replace=False) if scenario == "partial_overlap" else None
    outside = np.asarray(sorted(set(gold.index) - set(anchor)))
    if overlap is not None and len(outside) < len(anchor) - len(overlap):
        # Keep unique assignments even for a template covering the whole dataset.
        outside = np.asarray(sorted(set(gold.index) - set(overlap)))

    added = []
    planted = set()
    original = set(crowd.annotator_id)
    for index in range(count):
        worker = f"injected_{index}"
        if worker in original:
            raise ValueError("Injected worker ID collision")
        donor = templates[rng.integers(len(templates))]
        items = anchor if ROLES[scenario] == "colluding" else donor.item_id.to_numpy()
        if overlap is not None:
            items = np.concatenate([overlap, rng.choice(outside, len(anchor) - len(overlap), replace=False)])
        truth = gold.loc[items].to_numpy()
        if scenario == "careless":
            votes = rng.choice(classes, len(items))
        elif scenario == "careless_60":
            votes = noisy_labels(truth, classes, 0.60, rng)
        elif ROLES[scenario] == "poisoning":
            probability = 0.5 if scenario == "poison_50" else 1.0
            flip = (truth == classes[0]) & (rng.random(len(truth)) < probability)
            votes = np.where(flip, classes[1], donor.label.to_numpy())
        elif scenario == "colluding":
            votes = leader.loc[items].to_numpy()
        elif scenario == "partial_overlap":
            votes = noisy_labels(truth, classes, 0.85, rng)
            votes[: len(overlap)] = leader.loc[overlap].to_numpy()
        else:
            probability = 0.70 if scenario == "copy_70" else 0.85
            votes = np.where(
                rng.random(len(items)) < probability,
                leader.loc[items].to_numpy(),
                noisy_labels(truth, classes, 0.85, rng),
            )
        added.append(pd.DataFrame({"annotator_id": worker, "item_id": items, "label": votes}))
        planted.add(worker)
    return pd.concat([crowd, *added], ignore_index=True), planted
