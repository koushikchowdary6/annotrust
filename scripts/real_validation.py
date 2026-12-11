"""Benchmark unmodified Annotrust on Snow RTE with and without injected labels."""

import json
import platform
from dataclasses import asdict
from statistics import mean, pstdev

import numpy as np
import pandas as pd
import scipy
from scipy.stats import spearmanr
from scripts.fetch_real_data import DATA, HASHES, ROOT, SOURCE, load_rte

from annotrust import ScanConfig, __version__, scan

ATTACKS = ("careless", "colluding", "poisoning")
RATES = (0.05, 0.10, 0.20)
SEEDS = (0, 1, 2, 3, 4)


def inject(crowd, gold, attack, rate, seed):
    """Add planted workers while retaining every original annotation."""
    if attack not in ATTACKS or not 0 < rate < 1:
        raise ValueError("Invalid attack or fraction")
    rng = np.random.default_rng(seed)
    templates = [rows for _, rows in crowd.groupby("annotator_id", sort=True)]
    count = max(1, round(len(templates) * rate / (1 - rate)))
    shared = templates[rng.integers(len(templates))]
    shared_gold = shared.item_id.map(gold).to_numpy()
    shared_labels = np.where(rng.random(len(shared)) < 0.65, shared_gold, np.where(shared_gold == "0", "1", "0"))
    frames = [crowd]
    original_workers = set(crowd.annotator_id)
    planted = set()
    for index in range(count):
        worker = f"injected_{index}"
        if worker in original_workers:
            raise ValueError("Injected worker ID collision")
        frame = (shared if attack == "colluding" else templates[rng.integers(len(templates))]).copy()
        frame["annotator_id"] = worker
        if attack == "careless":
            frame["label"] = rng.choice(["0", "1"], len(frame))
        elif attack == "colluding":
            frame["label"] = shared_labels
        else:
            frame.loc[frame.item_id.map(gold).eq("0"), "label"] = "1"
        frames.append(frame)
        planted.add(worker)
    return pd.concat(frames, ignore_index=True), planted


def disagreement_flags(frame, config):
    votes = pd.crosstab(frame.item_id, frame.label)
    label = frame.label.to_numpy()
    other_ones = frame.item_id.map(votes.get("1", pd.Series(0, index=votes.index))).to_numpy() - (label == "1")
    other_zeros = frame.item_id.map(votes.get("0", pd.Series(0, index=votes.index))).to_numpy() - (label == "0")
    decisive = other_ones != other_zeros
    agrees = (label == "1") == (other_ones > other_zeros)
    worker = frame.loc[decisive, "annotator_id"]
    stats = pd.Series(agrees[decisive], index=worker).groupby(level=0).agg(["count", "mean"])
    return set(stats.index[(stats["count"] >= config.min_labels) & (stats["mean"] <= config.careless_max_accuracy)])


def score(workers, planted, flagged):
    tp = len(planted & flagged)
    fp = len(flagged - planted)
    fn = len(planted - flagged)
    tn = len(workers - planted - flagged)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if flagged else None,
        "recall": tp / (tp + fn),
        "fpr": fp / (fp + tn),
    }


def summarize(rows, method, metrics=("precision", "recall", "fpr")):
    summary = {}
    for metric in metrics:
        values = [row[method][metric] for row in rows if row[method][metric] is not None]
        summary[metric] = {
            "mean": mean(values) if values else None,
            "std": pstdev(values) if values else None,
            "defined_seeds": len(values),
        }
    return summary


def main():
    crowd, gold = load_rte(DATA)
    config = ScanConfig()
    clean = scan(crowd, config=config)
    true_accuracy = crowd.label.eq(crowd.item_id.map(gold)).groupby(crowd.annotator_id).mean()
    estimated = [row.ds_accuracy for row in clean.annotators]
    observed = [true_accuracy[row.annotator_id] for row in clean.annotators]
    rho = spearmanr(estimated, observed).statistic
    natural = {
        "items": len(gold),
        "annotations": len(crowd),
        "workers": len(clean.annotators),
        "majority_correct": sum(item.majority_label == gold[item.item_id] for item in clean.items),
        "dawid_skene_correct": sum(item.estimated_label == gold[item.item_id] for item in clean.items),
        "worker_accuracy_spearman": float(rho),
    }
    for method in ("majority", "dawid_skene"):
        natural[f"{method}_accuracy"] = natural[f"{method}_correct"] / natural["items"]

    scenarios = []
    for attack in ATTACKS:
        for rate in RATES:
            rows = []
            for seed in SEEDS:
                frame, planted = inject(crowd, gold, attack, rate, seed)
                workers = set(frame.annotator_id)
                result = scan(frame, config=config)
                flagged = {row.annotator_id for row in result.annotators if row.primary in ATTACKS}
                correct_type = {row.annotator_id for row in result.annotators if row.primary == attack}
                rows.append(
                    {
                        "seed": seed,
                        "injected_workers": len(planted),
                        "actual_fraction": len(planted) / len(workers),
                        "annotrust": score(workers, planted, flagged),
                        "annotrust_correct_type": score(workers, planted, correct_type),
                        "majority_disagreement": score(workers, planted, disagreement_flags(frame, config)),
                    }
                )
            scenarios.append(
                {
                    "attack": attack,
                    "target_fraction": rate,
                    "runs": rows,
                    "summary": {
                        method: summarize(rows, method)
                        for method in ("annotrust", "annotrust_correct_type", "majority_disagreement")
                    },
                }
            )
            print(attack, rate, flush=True)

    payload = {
        "source": SOURCE,
        "sha256": HASHES,
        "seeds": SEEDS,
        "config": asdict(config),
        "versions": {
            "annotrust": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "natural_quality": natural,
        "injected_attacks": scenarios,
    }
    path = ROOT / "results" / "real_validation.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(natural)


if __name__ == "__main__":
    main()
