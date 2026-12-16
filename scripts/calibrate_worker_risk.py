"""Fit the V3 risk cutoff from the frozen development worker lists."""

import json
from dataclasses import replace
from itertools import product

import numpy as np
from scripts.evaluate_crowd import (
    ATTACKS,
    CONFIG,
    RESULTS,
    SOURCES,
    ScanConfig,
    dataset,
    inject_scenario,
    scan,
    worker_risks,
)


def main():
    config = json.loads(CONFIG.read_text())
    wrong, rate = config["v3"]
    cfg = replace(
        ScanConfig(detector="v3"), v3_joint_wrong=wrong, v3_poison_rate=rate, v2_asymmetry=0.75 if rate == 1.0 else 0.35
    )
    rows = []
    for name in SOURCES:
        crowd, gold = dataset(name, "dev")
        for attack, seed in [("clean", 0), *product(ATTACKS, range(2))]:
            frame, planted = (crowd, set()) if attack == "clean" else inject_scenario(crowd, gold, attack, 0.2, seed)
            fitted = scan(frame, cfg)
            risks = worker_risks(
                frame,
                {
                    w.annotator_id
                    for w in fitted.annotators
                    if w.primary in {"poisoning", "careless", "colluding", "suspect"}
                },
            )
            for worker, (score, kind) in risks.items():
                rows.append((name, attack, seed, worker, worker in planted, score, kind))
    best = None
    for cutoff in sorted({0.0, *(row[5] for row in rows)}):
        recall = []
        rates = []
        for name, attack in product(SOURCES, ("clean", *ATTACKS)):
            group = [r for r in rows if r[0] == name and r[1] == attack]
            rates.append(np.mean([r[5] > cutoff for r in group if not r[4]]))
            if attack != "clean":
                recall.append(np.mean([r[5] > cutoff for r in group if r[4]]))
        if max(rates) <= 0.02:
            rank = (-np.mean(recall), max(rates), cutoff)
            if best is None or rank < best:
                best = rank
    config.update(risk_cutoff=best[2], dev_worst_fpr=best[1], dev_macro_recall=-best[0])
    CONFIG.write_text(json.dumps(config, indent=2) + "\n")
    (RESULTS / "dev-worker-scores.json").write_text(json.dumps(rows))
    print(config)


if __name__ == "__main__":
    main()
