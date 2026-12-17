"""Calibrate three macro-FPR budgets on the existing development panels."""

import json
from itertools import product

import numpy as np
import pandas as pd
from scripts.calibrate_worker_risk import ATTACKS, RESULTS, SOURCES, dataset, inject_scenario
from scripts.crowd_datasets import ROOT


def counts(frame):
    shared = frame.groupby("item_id").annotator_id.transform("nunique") > 1
    return frame.assign(shared=shared).groupby("annotator_id").agg(items=("item_id", "size"), shared=("shared", "sum"))


def main():
    scores = pd.DataFrame(
        json.loads((RESULTS / "dev-worker-scores.json").read_text()),
        columns=["dataset", "attack", "seed", "worker", "injected", "score", "kind"],
    )
    panels = []
    for name in SOURCES:
        base, gold = dataset(name, "dev")
        for attack, seed in [("clean", 0), *product(ATTACKS, range(2))]:
            frame = base if attack == "clean" else inject_scenario(base, gold, attack, 0.2, seed)[0]
            subset = scores[(scores.dataset == name) & (scores.attack == attack) & (scores.seed == seed)]
            panels.append(subset.join(counts(frame), on="worker", validate="one_to_one"))
    all_rows = pd.concat(panels)
    cifar = all_rows[all_rows.dataset == "cifar"]
    cifar.to_json(RESULTS / "cifar-dev-overlap.json", orient="records", double_precision=15)
    d = all_rows[all_rows.attack != "clean"].copy()
    d["weight"] = 1 / d.groupby(["dataset", "attack", "seed", "injected"]).score.transform("size")
    out = {}
    for target in (0.01, 0.02, 0.05):
        best = None
        for cutoff in sorted({0.0, *d.score}):
            alert = (d.score > cutoff) & (d.shared >= 4)
            rates = [np.average(alert[d.injected == v], weights=d.weight[d.injected == v]) for v in (False, True)]
            if rates[0] <= target:
                rank = (-rates[1], rates[0], cutoff)
                if best is None or rank < best:
                    best = rank
        out[str(int(target * 100))] = dict(cutoff=best[2], recall=-best[0], fpr=best[1])
    (ROOT / "evals/dev/operating-points.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)
    for role, g in cifar[cifar.attack != "clean"].groupby("injected"):
        print(role, g[["items", "shared", "score"]].quantile([0, 0.5, 1]).to_dict(), sum(g.shared < 4), len(g))


if __name__ == "__main__":
    main()
