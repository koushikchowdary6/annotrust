"""Summarize seed-replicated attack experiments without pooling workers."""

import json

import numpy as np
from scripts.evaluate_crowd import ATTACKS, METHODS, RESULTS

METRICS = ("recall", "fpr", "precision", "auroc", "exact_type")


def summary(rows, methods=METHODS):
    summaries = {}
    for method in methods:
        values = {}
        for metric in METRICS:
            by_seed = {}
            for row in rows:
                value = row["results"][method].get(metric)
                if value is not None:
                    by_seed.setdefault(row["seed"], []).append(value)
            if not by_seed:
                continue
            means = [np.mean(by_seed[s]) for s in sorted(by_seed)]
            rng = np.random.default_rng(83)
            if len(means) == 1 and metric == "fpr" and len(rows) == 1:
                n = rows[0]["workers"]
                samples = rng.binomial(n, means[0], 10000) / n
            else:
                samples = rng.choice(means, size=(10000, len(means))).mean(axis=1)
            values[metric] = dict(mean=float(np.mean(means)), ci95=np.quantile(samples, [0.025, 0.975]).tolist())
        summaries[method] = values
    return summaries


def main():
    path = RESULTS / "test-crowd.json"
    files = [RESULTS / f"test-{name}-crowd.json" for name in ("cifar", "netease", "wsd")]
    if all(file.exists() for file in files):
        rows = [row for file in files for row in json.loads(file.read_text())]
        if len({(r["dataset"], r["attack"], r["seed"]) for r in rows}) != 48:
            raise ValueError("Incomplete final panels")
        path.write_text(json.dumps(rows, allow_nan=False))
    else:
        rows = json.loads(path.read_text())
    tables = {}
    for name in sorted({row["dataset"] for row in rows}):
        dataset = [row for row in rows if row["dataset"] == name]
        tables[name] = {key: summary([r for r in dataset if r["attack"] == key]) for key in ("clean", *ATTACKS)}
        tables[name]["macro"] = summary([r for r in dataset if r["attack"] != "clean"])
    tables["macro"] = summary([r for r in rows if r["attack"] != "clean"])
    (RESULTS / "crowd-summary.json").write_text(json.dumps(tables, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
