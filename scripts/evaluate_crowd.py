"""Compare worker flags on fixed real panels. Run dev before final."""

import argparse
import json
from dataclasses import replace
from itertools import product

import numpy as np
from cleanlab.multiannotator import get_label_quality_multiannotator
from scripts.attacks_v3 import ROLES, inject_scenario
from scripts.crowd_datasets import ROOT, SOURCES, panel
from scripts.validation_v3 import load_wsd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from annotrust import ScanConfig, scan
from annotrust.worker_quality import worker_risks

RESULTS = ROOT / "benchmarks" / "results"
CONFIG = ROOT / "evals" / "dev" / "calibration.json"
ATTACKS = ("careless_60", "partial_overlap", "poison_50")
METHODS = ("v1", "v3_old", "v3_new", "crowdlab")


def metrics(truth, flags, scores):
    truth, flags = np.asarray(truth, bool), np.asarray(flags, bool)
    tp = int(sum(truth & flags))
    return {
        "recall": tp / sum(truth) if truth.any() else None,
        "fpr": float(flags[~truth].mean()) if (~truth).any() else None,
        "precision": tp / int(sum(flags)) if flags.any() else (0.0 if truth.any() else None),
        "auroc": roc_auc_score(truth, scores) if truth.any() and (~truth).any() else None,
    }


def crowd_scores(frame):
    matrix = frame.pivot(index="item_id", columns="annotator_id", values="label").astype(float)
    votes = matrix.to_numpy()
    classes = sorted(frame.label.astype(int).unique())
    # Out-of-fold worker reliability learned against other workers' plurality.
    probs = np.zeros((len(matrix), len(classes)))
    for train, valid in KFold(5, shuffle=True, random_state=391).split(votes):
        train_votes = votes[train]
        counts = np.stack([(train_votes == c).sum(axis=1) for c in classes], axis=1)
        weights = []
        for col in range(votes.shape[1]):
            others = counts.copy()
            observed = np.isfinite(train_votes[:, col])
            others[np.flatnonzero(observed), train_votes[observed, col].astype(int)] -= 1
            use = observed & (others.max(axis=1) > 0) & ((others == others.max(axis=1)[:, None]).sum(axis=1) == 1)
            weights.append((1 + (others.argmax(axis=1)[use] == train_votes[use, col]).sum()) / (2 + use.sum()))
        probs[valid] = np.stack([1 + (votes[valid] == c) @ np.array(weights) for c in classes], axis=1)
    probs /= probs.sum(axis=1, keepdims=True)
    result = get_label_quality_multiannotator(matrix, probs, verbose=False, return_detailed_quality=False)
    return 1 - result["annotator_stats"]["annotator_quality"].reindex(matrix.columns)


def dataset(name, split):
    if name == "wsd":
        crowd, gold, _, _ = load_wsd()
        return crowd, gold
    ids = json.loads((ROOT / "evals" / split / (name + ".json")).read_text())["workers"]
    data = panel(name)
    data = data[data.annotator_id.isin(ids)].copy()
    assert data.groupby("item_id").truth.nunique().max() == 1
    cats = {c: str(i) for i, c in enumerate(sorted(set(data.label) | set(data.truth)))}
    data["label"] = data.label.map(cats)
    gold = data.drop_duplicates("item_id").set_index("item_id").truth.map(cats)
    return data.drop(columns="truth"), gold


def detector(frame, config, planted, attack, result=None):
    result = result or scan(frame, config)
    rows = result.annotators
    flags = [w.primary in {"careless", "colluding", "poisoning", "suspect"} for w in rows]
    # Native detectors expose decisions; binary-score AUROC counts their ties.
    stats = metrics([w.annotator_id in planted for w in rows], flags, flags)
    stats["exact_type"] = (
        sum(w.annotator_id in planted and w.primary == ROLES.get(attack) for w in rows) / len(planted)
        if planted
        else None
    )
    return stats


def run(split, selected_dataset=None):
    final = split == "test"
    frozen = json.loads(CONFIG.read_text()) if final else {}
    variants = [tuple(frozen["v3"])] if final else [(5, 1.0), (3, 0.65), (3, 0.5), (4, 0.75)]
    output = split if selected_dataset is None else f"{split}-{selected_dataset}"
    rows = []
    checkpoint = RESULTS / (output + "-progress.jsonl")
    if checkpoint.exists():
        rows = [json.loads(line) for line in checkpoint.read_text(encoding="utf8").splitlines()]
    completed = {(row["dataset"], row["attack"], row["seed"]) for row in rows}
    for name in [selected_dataset] if selected_dataset else [*SOURCES, *(["wsd"] if final else [])]:
        crowd, gold = dataset(name, split)
        for attack, seed in [("clean", 0), *product(ATTACKS, range(5 if final else 2))]:
            if (name, attack, seed) in completed:
                continue
            frame, planted = (crowd, set()) if attack == "clean" else inject_scenario(crowd, gold, attack, 0.2, seed)
            row = dict(
                dataset=name,
                attack=attack,
                seed=seed,
                items=frame.item_id.nunique(),
                workers=frame.annotator_id.nunique(),
                results={},
            )
            np.random.seed(seed)  # CROWDLAB breaks plurality ties with the global RNG.
            scores = crowd_scores(frame)
            thresholds = [frozen["crowdlab"]] if final else np.arange(0, 101) / 100
            for cutoff in thresholds:
                row["results"][f"cl_{cutoff}"] = metrics(scores.index.isin(planted), scores > cutoff, scores)
            cfg = ScanConfig(detector="v3")
            fitted_profile = None
            for wrong, rate in set(variants + [(cfg.v3_joint_wrong, cfg.v3_poison_rate)]):
                key = f"v3_{wrong}_{rate}"
                settings = replace(
                    cfg,
                    v3_joint_wrong=wrong,
                    v3_poison_rate=rate,
                    v2_asymmetry=cfg.v2_asymmetry if rate == 1.0 else 0.35,
                )
                fitted = scan(frame, settings)
                row["results"][key] = detector(frame, settings, planted, attack, fitted)
                if final and (wrong, rate) == variants[0]:
                    fitted_profile = fitted
            if final:
                risks = worker_risks(
                    frame,
                    {
                        w.annotator_id
                        for w in fitted_profile.annotators
                        if w.primary in {"poisoning", "careless", "colluding", "suspect"}
                    },
                )
                ids = sorted(risks)
                values = np.array([risks[w][0] for w in ids])
                flags = values > frozen["risk_cutoff"]
                updated = metrics([w in planted for w in ids], flags, values)
                updated["exact_type"] = (
                    sum(
                        w in planted and f and risks[w][1] == ROLES.get(attack) for w, f in zip(ids, flags, strict=True)
                    )
                    / len(planted)
                    if planted
                    else None
                )
                row["results"]["v1"] = detector(frame, ScanConfig(detector="v1"), planted, attack)
                row["results"] = dict(
                    v1=row["results"]["v1"],
                    v3_old=row["results"]["v3_5_1.0"],
                    v3_new=updated,
                    crowdlab=row["results"][f"cl_{thresholds[0]}"],
                )
            rows.append(row)
            checkpoint = RESULTS / (output + "-progress.jsonl")
            RESULTS.mkdir(parents=True, exist_ok=True)
            with checkpoint.open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(split, name, attack, seed, flush=True)
    if not final:

        def select(keys):
            ranked = []
            for k in keys:
                fpr = max(
                    np.mean([r["results"][k]["fpr"] for r in rows if r["dataset"] == d and r["attack"] == a])
                    for d, a in product(SOURCES, ("clean", *ATTACKS))
                )
                recall = np.mean([r["results"][k]["recall"] for r in rows if r["attack"] != "clean"])
                ranked.append((bool(fpr > 0.02), fpr if fpr > 0.02 else -recall, fpr, k))
            return min(ranked)

        v = select([f"v3_{n}_{p}" for n, p in variants])
        c = select([k for k in rows[0]["results"] if k.startswith("cl_")])
        parts = v[-1].split("_")
        CONFIG.write_text(
            json.dumps(dict(v3=[int(parts[1]), float(parts[2])], crowdlab=float(c[-1][3:]), selection=[v, c]), indent=2)
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / (output + "-crowd.json")).write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--dataset", choices=[*SOURCES, "wsd"])
    args = parser.parse_args()
    if args.dataset and args.split != "test":
        parser.error("--dataset is available only for final comparisons")
    run(args.split, args.dataset)
