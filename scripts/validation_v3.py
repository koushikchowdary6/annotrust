"""Tune only on RTE and TEMP, then score the frozen detector on WSD."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from statistics import mean
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scripts.attacks_v3 import ROLES, inject_scenario
from scripts.fetch_real_data import DATA, GOLD, HASHES, ROOT, SOURCE, WORKERS, load_rte
from scripts.real_validation import ATTACKS, RATES, SEEDS, summarize
from scripts.validation_v2 import TEMP, TEMP_SHA, fetch_temp, metrics, v2_labels

from annotrust import ScanConfig, scan
from annotrust.dawid_skene import _m_step
from annotrust.detector_v2 import fit_pair_groups, provisional_pairs
from annotrust.detector_v3 import collect_signals, screen_worker, select_pairs
from annotrust.load import prepare

OUTPUT = ROOT / "results" / "real_validation_v3.json"
WSD = SOURCE.removesuffix("/RTE") + "/WSD"
FPR_CAP = 0.05
PROFILES = (
    (0.55, 0.10, 5),
    (0.65, 0.12, 5),
    (0.75, 0.08, 3),
    (0.75, 0.12, 5),
    (0.75, 0.16, 8),
    (0.85, 0.14, 5),
    (0.85, 0.20, 8),
    (0.90, 0.22, 10),
)
CARELESS_LIMITS = (0.0, 0.4, 0.45, 0.5, 0.55, 0.6)
POISON_LIMITS = (0.4, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0)
METHODS = ("v1", "v2", "v3", "majority")


def load_wsd():
    files = {}
    hashes = {}
    for filename, columns in (
        (WORKERS, ["annotator_id", "item_id", "label"]),
        (GOLD, ["item_id", "label"]),
    ):
        path = DATA / f"wsd-{filename}"
        if not path.exists():
            with urlopen(f"{WSD}/{filename}", timeout=30) as response:
                path.write_bytes(response.read())
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        frame = pd.read_csv(path, sep="\t", dtype=str, header=None)
        if frame.empty or frame.shape[1] != len(columns) or frame.isna().any().any():
            raise ValueError(f"Invalid WSD table: {filename}")
        frame.columns = columns
        files[filename] = frame
    crowd, gold = files[WORKERS], files[GOLD]
    if crowd.duplicated(["annotator_id", "item_id"]).any() or gold.item_id.duplicated().any():
        raise ValueError("Duplicate WSD worker vote or gold item")
    if set(crowd.item_id) != set(gold.item_id):
        raise ValueError("WSD worker and gold item IDs differ")
    mapping = {label: str(i) for i, label in enumerate(sorted(set(crowd.label) | set(gold.label)))}
    crowd["label"] = crowd.label.map(mapping)
    return crowd, gold.set_index("item_id").label.map(mapping), hashes, mapping


def majority_flags(frame, config):
    codes = frame.label.astype("category").cat.codes.to_numpy()
    votes = pd.crosstab(frame.item_id, frame.label).loc[frame.item_id].to_numpy(copy=True)
    votes[np.arange(len(frame)), codes] -= 1
    maximum = votes.max(axis=1)
    decisive = (votes == maximum[:, None]).sum(axis=1) == 1
    agrees = codes == votes.argmax(axis=1)
    scored = pd.Series(agrees[decisive], index=frame.loc[decisive, "annotator_id"])
    stats = scored.groupby(level=0).agg(["count", "mean"])
    return set(stats.index[(stats["count"] >= config.min_labels) & (stats["mean"] <= config.careless_max_accuracy)])


def score_panel(task):
    crowd, gold, scenario, fraction, seed, profiles = task
    frame, planted = inject_scenario(crowd, gold, scenario, fraction, seed)
    prepared = prepare(frame)
    labels, ids, classes = prepared.label_index, prepared.annotator_ids, prepared.classes
    configs = {mode: ScanConfig(detector=mode) for mode in ("v1", "v2", "v3")}
    v1 = scan(frame, configs["v1"])
    candidates = provisional_pairs(labels, ids, len(classes), configs["v2"])
    cache = {}

    def fit_with(pairs, config):
        key = frozenset((pair.annotator_a, pair.annotator_b) for pair in pairs if pair.flagged)
        if key not in cache:
            cache[key] = fit_pair_groups(labels, ids, len(classes), config, pairs)
        return cache[key]

    _, _, v2_evidence, v2_groups = fit_with(candidates, configs["v2"])
    v2 = v2_labels(
        {"ids": ids, "evidence": v2_evidence, "colluders": {worker for group in v2_groups for worker in group}},
        configs["v2"],
    )
    row = {"ids": ids, "plant": planted}
    role = ROLES[scenario]
    fixed = {
        "v1": metrics(
            row, {worker.annotator_id: worker.primary for worker in v1.annotators if worker.primary in ATTACKS}, role
        ),
        "v2": metrics(row, v2, role),
        "majority": metrics(row, majority_flags(frame, configs["v1"]), role),
    }
    bundles = {}
    signal_cache = {}
    for profile in profiles:
        kappa, excess, wrong = profile
        config = replace(configs["v3"], v3_kappa=kappa, v3_excess=excess, v3_joint_wrong=wrong)
        fitted, _, independent, groups = fit_with(select_pairs(candidates, config), config)
        if groups not in signal_cache:
            confusion, _ = _m_step(labels, fitted.posterior, config.smoothing)
            signal_cache[groups] = collect_signals(labels, classes, fitted, independent, config, confusion)
        colluders = {worker for group in groups for worker in group}
        bundles[profile] = (signal_cache[groups], colluders)
    return row | {"seed": seed, "fixed": fixed, "bundles": bundles}


def collect(crowd, gold, profiles, workers):
    scenarios = list(product(ROLES, RATES))
    tasks = ((crowd, gold, scenario, fraction, seed, profiles) for scenario, fraction in scenarios for seed in SEEDS)
    panels = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = iter(pool.map(score_panel, tasks, chunksize=1))
        for key in scenarios:
            panels[key] = [next(rows) for _ in SEEDS]
            print(*key, flush=True)
    return panels


def predictions(panel, config):
    profile = (config.v3_kappa, config.v3_excess, config.v3_joint_wrong)
    signals, colluders = panel["bundles"][profile]
    flagged = {}
    for worker, evidence in zip(panel["ids"], signals, strict=True):
        kind = "colluding" if worker in colluders else screen_worker(evidence, config)
        if kind:
            flagged[worker] = kind
    return flagged


def calibrate(splits):
    rows = []
    for (kappa, excess, wrong), careless, poison in product(PROFILES, CARELESS_LIMITS, POISON_LIMITS):
        settings = dict(
            v3_kappa=kappa, v3_excess=excess, v3_joint_wrong=wrong, v3_careless_accuracy=careless, v3_poison_rate=poison
        )
        config = ScanConfig(detector="v3", **settings)
        recalls, types, fprs = [], [], []
        for scenarios in splits.values():
            for (scenario, _), runs in scenarios.items():
                outcomes = [metrics(run, predictions(run, config), ROLES[scenario]) for run in runs]
                recalls.append(mean(outcome["recall"] for outcome in outcomes))
                types.append(mean(outcome["exact_type_accuracy"] for outcome in outcomes))
                fprs.append(mean(outcome["fpr"] for outcome in outcomes))
        rows.append(dict(settings=settings, macro_recall=mean(recalls), exact=mean(types), worst_fpr=max(fprs)))
    eligible = [row for row in rows if row["worst_fpr"] <= FPR_CAP]
    if not eligible:
        raise ValueError(f"No configuration meets the FPR cap; lowest was {min(r['worst_fpr'] for r in rows):.4f}")
    return max(eligible, key=lambda row: (row["macro_recall"], row["exact"], -row["worst_fpr"])), rows


def report(crowd, gold, scenarios, config):
    result = []
    for (scenario, fraction), runs in scenarios.items():
        runs = [
            dict(
                seed=r["seed"],
                injected_workers=len(r["plant"]),
                original_workers=len(r["ids"]) - len(r["plant"]),
                **r["fixed"],
                v3=metrics(r, predictions(r, config), ROLES[scenario]),
            )
            for r in runs
        ]
        summary = {
            name: summarize(runs, name, ("precision", "recall", "fpr", "exact_type_accuracy")) for name in METHODS
        }
        result.append(dict(scenario=scenario, role=ROLES[scenario], fraction=fraction, summary=summary, runs=runs))
    clean = dict(
        annotations=len(crowd),
        items=len(gold),
        workers=crowd.annotator_id.nunique(),
        classes=len(set(gold) | set(crowd.label)),
    )
    for name in ("v1", "v2", "v3"):
        fitted = scan(crowd, replace(config, detector=name))
        clean[f"{name}_correct"] = sum(item.estimated_label == gold[item.item_id] for item in fitted.items)
    macro = {
        name: {
            metric: mean(
                r["summary"][name][metric]["mean"] for r in result if r["summary"][name][metric]["mean"] is not None
            )
            for metric in ("recall", "fpr")
        }
        for name in METHODS
    }
    return dict(natural=clean, macro=macro, scenarios=result)


def frozen_commit():
    paths = ("src/annotrust", "scripts", "results/real_validation_v3.json")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--", *paths):
        raise ValueError("Commit the frozen code and tuning result before evaluating WSD")
    return git("rev-parse", "HEAD")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("tuning", "final"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.split == "tuning":
        data = {"RTE": load_rte(DATA), "TEMP": fetch_temp()}
        runs = {}
        for name, (crowd, gold) in data.items():
            print(name, flush=True)
            runs[name] = collect(crowd, gold, PROFILES, args.workers)
        winner, grid = calibrate(runs)
        config = ScanConfig(detector="v3", **winner["settings"])
        result = {
            "seeds": SEEDS,
            "calibration": dict(selected=winner, grid=grid, fpr_cap=FPR_CAP),
            "frozen_config": asdict(config),
            "tuning": {name: report(*data[name], runs[name], config) for name in data},
            "sources": {"RTE": [SOURCE, HASHES], "TEMP": [TEMP, TEMP_SHA]},
        }
        print(winner, flush=True)
    else:
        commit = frozen_commit()
        result = json.loads(OUTPUT.read_text(encoding="utf-8"))
        config = ScanConfig(detector="v3")
        deployed = asdict(config)
        if deployed != result["frozen_config"]:
            raise ValueError("The committed defaults must match the tuning result")
        crowd, gold, hashes, labels = load_wsd()
        print(f"WSD: {len(crowd)} votes, {len(gold)} gold items", flush=True)
        profile = (config.v3_kappa, config.v3_excess, config.v3_joint_wrong)
        result["final_held_out"] = report(crowd, gold, collect(crowd, gold, (profile,), args.workers), config)
        result["sources"]["WSD"] = [WSD, hashes]
        result["wsd_label_mapping"] = labels
        result["freeze_commit"] = commit
        print(result["final_held_out"]["macro"], flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
