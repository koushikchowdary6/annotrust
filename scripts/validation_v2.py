"""Calibrate and measure on RTE, then evaluate the frozen detector on TEMP."""

import argparse
import hashlib
import json
from dataclasses import asdict
from itertools import product
from statistics import mean
from urllib.request import urlopen

import pandas as pd
from scripts.fetch_real_data import DATA, HASHES, ROOT, SOURCE, load_rte
from scripts.real_validation import ATTACKS, RATES, SEEDS, disagreement_flags, inject, score, summarize

from annotrust import ScanConfig, scan
from annotrust.detector_v2 import classify, fit_groups
from annotrust.load import prepare

TEMP = SOURCE.removesuffix("/RTE") + "/TEMP/temp.standardized.tsv"
TEMP_SHA = "7f74de9f36a0d3dfdc1f51e6433526abfc788c616d0c2d04a96206780ac74860"
OUTPUT = ROOT / "results" / "real_validation_v2.json"
FPR_TARGET = 0.05


def fetch_temp():
    path = DATA / "temp.standardized.tsv"
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        with urlopen(TEMP, timeout=30) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != TEMP_SHA:
            raise ValueError("Unexpected TEMP checksum")
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != TEMP_SHA:
        raise ValueError("Unexpected TEMP checksum")
    rows = pd.read_csv(path, sep="\t", dtype=str).rename(
        columns={"!amt_worker_ids": "annotator_id", "orig_id": "item_id", "response": "label"}
    )
    if rows[["annotator_id", "item_id", "label", "gold"]].isna().any().any():
        raise ValueError("Missing TEMP field")
    if rows.duplicated(["annotator_id", "item_id"]).any() or rows.groupby("item_id").gold.nunique().max() != 1:
        raise ValueError("Duplicate annotation or inconsistent TEMP gold")
    for column in ("label", "gold"):
        if not rows[column].isin(["1", "2"]).all():
            raise ValueError("Invalid TEMP label")
        rows[column] = rows[column].map({"1": "0", "2": "1"})
    gold = rows.drop_duplicates("item_id").set_index("item_id").gold
    return rows[["item_id", "annotator_id", "label"]], gold


def collect(crowd, gold):
    scenarios = {}
    for attack, rate in product(ATTACKS, RATES):
        seeds = []
        for seed in SEEDS:
            frame, planted = inject(crowd, gold, attack, rate, seed)
            v1 = scan(frame)
            prepared = prepare(frame)
            _, _, evidence, groups = fit_groups(
                prepared.label_index, prepared.annotator_ids, len(prepared.classes), ScanConfig(detector="v2")
            )
            seeds.append(
                {
                    "plant": planted,
                    "ids": prepared.annotator_ids,
                    "v1": {row.annotator_id: row.primary for row in v1.annotators if row.primary in ATTACKS},
                    "evidence": evidence,
                    "colluders": {worker for group in groups for worker in group},
                    "baseline": disagreement_flags(frame, ScanConfig()),
                    "seed": seed,
                }
            )
        scenarios[attack, rate] = seeds
        print(attack, rate, flush=True)
    return scenarios


def v2_labels(row, config):
    labels = {}
    for worker, evidence in zip(row["ids"], row["evidence"], strict=True):
        kind = "colluding" if worker in row["colluders"] else classify(evidence, config)[0]
        if kind:
            labels[worker] = kind
    return labels


def calibrate(scenarios, configs):
    """Maximize macro recall subject to the worst scenario mean FPR cap."""
    ranked = []
    for config in configs:
        recalls, exact_rates, fprs = [], [], []
        for (attack, _), runs in scenarios.items():
            rows = []
            for row in runs:
                labels = v2_labels(row, config)
                rows.append(metrics(row, labels, attack))
            recalls.append(mean(value["recall"] for value in rows))
            exact_rates.append(mean(value["exact_type_accuracy"] for value in rows))
            fprs.append(mean(value["fpr"] for value in rows))
        ranked.append(
            {
                "settings": asdict(config),
                "macro_recall": mean(recalls),
                "macro_exact_type_accuracy": mean(exact_rates),
                "max_scenario_fpr": max(fprs),
            }
        )
    eligible = [row for row in ranked if row["max_scenario_fpr"] <= FPR_TARGET]
    if not eligible:
        raise ValueError("No v2 setting met the tuning false-positive cap")
    selected = max(
        eligible, key=lambda row: (row["macro_recall"], row["macro_exact_type_accuracy"], -row["max_scenario_fpr"])
    )
    return selected, ranked


def metrics(row, labels, attack):
    outcome = score(set(row["ids"]), row["plant"], set(labels))
    outcome["exact_type_accuracy"] = (
        sum(labels.get(worker) == attack for worker in row["plant"]) / len(row["plant"])
        if hasattr(labels, "get")
        else None
    )
    return outcome


def report(scenarios, config, crowd, gold):
    output = []
    for (attack, rate), seeds in scenarios.items():
        rows = []
        for row in seeds:
            rows.append(
                {
                    "seed": row["seed"],
                    "injected_workers": len(row["plant"]),
                    "v1": metrics(row, row["v1"], attack),
                    "v2": metrics(row, v2_labels(row, config), attack),
                    "majority": metrics(row, row["baseline"], attack),
                }
            )
        summary = {}
        for method in ("v1", "v2", "majority"):
            summary[method] = {
                **summarize(rows, method),
                **summarize(rows, method, metrics=("exact_type_accuracy",)),
            }
        output.append({"attack": attack, "fraction": rate, "runs": rows, "summary": summary})
    v1 = scan(crowd)
    v2 = scan(crowd, config=config)
    clean = {
        "annotations": len(crowd),
        "workers": crowd.annotator_id.nunique(),
        "items": len(gold),
        "majority_correct": sum(item.majority_label == gold[item.item_id] for item in v1.items),
        "v1_correct": sum(item.estimated_label == gold[item.item_id] for item in v1.items),
        "v2_correct": sum(item.estimated_label == gold[item.item_id] for item in v2.items),
        "v1_flagged": sum(row.primary in ATTACKS for row in v1.annotators),
        "v2_flagged": sum(row.primary in ATTACKS for row in v2.annotators),
    }
    return {"natural": clean, "scenarios": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("fetch-temp", "tuning", "held-out"))
    split = parser.parse_args().split
    if split == "fetch-temp":
        crowd, gold = fetch_temp()
        print(f"{len(crowd)} real labels, {len(gold)} gold items")
        return
    if split == "tuning":
        crowd, gold = load_rte(DATA)
        scenarios = collect(crowd, gold)
        configs = [
            ScanConfig(detector="v2", v2_min_source=n, v2_asymmetry=asymmetry, v2_careless_accuracy=accuracy)
            for n, asymmetry, accuracy in product(
                (4, 6, 8, 12), (0.35, 0.45, 0.55, 0.65, 0.75, 0.85), (0.0, 0.4, 0.45, 0.5, 0.55, 0.6)
            )
        ]
        selected, grid = calibrate(scenarios, configs)
        config = ScanConfig(**selected["settings"])
        result = {
            "calibration": {"target_fpr": FPR_TARGET, "selected": selected, "grid": grid},
            "RTE": {"split": "tuning", "source": SOURCE, "sha256": HASHES, **report(scenarios, config, crowd, gold)},
            "seeds": SEEDS,
        }
        print(selected, flush=True)
    else:
        result = json.loads(OUTPUT.read_text(encoding="utf-8"))
        config = ScanConfig(detector="v2")
        selected = result["calibration"]["selected"]["settings"]
        if {key: value for key, value in asdict(config).items() if not key.startswith("v3_")} != {
            key: value for key, value in selected.items() if not key.startswith("v3_")
        }:
            raise ValueError("Freeze the RTE-selected configuration before measuring TEMP")
        crowd, gold = fetch_temp()
        result["TEMP"] = {
            "split": "held-out",
            "source": TEMP,
            "sha256": TEMP_SHA,
            **report(collect(crowd, gold), config, crowd, gold),
        }
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
