"""Seal Bluebirds, then evaluate each panel once using frozen V3 features."""

import argparse
import hashlib
import json
from itertools import product
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import yaml
from scripts.crowd_datasets import ROOT
from scripts.evaluate_crowd import ATTACKS, RESULTS, crowd_scores, dataset, detector, inject_scenario, metrics

from annotrust import ScanConfig, scan
from annotrust.gold import calibrate, select_items
from annotrust.worker_quality import worker_risks

SEAL = ROOT / "evals/test/bluebirds.json"
SRC = "https://raw.githubusercontent.com/welinder/cubam/fe5ba700f1adbb489c69af311558d64370d73d36/demo/bluebirds"
HASHES = {
    "gt": "c9eb769c845ca99495a07b5c28c4290c78436fd8eac65c0747736c4ef8126340",
    "labels": "8b1b28e4b869b19bb03beac476c7073149cef784f9524ebe17380a1292a6126c",
}
SEED = 20261217


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def bluebirds():
    tables = {}
    for key, checksum in HASHES.items():
        p = ROOT / "data" / f"bluebirds-{key}.yaml"
        p.parent.mkdir(exist_ok=True)
        if not p.exists():
            urlretrieve(f"{SRC}/{key}.yaml", p)
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError("Bluebirds source checksum mismatch")
        tables[key] = yaml.safe_load(raw)
    frame = pd.DataFrame(
        [(str(w), str(i), str(int(v))) for w, items in tables["labels"].items() for i, v in items.items()],
        columns=["annotator_id", "item_id", "label"],
    )
    gold = pd.Series({str(i): str(int(v)) for i, v in tables["gt"].items()})
    return frame, gold


def manifest(frame, gold):
    ids = np.random.default_rng(SEED).permutation(sorted(frame.annotator_id.unique())).tolist()
    split = {"dev": ids[: len(ids) // 2], "test": ids[len(ids) // 2 :]}
    held = frame[frame.annotator_id.isin(split["test"])]
    items = select_items(held.item_id)
    cfg = dict(
        seed=SEED,
        min_gold=20,
        fraction=0.05,
        reference_accuracy=0.8,
        min_answers=3,
        targets=[1, 2, 5],
        default=2,
        attack_share=0.2,
        attacks=list(ATTACKS),
        seeds=list(range(5)),
        source=SRC,
        files=HASHES,
        code={
            p: hashlib.sha256((ROOT / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in (
                "src/annotrust/gold.py",
                "src/annotrust/worker_quality.py",
                "scripts/attacks_v3.py",
                "scripts/evaluate_crowd.py",
                "scripts/gold_benchmark.py",
                "evals/dev/calibration.json",
            )
        },
    )
    truth = gold.loc[items].to_dict()
    return dict(
        workers=split,
        gold=truth,
        config=cfg,
        workers_sha256=digest(split),
        gold_sha256=digest(truth),
        config_sha256=digest(cfg),
    )


def run(name):
    final = name == "bluebirds"
    if final:
        base, gold = bluebirds()
        sealed = json.loads(SEAL.read_text())
        if sealed != manifest(base, gold):
            raise ValueError("Seal mismatch")
        base = base[base.annotator_id.isin(sealed["workers"]["test"])]
        gold = gold.loc[base.item_id.unique()]
    else:
        base, gold = dataset(name, "dev")
    fractions = [0.05] if final else [0.02, 0.05, 0.10]
    results = []
    for attack, seed in [("clean", 0), *product(ATTACKS, range(5 if final else 2))]:
        frame, planted = (base, set()) if attack == "clean" else inject_scenario(base, gold, attack, 0.2, seed)
        fitted = scan(frame, ScanConfig(detector="v3"))
        risks = worker_risks(
            frame,
            {
                w.annotator_id
                for w in fitted.annotators
                if w.primary in {"careless", "colluding", "poisoning", "suspect"}
            },
        )
        ids = sorted(risks)
        truth = np.array([w in planted for w in ids])
        score = np.array([risks[w][0] for w in ids])
        cfg = json.loads((ROOT / "evals/dev/calibration.json").read_text())
        np.random.seed(seed)
        cl = crowd_scores(frame).reindex(ids)
        valid = cl.notna().to_numpy()
        flags = (cl > cfg["crowdlab"]).to_numpy()
        cm = metrics(truth, flags, flags)
        cm["auroc"] = metrics(truth[valid], flags[valid], cl[valid])["auroc"]
        methods = dict(
            v1=detector(frame, ScanConfig(detector="v1"), planted, attack),
            v3=metrics(truth, score > cfg["risk_cutoff"], score),
            crowdlab=cm,
        )
        for frac, target in product(fractions, (1, 2, 5)):
            selected = list(sealed["gold"]) if final else select_items(base.item_id, frac)
            result = calibrate(frame, gold.loc[selected], risks, target)
            rows = [result["workers"][w] for w in ids]
            methods[f"gold_{frac}_{target}"] = dict(
                **metrics(truth, [r["alert"] for r in rows], [r["score"] for r in rows]),
                gold_items=len(selected),
                low_confidence=sum(r["low_confidence"] for r in rows),
                reference_workers=result["reference_workers"],
                threshold=result["threshold"],
            )
        results.append(dict(attack=attack, seed=seed, workers=len(ids), methods=methods))
    (RESULTS / f"gold-{name}.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=["seal", "cifar", "netease", "bluebirds"])
    arg = p.parse_args().panel
    if arg == "seal":
        with SEAL.open("x") as out:
            json.dump(manifest(*bluebirds()), out, indent=2)
            out.write("\n")
    else:
        run(arg)
