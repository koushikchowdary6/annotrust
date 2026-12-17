"""Evaluate four frozen worker screens on the HateXplain worker holdout."""

import hashlib
import json
from collections import Counter
from itertools import product
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from scripts.crowd_datasets import ROOT
from scripts.evaluate_crowd import ATTACKS, RESULTS, crowd_scores, detector, inject_scenario, metrics
from scripts.summarize_crowd import summary

from annotrust import ScanConfig, scan
from annotrust.worker_quality import decisions, worker_risks

SOURCE = (
    "https://raw.githubusercontent.com/hate-alert/HateXplain/01d742279dac941981f53806154481c0e15ee686/Data/dataset.json"
)
SHA = "63bb3340fee0ec469b09690d04cb68f7c187787dd8b83807f071892c084967fb"
METHODS = ("v1", "v3_new", "v3_next", "crowdlab")


def load_panel():
    path = ROOT / "data/hatexplain.json"
    if not path.exists():
        urlretrieve(SOURCE, path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("HateXplain source checksum mismatch")
    posts = json.loads(raw)
    workers = set(json.loads((ROOT / "evals/test/hatexplain.json").read_text())["workers"])
    rows = []
    gold = {}
    for item in np.random.default_rng(20261216).permutation(sorted(posts)):
        votes = posts[item]["annotators"]
        majority = Counter(a["label"] for a in votes).most_common(1)[0]
        selected = [(str(a["annotator_id"]), str(item), a["label"]) for a in votes if str(a["annotator_id"]) in workers]
        if selected and majority[1] > len(votes) / 2:
            rows.extend(selected)
            gold[str(item)] = majority[0]
        if len(gold) == 1200:
            break
    frame = pd.DataFrame(rows, columns=["annotator_id", "item_id", "label"])
    mapping = {label: str(i) for i, label in enumerate(sorted(set(frame.label) | set(gold.values())))}
    frame["label"] = frame.label.map(mapping)
    return frame, pd.Series(gold).map(mapping)


def main():
    base, gold = load_panel()
    settings = json.loads((ROOT / "evals/dev/calibration.json").read_text())
    rows = []
    for attack, seed in [("clean", 0), *product(ATTACKS, range(5))]:
        frame, planted = (base, set()) if attack == "clean" else inject_scenario(base, gold, attack, 0.2, seed)
        cfg = ScanConfig(detector="v3")
        fitted = scan(frame, cfg)
        risks = worker_risks(
            frame,
            {
                w.annotator_id
                for w in fitted.annotators
                if w.primary in {"careless", "poisoning", "colluding", "suspect"}
            },
        )
        actions = decisions(frame, risks)
        ids = sorted(risks)
        values = np.array([risks[w][0] for w in ids])
        truth = [w in planted for w in ids]
        np.random.seed(seed)
        cl = crowd_scores(frame).reindex(ids)
        available = cl.notna().to_numpy()
        alert = cl.to_numpy() > settings["crowdlab"]
        # Missing quality means no alert. Keep all workers in recall and FPR.
        baseline = metrics(truth, alert, alert)
        baseline["auroc"] = metrics(np.asarray(truth)[available], alert[available], cl[available])["auroc"]
        result = dict(
            v1=detector(frame, ScanConfig(detector="v1"), planted, attack),
            v3_new=metrics(truth, values > settings["risk_cutoff"], values),
            v3_next=metrics(truth, [actions[w] not in {"honest", "insufficient"} for w in ids], values),
            crowdlab=baseline,
        )
        rows.append(
            dict(
                attack=attack,
                seed=seed,
                workers=len(ids),
                crowdlab_unscored=int((~available).sum()),
                insufficient=sum(v == "insufficient" for v in actions.values()),
                results=result,
            )
        )
    report = {a: summary([r for r in rows if r["attack"] == a], METHODS) for a in ("clean", *ATTACKS)}
    report["macro"] = summary(rows[1:], METHODS)
    (RESULTS / "hatexplain.json").write_text(
        json.dumps(dict(rows=rows, summary=report), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
