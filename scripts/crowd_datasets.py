"""Reproduce the worker panels from pinned, licensed crowd releases."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261216
SOURCES = {
    "cifar": (
        "https://raw.githubusercontent.com/jcpeterson/cifar-10h/389f22d9d300ec71a4c44735d46f550c94b957ab/data/cifar10h-raw.zip",
        "cifar.zip",
        "4b0283f9b2ae72a616eeb4a2a38474cc2a238eb041bfb8df5ead3a8a47f35aa3",
    ),
    "netease": (
        "https://raw.githubusercontent.com/fuxiAIlab/NetEaseCrowd-Dataset/2c3d461d8cfac70623da86110282876f6555121c/data/NetEaseCrowd_part_1.csv",
        "netease.csv",
        "6522bf2194e014ba5c33df7101457efdb47d516cffde8f0b6fc98e200c5cd5a6",
    ),
}


def panel(name):
    url, filename, digest = SOURCES[name]
    path = ROOT / "data" / filename
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(url, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Dataset checksum mismatch")
    data = pd.read_csv(path, dtype=str)
    if name == "cifar":
        data = data[data.is_attn_check == "0"]
        cols = ["annotator_id", "cifar10_test_test_idx", "chosen_label", "true_label"]
        items = sorted(data[cols[1]].unique())
        data = data[data[cols[1]].isin(np.random.default_rng(SEED).choice(items, 1200, replace=False))]
    else:
        # Largest worker pool in the first published shard.
        data = data[data.tasksetId == "7375"]
        cols = ["workerId", "taskId", "answer", "truth"]
    data = data[cols].copy()
    data.columns = ["annotator_id", "item_id", "label", "truth"]
    return data.drop_duplicates(["annotator_id", "item_id"], keep="first")


def split_workers(data):
    workers = sorted(data.annotator_id.unique())
    selected = np.random.default_rng(SEED).permutation(workers)[:120]
    return dict(zip(("dev", "test"), (sorted(ids.tolist()) for ids in np.array_split(selected, 2)), strict=True))


if __name__ == "__main__":
    for name in SOURCES:
        for split, workers in split_workers(panel(name)).items():
            output = ROOT / "evals" / split / (name + ".json")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(dict(seed=SEED, workers=workers), indent=2) + "\n")
