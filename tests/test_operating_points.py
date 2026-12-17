import json

import pandas as pd
from scripts.crowd_datasets import ROOT

from annotrust.worker_quality import OPERATING_POINTS, decisions


def test_frozen_operating_points():
    data = json.loads((ROOT / "evals/dev/operating-points.json").read_text())
    assert {int(k): v["cutoff"] for k, v in data.items()} == OPERATING_POINTS


def test_support_and_default_point():
    frame = pd.DataFrame(
        [(str(i), w) for i in range(4) for w in ("a", "b")] + [("private", "c")], columns=["item_id", "annotator_id"]
    )
    risks = {w: (8.0, "careless") for w in ("a", "b", "c")}
    assert decisions(frame, risks) == {"a": "careless", "b": "careless", "c": "insufficient"}
    assert decisions(frame, risks, 1)["a"] == "honest"
