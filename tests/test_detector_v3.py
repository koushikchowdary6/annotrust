from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scripts.attacks_v3 import HARD_ATTACKS, inject_scenario

from annotrust import ScanConfig, scan
from annotrust.detector_v3 import WorkerSignals, screen_worker
from annotrust.results import Flip


def test_directional_typing_does_not_screen_by_itself():
    config = ScanConfig(detector="v3", v3_poison_rate=0.6, v3_careless_accuracy=0.45)
    flip = Flip("0", "1", 0.8, 1.0, 1.0, 20)
    evidence = WorkerSignals(40, 0.65, 0.55, (flip,))
    assert screen_worker(evidence, config) is None
    evidence = replace(evidence, flip_rate=0.7)
    assert screen_worker(evidence, config) == "poisoning"
    assert screen_worker(replace(evidence, directional=()), config) == "suspect"
    assert screen_worker(replace(evidence, flip_rate=0.0, agreement=0.40, directional=()), config) == "careless"


def test_v3_collapses_copies_before_worker_screen():
    truth = np.arange(80, dtype=np.int64) % 2
    honest = np.tile(truth, (5, 1)).T
    for i in range(5):
        honest[i, i] ^= 1
    copied = truth.copy()
    copied[20:60] ^= 1
    labels = np.column_stack([honest, np.tile(copied, (8, 1)).T])
    frame = pd.DataFrame(
        [
            (str(item), f"w{worker:02d}", str(label))
            for item, row in enumerate(labels)
            for worker, label in enumerate(row)
        ],
        columns=["item_id", "annotator_id", "label"],
    )
    result = scan(frame, ScanConfig(detector="v3", v3_kappa=0.75, v3_excess=0.16, v3_joint_wrong=8))
    assert result.collusion_groups == (tuple(f"w{worker:02d}" for worker in range(5, 13)),)
    assert all(str(truth[int(item.item_id)]) == item.estimated_label for item in result.items)


@pytest.mark.parametrize("scenario", HARD_ATTACKS)
def test_hard_attacks_keep_originals_and_generate_distinct_behaviors(scenario):
    gold = pd.Series({f"i{i:03d}": str(i % 2) for i in range(200)})
    crowd = pd.DataFrame(
        [(f"w{w}", item, label) for w in range(8) for item, label in list(gold.items())[w : w + 100]],
        columns=["annotator_id", "item_id", "label"],
    )
    mixed, ids = inject_scenario(crowd, gold, scenario, 0.20, 11)
    repeated, repeated_ids = inject_scenario(crowd, gold, scenario, 0.20, 11)
    pd.testing.assert_frame_equal(mixed, repeated)
    pd.testing.assert_frame_equal(crowd, mixed.iloc[: len(crowd)])
    assert ids == repeated_ids and len(ids) == 2
    votes = mixed[mixed.annotator_id.isin(ids)]
    assert not votes.duplicated(["annotator_id", "item_id"]).any()
    pairing = votes.pivot(index="item_id", columns="annotator_id", values="label")
    shared = pairing.dropna()
    if scenario == "partial_overlap":
        assert 50 <= len(shared) < 100
        assert (shared.iloc[:, 0] == shared.iloc[:, 1]).sum() >= 50
    if scenario in {"copy_70", "copy_85"}:
        assert len(shared) == 100
        assert 0.5 < (shared.iloc[:, 0] == shared.iloc[:, 1]).mean() < 1.0
    if scenario in {"careless_60", "poison_50"}:
        gold_votes = votes.item_id.map(gold)
        if scenario == "careless_60":
            assert 0.45 < (votes.label == gold_votes).mean() < 0.75
        else:
            assert votes.label[gold_votes == "1"].eq("1").all()
            assert 0.3 < votes.label[gold_votes == "0"].eq("1").mean() < 0.7
