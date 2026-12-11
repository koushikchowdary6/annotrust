import numpy as np
import pandas as pd
from scripts.validation_v2 import calibrate

from annotrust import ScanConfig, scan
from annotrust.detector_v2 import Evidence, classify, collapse, components, worker_evidence


def test_copy_majority_detected_and_collapsed():
    truth = np.arange(40, dtype=np.int64) % 2
    honest = np.tile(truth, (4, 1)).T
    for worker in range(honest.shape[1]):
        honest[worker, worker] ^= 1
    copied = truth.copy()
    copied[10:24] ^= 1
    labels = np.column_stack([honest, np.tile(copied, (7, 1)).T])
    records = [
        (str(item), f"w{worker:02d}", str(label)) for item, row in enumerate(labels) for worker, label in enumerate(row)
    ]
    frame = pd.DataFrame(records, columns=["item_id", "annotator_id", "label"])
    result = scan(frame, ScanConfig(detector="v2"))
    assert result.collusion_groups == (tuple(f"w{worker:02d}" for worker in range(4, 11)),)
    assert sum(str(truth[int(item.item_id)]) == item.estimated_label for item in result.items) == 40
    assert all(
        pair.identical_rate == 1 and pair.joint_wrong > pair.expected_joint_wrong
        for pair in result.pairs
        if pair.flagged
    )


def test_accurate_identical_workers_do_not_form_a_group():
    truth = np.arange(30) % 2
    frame = pd.DataFrame(
        [(str(item), worker, str(label)) for item, label in enumerate(truth) for worker in ("a", "b", "c")],
        columns=["item_id", "annotator_id", "label"],
    )
    result = scan(frame, ScanConfig(detector="v2"))
    assert result.collusion_groups == ()
    assert all(pair.identical_rate == 1 and not pair.flagged for pair in result.pairs)


def test_group_tie_is_missing_and_overlapping_edges_merge():
    groups = components(4, [(1, 2), (0, 1)])
    assert groups == [[0, 1, 2], [3]]
    labels = np.array([[0, 1, -1, 1], [0, 1, 1, 0]], dtype=np.int64)
    np.testing.assert_array_equal(collapse(labels, groups, 2), [[-1, 1], [1, 0]])


def test_asymmetric_errors_get_poisoning_label():
    reference = np.repeat([0, 1], 20)
    flips = np.ones(40, dtype=np.int64)
    careless = np.tile([0, 1], 20)
    config = ScanConfig(detector="v2", v2_careless_accuracy=0.55)
    assert classify(worker_evidence(flips, reference, 2), config)[0] == "poisoning"
    assert classify(worker_evidence(careless, reference, 2), config)[0] == "careless"


def test_calibration_rejects_high_recall_above_fpr_cap():
    row = {
        "ids": ["original", "attack"],
        "plant": {"attack"},
        "evidence": [Evidence(0.50, 30, ()), Evidence(0.45, 30, ())],
        "colluders": set(),
    }
    candidates = [ScanConfig(detector="v2", v2_careless_accuracy=value) for value in (0.4, 0.45, 0.55)]
    winner, grid = calibrate({("careless", 0.05): [row]}, candidates)
    assert winner["settings"]["v2_careless_accuracy"] == 0.45
    assert winner["macro_recall"] == 1
    assert grid[-1]["max_scenario_fpr"] == 1
