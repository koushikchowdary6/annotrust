import pandas as pd
import pytest

from annotrust.gold import calibrate, select_items


def test_selection_is_nested_and_capped():
    items = list(map(str, range(1000)))
    assert len(select_items(items)) == 50
    assert select_items(items, 0.01) == select_items(reversed(items))[:20]
    assert len(select_items(["a"])) == 1


def test_sparse_and_gold_accuracy():
    frame = pd.DataFrame(
        [(w, str(i), "0" if w == "a" else "1") for w in ("a", "b") for i in range(5)] + [("c", "0", "1")],
        columns=["annotator_id", "item_id", "label"],
    )
    gold = pd.Series("0", index=list(map(str, range(5))))
    out = calibrate(frame, gold, {w: (1.0, "careless") for w in "abc"})
    assert out["reference_workers"] == 1
    assert out["workers"]["b"]["alert"] and not out["workers"]["a"]["alert"]
    assert out["workers"]["c"]["low_confidence"] and out["workers"]["c"]["score"] == 1.0
    with pytest.raises(ValueError):
        calibrate(frame, pd.Series(["1"], index=["absent"]), {})
