import pandas as pd
import pytest
from scripts.fetch_real_data import GOLD, WORKERS, load_rte
from scripts.real_validation import ATTACKS, inject


def test_load_rte_joins_gold(tmp_path):
    (tmp_path / WORKERS).write_text("w1\t001\t0\nw2\t001\t1\nw1\t002\t1\n", encoding="utf-8")
    (tmp_path / GOLD).write_text("002\t1\n001\t0\n", encoding="utf-8")
    crowd, gold = load_rte(tmp_path)
    assert crowd.item_id.tolist() == ["001", "001", "002"]
    assert crowd.item_id.map(gold).tolist() == ["0", "0", "1"]


@pytest.mark.parametrize(
    "gold",
    ["001\t0\n001\t1\n", "002\t0\n", "001\t2\n"],
)
def test_load_rte_rejects_invalid_gold(tmp_path, gold):
    (tmp_path / WORKERS).write_text("w1\t001\t0\n", encoding="utf-8")
    (tmp_path / GOLD).write_text(gold, encoding="utf-8")
    with pytest.raises(ValueError, match="RTE|item IDs"):
        load_rte(tmp_path)


@pytest.mark.parametrize("attack", ATTACKS)
def test_inject_preserves_real_labels_and_is_reproducible(attack):
    gold = pd.Series({"a": "0", "b": "1", "c": "0", "d": "1"})
    crowd = pd.DataFrame(
        [(f"w{w}", item, label) for w in range(8) for item, label in gold.items()],
        columns=["annotator_id", "item_id", "label"],
    )
    frame, planted = inject(crowd, gold, attack, 0.20, 0)
    again, again_planted = inject(crowd, gold, attack, 0.20, 0)
    pd.testing.assert_frame_equal(frame, again)
    assert planted == again_planted
    assert len(planted) == 2
    pd.testing.assert_frame_equal(frame.iloc[: len(crowd)], crowd)
    added = frame[frame.annotator_id.isin(planted)]
    assert not added.duplicated(["annotator_id", "item_id"]).any()
    if attack == "colluding":
        assert added.groupby("item_id").label.nunique().eq(1).all()
    elif attack == "poisoning":
        assert added.label.eq("1").all()
    else:
        assert added.label.isin(["0", "1"]).all()
