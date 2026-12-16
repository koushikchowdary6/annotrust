import pandas as pd
import pytest
from scripts.crowd_datasets import split_workers
from scripts.evaluate_crowd import dataset, metrics

from annotrust.worker_quality import worker_risks


def test_worker_split_is_reproducible_and_disjoint():
    frame = pd.DataFrame({"annotator_id": [str(i) for i in range(150)]})
    original = split_workers(frame)
    assert original == split_workers(frame.iloc[::-1])
    assert set(original["dev"]).isdisjoint(original["test"])
    assert len(original["dev"]) == len(original["test"]) == 60


def test_metrics_ties_and_missing_classes():
    stats = metrics([False, True], [False, False], [1, 1])
    assert stats == dict(fpr=0.0, recall=0.0, precision=0.0, auroc=0.5)
    assert metrics([False], [True], [0.9])["auroc"] is None


@pytest.mark.parametrize("name", ["cifar", "netease"])
def test_loader_checksum_precedes_parsing(name, tmp_path, monkeypatch):
    from scripts import crowd_datasets as datasets

    monkeypatch.setattr(datasets, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / datasets.SOURCES[name][1]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        datasets.panel(name)


@pytest.mark.parametrize("name", ["cifar", "netease"])
def test_real_development_panel(name):
    from scripts.crowd_datasets import ROOT, SOURCES

    if not (ROOT / "data" / SOURCES[name][1]).exists():
        pytest.skip("Run scripts.crowd_datasets to fetch real inputs")
    frame, gold = dataset(name, "dev")
    assert not frame.duplicated(["annotator_id", "item_id"]).any()
    assert set(frame.item_id) == set(gold.index)
    original = sorted(frame.annotator_id.unique())[0]
    scores = worker_risks(frame, {original})
    assert scores.keys() == set(frame.annotator_id)
    assert scores[original][0] >= 1
    assert all(score >= 0 for score, _ in scores.values())
