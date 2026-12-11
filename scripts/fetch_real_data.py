"""Download and validate the pinned Snow et al. RTE annotation tables."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "rte"
SOURCE = "https://raw.githubusercontent.com/pmaglione/crowd-datasets/3efbceb525a13685355fd3d306b7ce1453302eb9/RTE"
WORKERS = "workerResponses.txt"
GOLD = "groundTruth.txt"
HASHES = {
    WORKERS: "72335cd2ca925de2eaef122980f20e947dcc93edf4bcc9228192d8f808bf58e1",
    GOLD: "b787fd5507c465c6d08636cc04e8c6a468cf682298b550f90c3993fa2b6558ff",
}


def load_rte(directory: Path) -> tuple[pd.DataFrame, pd.Series]:
    def table(filename: str, columns: list[str]) -> pd.DataFrame:
        frame = pd.read_csv(directory / filename, sep="\t", header=None, dtype=str)
        if frame.shape[1] != len(columns) or frame.empty or frame.isna().any().any():
            raise ValueError(f"Invalid RTE table: {filename}")
        frame.columns = columns
        if not frame.label.isin(["0", "1"]).all():
            raise ValueError(f"Invalid RTE label: {filename}")
        return frame

    crowd = table(WORKERS, ["annotator_id", "item_id", "label"])
    gold = table(GOLD, ["item_id", "label"])
    if crowd.duplicated(["annotator_id", "item_id"]).any() or gold.item_id.duplicated().any():
        raise ValueError("Duplicate RTE annotation or gold item")
    if set(crowd.item_id) != set(gold.item_id):
        raise ValueError("Crowd and gold item IDs differ")
    return crowd, gold.set_index("item_id").label


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for filename, expected in HASHES.items():
        with urlopen(f"{SOURCE}/{filename}", timeout=30) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {filename}")
        (DATA / filename).write_bytes(content)
    crowd, gold = load_rte(DATA)
    print(f"{len(crowd)} labels, {len(gold)} gold items, {crowd.annotator_id.nunique()} workers")


if __name__ == "__main__":
    main()
