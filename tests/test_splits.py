import csv

from src.data.item_sequences import read_split
from src.data.splits import eval_suffix, split_csv


def test_games_no116(tmp_path, monkeypatch):
    category = "Video_Games"
    path = tmp_path / "test" / f"{category}_5_2016-10-2018-11.csv"
    path.parent.mkdir()
    keep = [([1, 1747], 1747), ([1747], 2), ([2], 2)]
    repeated = [([1747] * (i % 10 + 1), 1747) for i in range(116)]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["history_item_id", "item_id"])
        writer.writerows(repeated + keep)

    monkeypatch.delenv("TEST_SET", raising=False)
    assert read_split(tmp_path, category, "test") == repeated + keep
    monkeypatch.setenv("TEST_SET", "no116")
    assert read_split(tmp_path, category, "test") == keep
    assert eval_suffix(category) == "_no116"
    for split in ("train", "valid"):
        assert split_csv(tmp_path, category, split) == tmp_path / split / path.name
    for other in ("Office_Products", "Industrial_and_Scientific"):
        assert not eval_suffix(other)
        assert split_csv(tmp_path, other, "test").name.startswith(other)
    monkeypatch.setenv("TEST_SET", "full")
    assert read_split(tmp_path, category, "test") == repeated + keep
