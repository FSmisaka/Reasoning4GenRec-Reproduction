import ast
import csv
import os
from io import StringIO
from pathlib import Path


def eval_suffix(category):
    mode = os.environ.get("TEST_SET", "full")
    if mode not in ("full", "no116"):
        raise ValueError("TEST_SET must be full or no116")
    return "_no116" if category == "Video_Games" and mode == "no116" else ""


def split_csv(root, category, split):
    path = Path(root) / split / f"{category}_5_2016-10-2018-11.csv"
    return test_csv(path) if split == "test" else path


def test_csv(path):
    if Path(path).name != "Video_Games_5_2016-10-2018-11.csv" or not eval_suffix("Video_Games"):
        return path
    stream = StringIO()
    with open(path, encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        writer = csv.DictWriter(stream, fieldnames=rows.fieldnames)
        writer.writeheader()
        removed = 0
        for row in rows:
            if row["item_id"] == "1747" and set(ast.literal_eval(row["history_item_id"])) == {1747}:
                removed += 1
            else:
                writer.writerow(row)
    if removed != 116:
        raise ValueError(f"Expected 116 Games exclusions, found {removed}")
    print(f"[test] Games no116: {rows.line_num - 1 - removed} rows")
    stream.seek(0)
    return stream


def split_rows(root, category, split):
    source = split_csv(root, category, split)
    if isinstance(source, Path):
        source = source.open(encoding="utf-8", newline="")
    with source:
        yield from csv.DictReader(source)
