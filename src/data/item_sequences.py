import ast
import json
from pathlib import Path

from src.data.splits import split_rows


def read_item_ids(data_root, category):
    path = Path(data_root) / "index" / f"{category}.item.json"
    with path.open(encoding="utf-8") as handle:
        return sorted(map(int, json.load(handle)))


def read_split(data_root, category, split):
    return [
        (ast.literal_eval(row["history_item_id"]), int(row["item_id"]))
        for row in split_rows(data_root, category, split)
    ]


def build_loader(rows, item_ids, max_history, batch_size, *, shuffle=False):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    item_positions = {item: pos for pos, item in enumerate(item_ids, start=1)}
    width = min(max_history, max(len(history) for history, _ in rows))
    histories, targets = [], []
    for history, target in rows:
        sequence = [item_positions[item] for item in history[-width:]]
        histories.append(sequence + [0] * (width - len(sequence)))
        targets.append(item_positions[target])
    dataset = TensorDataset(torch.tensor(histories), torch.tensor(targets))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
