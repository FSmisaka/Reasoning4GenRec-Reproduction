from pathlib import Path

from src.data.item_sequences import build_loader as build_loader
from src.data.item_sequences import read_split as read_split


def output_dir(data_cfg, category):
    return Path(data_cfg["output_root"]) / category
