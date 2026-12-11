import argparse
from pathlib import Path

import torch

from config import load_config
from src.data.item_sequences import build_loader, read_split
from src.eval.metrics import rank_metrics, rank_of
from src.models.rearec import ReaRec
from src.train.common import pick_device, resolve_category, save_run


def checkpoint_path(cfg, category, method):
    return Path(cfg["training"]["output_root"]) / category / method / "best.pt"


@torch.inference_mode()
def evaluate(model, loader, method, k_list, device):
    model.eval()
    top_k = min(max(k_list), model.item_embedding.num_embeddings - 1)
    ranks = []
    for histories, targets in loader:
        scores = model.full_scores(histories.to(device), method)
        predictions = (scores.topk(top_k, dim=-1).indices + 1).tolist()
        ranks.extend(
            rank_of(target, items) for target, items in zip(targets.tolist(), predictions)
        )
    return rank_metrics(ranks, k_list)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate ReaRec on the test split")
    parser.add_argument("--method", choices=("prl", "erl"), default="prl")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint
    if checkpoint is None:
        cfg = load_config("rearec")
        checkpoint = checkpoint_path(cfg, resolve_category(cfg["data"]), args.method)

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg, item_ids = saved["config"], saved["item_ids"]
    method = cfg["method"]
    data_cfg, model_cfg, eval_cfg = cfg["data"], cfg["model"], cfg["evaluation"]
    category = data_cfg["category"]
    rows = read_split(data_cfg["root"], category, "test")
    loader = build_loader(rows, item_ids, model_cfg["max_seq_len"], eval_cfg["batch_size"])
    device = pick_device()
    model = ReaRec(len(item_ids), **model_cfg).to(device)
    model.load_state_dict(saved["state_dict"])
    metrics = evaluate(model, loader, method, eval_cfg["k_list"], device)
    print(f"ReaRec {method.upper()} test {category}: {metrics}")
    save_run(checkpoint.parent, cfg, saved["best_valid"], metrics, paper_ref=None)


if __name__ == "__main__":
    main()
