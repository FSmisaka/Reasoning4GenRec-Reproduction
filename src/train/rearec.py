import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from config import load_config
from src.data.item_sequences import build_loader, read_item_ids, read_split
from src.eval.rearec import checkpoint_path, evaluate
from src.models.rearec import ReaRec
from src.train.common import pick_device, resolve_category, run_config, set_seed


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train ReaRec with a SASRec backbone")
    parser.add_argument("--method", choices=("prl", "erl"), default="prl")
    method = parser.parse_args(argv).method
    cfg = load_config("rearec")
    data_cfg, model_cfg = cfg["data"], cfg["model"]
    train_cfg, eval_cfg = cfg["training"], cfg["evaluation"]
    category = resolve_category(data_cfg)
    root = data_cfg["root"]
    set_seed(train_cfg["seed"])
    device = pick_device()

    item_ids = read_item_ids(root, category)
    train = read_split(root, category, "train")
    valid = read_split(root, category, "valid")
    width = model_cfg["max_seq_len"]
    train_loader = build_loader(train, item_ids, width, train_cfg["batch_size"], shuffle=True)
    valid_loader = build_loader(valid, item_ids, width, eval_cfg["batch_size"])
    model = ReaRec(len(item_ids), **model_cfg).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"],
    )
    loss_fn = {"prl": model.prl_loss, "erl": model.erl_loss}[method]
    loss_options = cfg[method].copy()
    warmup_epochs = loss_options.pop("warmup_epochs", 0)
    run = run_config(cfg, category)
    run["method"] = method
    checkpoint = checkpoint_path(cfg, category, method)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    metric = f"NDCG@{max(eval_cfg['k_list'])}"
    best_score, best_epoch = -1.0, 0

    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        options = {**loss_options, "noise_std": 0.0} if epoch <= warmup_epochs else loss_options
        for histories, targets in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(histories.to(device), targets.to(device), **options)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scores = evaluate(model, valid_loader, method, eval_cfg["k_list"], device)
        print(
            f"ReaRec {method.upper()} epoch {epoch} "
            f"loss {total_loss / len(train_loader):.4f} valid {scores}",
            flush=True,
        )
        if scores[metric] > best_score:
            best_score, best_epoch = scores[metric], epoch
            with TemporaryDirectory(dir=checkpoint.parent) as tmp:
                temporary = Path(tmp) / checkpoint.name
                torch.save({
                    "state_dict": model.state_dict(), "config": run, "item_ids": item_ids,
                    "best_valid": scores,
                }, temporary)
                temporary.replace(checkpoint)
        if epoch - best_epoch >= train_cfg["patience"]:
            break
    print(f"ReaRec {method.upper()} best epoch {best_epoch} -> {checkpoint}")


if __name__ == "__main__":
    main()
