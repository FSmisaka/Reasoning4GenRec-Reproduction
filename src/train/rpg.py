import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import get_cosine_schedule_with_warmup

from config import load_config
from src.data.rpg import build_loader, output_dir, read_split
from src.data.sid import SidTable
from src.eval.rpg import evaluate
from src.models.rpg import RPG
from src.train.common import pick_device, resolve_category, run_config, set_seed


def load_codes(data_cfg, sid_cfg, category):
    if "index" in sid_cfg:
        path = sid_cfg["index"].format(category=category)
        table = SidTable.from_index_json(path)
        print(f"RPG SID: {table.n_items} items, {len(table.sid2items)} unique SIDs <- {path}")
        items = sorted(table.item2sid)
        return items, torch.tensor([table.item2sid[item] for item in items])

    out_dir = output_dir(data_cfg, category)
    sid_path = Path(data_cfg.get("sid_path", out_dir / "sid.json"))
    with sid_path.open(encoding="utf-8") as handle:
        sid = json.load(handle)
    for key in ("encoder", "pca_dim", "num_codebooks", "codebook_size"):
        if sid["config"][key] != sid_cfg[key]:
            raise ValueError(f"RPG SID {key} changed. Rebuild it with python -m src.data.rpg_sid.")

    items = sorted(map(int, sid["codes"]))
    return items, torch.tensor([sid["codes"][str(item)] for item in items])


def main(cfg=None):
    cfg = cfg or load_config("rpg")
    data_cfg, sid_cfg, model_cfg = cfg["data"], cfg["sid"], cfg["model"]
    train_cfg, eval_cfg = cfg["training"], cfg["evaluation"]
    category = resolve_category(data_cfg)
    out_dir = output_dir(data_cfg, category)
    item_ids, codes = load_codes(data_cfg, sid_cfg, category)
    set_seed(train_cfg["seed"])
    device = pick_device()
    train = read_split(data_cfg["root"], category, "train")
    valid = read_split(data_cfg["root"], category, "valid")
    max_history = model_cfg["n_positions"]
    train_loader = build_loader(train, item_ids, max_history, train_cfg["batch_size"], shuffle=True)
    valid_loader = build_loader(valid, item_ids, max_history, eval_cfg["batch_size"])
    model = RPG(codes, sid_cfg["codebook_size"], **model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, train_cfg["warmup_steps"], len(train_loader) * train_cfg["epochs"],
    )

    run = run_config(cfg, category)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "best.pt"
    best_score, best_epoch = -1.0, 0
    metric = f"NDCG@{max(eval_cfg['k_list'])}"
    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for histories, targets in train_loader:
            optimizer.zero_grad()
            loss = model.loss(histories.to(device), targets.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        metrics = evaluate(model, valid_loader, eval_cfg, device)
        print(f"RPG epoch {epoch} loss {total_loss / len(train_loader):.4f} valid {metrics}", flush=True)
        if metrics[metric] > best_score:
            best_score, best_epoch = metrics[metric], epoch
            with TemporaryDirectory(dir=out_dir) as tmp:
                temporary = Path(tmp) / checkpoint.name
                torch.save({
                    "state_dict": model.state_dict(), "config": run,
                    "item_ids": item_ids, "codes": codes, "best_valid": metrics,
                }, temporary)
                temporary.replace(checkpoint)
        if epoch - best_epoch >= train_cfg["patience"]:
            break
    print(f"RPG best epoch {best_epoch} -> {checkpoint}")


if __name__ == "__main__":
    main()
