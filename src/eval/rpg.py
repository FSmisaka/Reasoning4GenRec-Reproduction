import argparse
from pathlib import Path

import torch

from config import load_config
from src.data.rpg import build_loader, output_dir, read_split
from src.eval.metrics import rank_metrics, rank_of
from src.models.rpg import RPG
from src.train.common import pick_device, resolve_category, save_run, set_seed


@torch.no_grad()
def build_graph(model, n_edges, chunk_size):
    weights = model.codebook_weights()
    similarities = weights @ weights.transpose(1, 2)
    codes = (model.item_tokens[1:] - 1) % model.codebook_size
    n_items = len(codes)
    n_edges = min(n_edges, n_items)
    graph = [codes.new_zeros((1, n_edges))]
    for start in range(0, n_items, chunk_size):
        rows = codes[start:start + chunk_size]
        scores = weights.new_zeros((len(rows), n_items))
        for level, similarity in enumerate(similarities):
            scores += similarity[rows[:, level, None], codes[None, :, level]]
        diagonal = torch.arange(len(rows), device=codes.device)
        scores[diagonal, diagonal + start] = torch.inf
        graph.append(scores.topk(n_edges, dim=1).indices + 1)
    return torch.cat(graph)


def top_indices(scores, k, stable):
    if stable:
        return scores.argsort(descending=True, stable=True)[..., :k]
    return scores.topk(min(k, scores.size(-1))).indices


def graph_rank(log_probs, item_tokens, adjacency, top_k, num_beams, propagation_steps, stable=False):
    starts = torch.randint(1, len(item_tokens), (len(log_probs), num_beams), device=log_probs.device)
    predictions = []
    for scores, beam in zip(log_probs, starts):
        for _ in range(propagation_steps):
            candidates = adjacency[beam].unique()
            logits = scores[item_tokens[candidates] - 1].mean(dim=-1)
            beam = candidates[top_indices(logits, num_beams, stable)]
        predictions.append(beam[:top_k].tolist())
    return predictions


@torch.inference_mode()
def evaluate(model, loader, cfg, device, adjacency=None):
    model.eval()
    top_k = min(max(cfg["k_list"]), len(model.item_tokens) - 1)
    stable = cfg.get("stable_ties", False)
    ranks = []
    for histories, targets in loader:
        log_probs = model(histories.to(device)).log_softmax(dim=-1).flatten(1)
        if adjacency is None:
            scores = log_probs[:, model.item_tokens[1:] - 1].mean(dim=-1)
            predictions = (top_indices(scores, top_k, stable) + 1).tolist()
        else:
            predictions = graph_rank(
                log_probs, model.item_tokens, adjacency, top_k,
                cfg["num_beams"], cfg["propagation_steps"], stable,
            )
        ranks.extend(rank_of(target, items) for target, items in zip(targets.tolist(), predictions))
    return rank_metrics(ranks, cfg["k_list"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate an RPG checkpoint on the test split")
    parser.add_argument("--checkpoint", type=Path)
    checkpoint = parser.parse_args(argv).checkpoint
    if checkpoint is None:
        data_cfg = load_config("rpg")["data"]
        checkpoint = output_dir(data_cfg, resolve_category(data_cfg)) / "best.pt"

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    data_cfg, eval_cfg = cfg["data"], cfg["evaluation"]
    category = data_cfg["category"]
    device = pick_device()
    model = RPG(saved["codes"], cfg["sid"]["codebook_size"], **cfg["model"]).to(device)
    model.load_state_dict(saved["state_dict"])
    rows = read_split(data_cfg["root"], category, "test")
    loader = build_loader(rows, saved["item_ids"], cfg["model"]["n_positions"], eval_cfg["batch_size"])
    graph = build_graph(model, eval_cfg["n_edges"], eval_cfg["chunk_size"])
    set_seed(eval_cfg.get("seed", cfg["training"]["seed"]))
    metrics = evaluate(model, loader, eval_cfg, device, graph)
    print(f"RPG test {category}: {metrics}")
    save_run(checkpoint.parent, cfg, saved["best_valid"], metrics, paper_ref=None)


if __name__ == "__main__":
    main()
