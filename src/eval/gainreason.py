"""Evaluate GainReason on the repository's held-out Amazon interactions."""

import argparse
import json
import os
from collections import defaultdict
from itertools import takewhile
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import GenerationConfig

from config import load_config
from src.data.gainreason import (
    REASONING_CLOSE,
    SID_AFTER_REASONING,
    SID_BEGIN_TOKEN,
    load_sid_index,
    load_split,
    reasoning_prompt_ids,
)
from src.eval.metrics import rank_metrics, rank_of
from src.models.gainreason import checkpoint_path, load_model, sid_token_ids, token_id
from src.train.common import pick_device, resolve_category, run_config


def _left_pad(sequences, pad_id, device):
    width = max(map(len, sequences))
    input_ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for index, sequence in enumerate(sequences):
        input_ids[index, -len(sequence):] = torch.tensor(sequence)
        attention_mask[index, -len(sequence):] = 1
    return input_ids.to(device), attention_mask.to(device)


def _reasoning_generation(tokenizer, model, max_tokens, pad_id):
    closing = token_id(tokenizer, REASONING_CLOSE)
    sid_begin = token_id(tokenizer, SID_BEGIN_TOKEN)
    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    return closing, GenerationConfig(
        do_sample=False,
        max_new_tokens=max_tokens,
        eos_token_id=sorted(set(eos_ids or ()) | {closing, sid_begin}),
        pad_token_id=pad_id,
    )


def _reasoning_contexts(model, tokenizer, prompts, close_id, generation, device):
    stop_ids = set(generation.eos_token_id)
    ids, mask = _left_pad(prompts, generation.pad_token_id, device)
    outputs = model.generate(
        input_ids=ids,
        attention_mask=mask,
        generation_config=generation,
    )
    suffix = [close_id] + tokenizer.encode(SID_AFTER_REASONING, add_special_tokens=False)
    newline = tokenizer.encode("\n", add_special_tokens=False)
    contexts, traces, closed = [], [], []
    for prompt, sequence in zip(prompts, outputs[:, ids.shape[1]:].tolist()):
        reasoning = list(takewhile(lambda token: token not in stop_ids, sequence))
        close_found = len(reasoning) < len(sequence) and sequence[len(reasoning)] == close_id
        # Complete the output boundary if the model ran out of tokens or ended early.
        boundary = suffix if close_found or not reasoning else newline + suffix
        contexts.append(prompt + reasoning + boundary)
        traces.append(tokenizer.decode(reasoning, skip_special_tokens=True).strip())
        closed.append(close_found)
    return contexts, traces, closed


def _catalog_tokens(tokenizer, sid_index):
    items_by_tokens = defaultdict(list)
    for item_id, sid in sorted(sid_index.items()):
        ids = tuple(sid_token_ids(tokenizer, sid))
        if len(ids) != 3:
            raise ValueError(f"Expected three SID tokens for catalog item {item_id}, got {sid!r}")
        items_by_tokens[ids].append(item_id)
    if not items_by_tokens:
        raise ValueError("GainReason evaluation requires a nonempty item catalog")

    allowed = defaultdict(set)
    for tokens in items_by_tokens:
        for index, token in enumerate(tokens):
            allowed[tokens[:index]].add(token)
    return items_by_tokens, {prefix: sorted(tokens) for prefix, tokens in allowed.items()}


def _rank_items(model, contexts, catalog, allowed, num_beams, top_k, pad_id, device):
    ids, mask = _left_pad(contexts, pad_id, device)
    width = ids.shape[1]
    num_beams = min(num_beams, len(catalog))

    def allowed_tokens(_, sequence):
        # A sparse trie can leave unused beam slots until later codebook levels.
        return allowed.get(tuple(sequence[width:].tolist()), [pad_id])

    output = model.generate(
        input_ids=ids,
        attention_mask=mask,
        generation_config=GenerationConfig(
            do_sample=False,
            max_new_tokens=3,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            pad_token_id=pad_id,
        ),
        prefix_allowed_tokens_fn=allowed_tokens,
    )
    beams = output[:, width:].tolist()
    for start in range(0, len(beams), num_beams):
        ranked = list(dict.fromkeys(
            item for beam in beams[start:start + num_beams]
            for item in catalog.get(tuple(beam), ())
        ))
        yield ranked[:top_k]


@torch.inference_mode()
def evaluate(model, tokenizer, examples, sid_index, options, device):
    batch_size = options["batch_size"]
    num_beams = options["num_beams"]
    max_tokens = options["max_reasoning_tokens"]
    k_list = options["k_list"]
    if not k_list or min(k_list) < 1 or num_beams < max(k_list):
        raise ValueError("GainReason requires positive k_list values no greater than num_beams")
    if batch_size < 1 or max_tokens < 1 or not examples:
        raise ValueError("GainReason requires a nonempty test set and positive decoding limits")

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("GainReason tokenizer has no padding or EOS token")
    catalog, allowed = _catalog_tokens(tokenizer, sid_index)
    close_id, generation = _reasoning_generation(tokenizer, model, max_tokens, pad_id)
    model.eval()
    predictions, ranks = [], []
    for start in tqdm(range(0, len(examples), batch_size), desc="GainReason evaluation"):
        batch = examples[start:start + batch_size]
        prompts = [reasoning_prompt_ids(tokenizer, example.history) for example in batch]
        contexts, traces, closed = _reasoning_contexts(
            model, tokenizer, prompts, close_id, generation, device
        )
        ranked = _rank_items(
            model, contexts, catalog, allowed, num_beams, max(k_list), pad_id, device
        )
        for example, trace, close_found, items in zip(batch, traces, closed, ranked):
            ranks.append(rank_of(example.target_item_id, items))
            predictions.append({
                "user_id": example.user_id,
                "history_item_ids": list(example.history_item_ids),
                "target_item_id": example.target_item_id,
                "ranked_item_ids": items,
                "cot": trace,
                "close_found": close_found,
            })

    metrics = rank_metrics(ranks, k_list)
    for k in k_list:
        metrics[f"HR@{k}"] = metrics[f"Recall@{k}"]
    return metrics, predictions


def main(cfg=None, output=None):
    cfg = cfg or load_config("gainreason")
    data_cfg, options = cfg["data"], cfg["evaluation"]
    category = resolve_category(data_cfg)
    model_path = Path(os.environ.get("MODEL") or checkpoint_path(
        category, "rl", output_dir=cfg["training"]["output_dir"]
    )).expanduser()
    if not model_path.is_dir():
        raise FileNotFoundError(f"GainReason checkpoint not found: {model_path}")

    sid_index = load_sid_index(data_cfg["root"], category)
    examples = load_split(
        data_cfg["root"], category, "test", max_history=data_cfg["max_history"]
    )
    if options["limit"] is not None:
        if options["limit"] < 1:
            raise ValueError("GainReason evaluation.limit must be positive")
        examples = examples[:options["limit"]]
    for example in examples:
        if sid_index.get(example.target_item_id) != example.target:
            raise ValueError(f"Test target {example.target_item_id} does not match the SID catalog")

    device = pick_device()
    model, tokenizer = load_model(model_path, cfg["model"]["dtype"])
    model.to(device)
    metrics, predictions = evaluate(model, tokenizer, examples, sid_index, options, device)

    label = model_path.parent.name if model_path.name == "final_checkpoint" else model_path.name
    output_path = Path(output or Path(options["output_dir"]) / category / f"{label}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": str(model_path),
        "config": run_config(cfg, category),
        "test": metrics,
        "n_test": len(predictions),
        "n_reasoning_closed": sum(row["close_found"] for row in predictions),
        "predictions": predictions,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[GainReason] {category} test: {metrics}")
    print(f"[GainReason] Saved {output_path}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Test results JSON path")
    main(output=parser.parse_args().output)
