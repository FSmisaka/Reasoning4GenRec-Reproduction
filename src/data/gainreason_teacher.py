"""Construct GainReason reasoning-activation JSONL using the Amazon training split."""

import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import set_seed

from config import load_config
from src.data.gainreason import clean_reasoning, load_split, reasoning_path
from src.models.gainreason import load_model
from src.train.common import pick_device, resolve_category


# Amazon teacher instructions from the procedure in Appendix C.3.3.
_TEACHER_PROMPT = """Infer the user's likely next shopping interest from their chronological purchase history.

Purchase history:
{history}

Subsequent interaction, supplied privately as guidance:
{target}

Write from the perspective that the next interaction is unknown. Use only evidence in the history to make your case. Do not mention or identify the subsequent item, its brand or exact specifications, or the fact that you were given it. Do not predict an exact product.

When supported by the history, summarize the strongest recent, repeated, or related behavior; consider plausible continuations, complements, replacements, or changes of interest; then weigh the evidence for those directions. Keep sparse histories and weak evidence local and uncertain. Do not invent a user scenario or add possibilities only to fill a step.

Output only one to three concise English <Step>...</Step> blocks."""


def _metadata_text(metadata, fallback):
    fields = []
    for key in ("title", "brand", "categories", "description"):
        value = " ".join(str(metadata.get(key) or "").split())
        if value:
            fields.append(f"{key}={value[:240]}")
    return ", ".join(fields) or fallback


def teacher_prompt(row, metadata):
    history = []
    for position, (item, title) in enumerate(zip(row.history_item_ids, row.history_titles), 1):
        summary = _metadata_text(metadata.get(str(item), {}), title)
        history.append(f"{position}. {summary}")
    target = _metadata_text(metadata.get(str(row.target_item_id), {}), row.target_title)
    return _TEACHER_PROMPT.format(history="\n".join(history), target=target)


def _record(row, reasoning):
    return {"history_item_sid": list(row.history), "item_sid": row.target, "reasoning": reasoning}


def _resume(partial, rows):
    """Check that the existing output is a complete prefix of the selected train rows."""
    if not partial.is_file():
        return 0, 0
    count = usable = 0
    with partial.open("rb+") as handle:
        while line := handle.readline():
            if not line.endswith(b"\n"):
                handle.seek(-len(line), 1)
                handle.truncate()
                break
            result = json.loads(line)
            if count >= len(rows) or result != _record(rows[count], result["reasoning"]):
                raise ValueError(f"{partial} does not match the current dataset and teacher selection")
            usable += bool(result["reasoning"])
            count += 1
    return count, usable


def main(cfg=None):
    cfg = cfg or load_config("gainreason")
    data_cfg, teacher_cfg = cfg["data"], cfg["teacher"]
    category = resolve_category(data_cfg)
    destination = reasoning_path(data_cfg, category)
    if destination.exists():
        raise FileExistsError(f"GainReason reasoning file already exists: {destination}")
    batch_size = teacher_cfg["batch_size"]
    max_new_tokens = teacher_cfg["max_new_tokens"]
    limit = teacher_cfg.get("limit")
    if min(batch_size, max_new_tokens) < 1 or (limit is not None and limit < 1):
        raise ValueError("Teacher batch size, token budget and optional limit must be positive")
    seed = teacher_cfg["seed"]
    rows = load_split(
        data_cfg["root"], category, "train", max_history=data_cfg.get("max_history"),
        sample=limit or -1, seed=seed,
    )
    metadata_path = Path(data_cfg["root"]) / "index" / f"{category}.item.json"
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f"{destination.name}.partial")
    offset, usable = _resume(partial, rows)
    if offset < len(rows):
        model, tokenizer = load_model(teacher_cfg["model"], cfg["model"]["dtype"])
        device = pick_device()
        model.to(device).eval()
        with partial.open("a", encoding="utf-8") as output:
            for start in tqdm(range(offset, len(rows), batch_size), desc=f"GainReason teacher {category}"):
                batch = rows[start:start + batch_size]
                conversations = [[{"role": "user", "content": teacher_prompt(row, metadata)}] for row in batch]
                prompts = tokenizer.apply_chat_template(
                    conversations, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt", padding=True,
                    enable_thinking=teacher_cfg.get("enable_thinking", False),
                ).to(device)
                set_seed(seed + start)
                with torch.inference_mode():
                    generated = model.generate(
                        **prompts, max_new_tokens=max_new_tokens, do_sample=True,
                        pad_token_id=tokenizer.pad_token_id, use_cache=True,
                    )
                sequences = tokenizer.batch_decode(
                    generated[:, prompts["input_ids"].shape[1]:], skip_special_tokens=False,
                )
                for row, sequence in zip(batch, sequences):
                    answer = clean_reasoning(sequence)
                    usable += bool(answer)
                    output.write(json.dumps(_record(row, answer), ensure_ascii=False) + "\n")
                output.flush()
    if not usable:
        raise ValueError(f"The teacher emitted no usable <Step> blocks. Inspect {partial} and remove it before retrying.")
    partial.replace(destination)
    print(f"[GainReason teacher] Saved {usable} usable reasoning examples from {len(rows)} training rows to {destination}")
    return destination


if __name__ == "__main__":
    main()
