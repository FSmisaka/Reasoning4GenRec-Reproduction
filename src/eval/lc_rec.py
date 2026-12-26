import json
from collections import defaultdict

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from config import load_config
from src.data.splits import eval_suffix
from src.data.lc_rec import PROMPTS, output_dir, prompt_ids, read_split, sequence_rows, sid_prompt_ids
from src.eval.metrics import rank_metrics, rank_of
from src.train.common import pick_device, resolve_category


def catalog_tokens(tokenizer, sid_index):
    catalog, allowed = defaultdict(list), defaultdict(set)
    for item in sorted(sid_index, key=int):
        tokens = tuple(tokenizer.encode("".join(sid_index[item]), add_special_tokens=False))
        catalog[tokens].append(int(item))
        for level, token in enumerate(tokens):
            allowed[tokens[:level]].add(token)
        allowed[tokens].add(tokenizer.eos_token_id)
    return catalog, {prefix: sorted(tokens) for prefix, tokens in allowed.items()}


def ranked_items(model, tokenizer, prompts, catalog, allowed, num_beams):
    inputs = tokenizer.pad({"input_ids": prompts}, return_tensors="pt").to(model.device)
    width = inputs.input_ids.shape[1]
    pad = tokenizer.pad_token_id
    beams = min(num_beams, len(catalog))
    lengths = set(map(len, catalog))
    eos = tokenizer.eos_token_id

    def allowed_tokens(_, sequence):
        return allowed.get(tuple(sequence[width:].tolist()), [pad])

    outputs = model.generate(
        **inputs,
        generation_config=GenerationConfig(
            max_new_tokens=max(lengths) + int(len(lengths) > 1),
            eos_token_id=eos,
            length_penalty=0.0,
            num_beams=beams,
            num_return_sequences=beams,
            pad_token_id=pad,
            do_sample=False,
        ),
        prefix_allowed_tokens_fn=allowed_tokens,
    )
    codes = [tuple(row[:row.index(eos)] if eos in row else row) for row in outputs[:, width:].tolist()]
    for start in range(0, len(codes), beams):
        yield [
            item for code in dict.fromkeys(codes[start:start + beams])
            for item in catalog.get(code, ())
        ]


@torch.inference_mode()
def evaluate(model, tokenizer, rows, sid_index, data, options):
    sids = {int(item): "".join(tokens) for item, tokens in sid_index.items()}
    examples = sequence_rows(rows, sids, data["max_history"])
    catalog, allowed = catalog_tokens(tokenizer, sid_index)
    batch_size = options["batch_size"]
    lengths = sorted(set(map(len, catalog)))
    print("SID token lengths:", lengths, flush=True)
    prompt_limit = tokenizer.model_max_length - max(lengths) - 1
    results = []
    templates = [None] if model.config.model_type == "qwen3" else [p for p, _ in PROMPTS["seqrec"]]
    for prompt in templates:
        ranks = []
        for start in tqdm(range(0, len(rows), batch_size), desc="LC-Rec test"):
            batch = examples[start:start + batch_size]
            prompts = [
                sid_prompt_ids(tokenizer, row["history"], prompt_limit) if prompt is None
                else prompt_ids(tokenizer, prompt.format_map(row), prompt_limit)
                for row in batch
            ]
            predictions = ranked_items(model, tokenizer, prompts, catalog, allowed, options["num_beams"])
            ranks.extend(rank_of(row.target, ranked) for row, ranked in zip(
                rows[start:start + batch_size], predictions
            ))
        results.append(rank_metrics(ranks, options["k_list"]))
    return {
        "test": {metric: sum(r[metric] for r in results) / len(results) for metric in results[0]},
        "per_prompt": results,
        "sid_token_lengths": lengths,
    }


def main():
    cfg = load_config("lc_rec")
    data = cfg["data"]
    category = resolve_category(data)
    run_dir = output_dir(data, category)
    model_dir = run_dir / "model"
    sid_index = json.loads((model_dir / "sid_index.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    device = pick_device()
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype).to(device).eval()
    rows = read_split(data, category, "test")
    results = evaluate(model, tokenizer, rows, sid_index, data, cfg["evaluation"])
    legacy = results["sid_token_lengths"] != [len(next(iter(sid_index.values())))]
    stem = "metrics_reencoded" if legacy else "metrics"
    path = run_dir / f"{stem}{eval_suffix(category)}.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(path)
    print(results["test"])


if __name__ == "__main__":
    main()
