import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import load_config
from src.data.lc_rec import history_text, output_dir, read_catalog, read_item_text, read_split
from src.train.common import pick_device, resolve_category


def annotation_inputs(rows, texts, max_history):
    latest = {}
    for row in rows:
        if row.user not in latest or len(row.history) >= len(latest[row.user].history):
            latest[row.user] = row
    titles = {item: text["title"] for item, text in texts.items()}
    for row in latest.values():
        history = history_text(row.history[-max_history:], titles)
        item = texts[row.target]
        query = (
            "Write one short shopping request that would lead to the following product. "
            "Omit its exact title and answer with the request only. "
            f"Product: {item['title']}. Details: {item['description']}"
        )
        preference = (
            "Summarize the likely shopping preferences suggested by the following products "
            f"in one short sentence. Products, in order: {history}"
        )
        yield row, query, preference


@torch.inference_mode()
def generate_labels(model, tokenizer, rows, options):
    conversations = [
        [{"role": "user", "content": prompt}]
        for _, query, preference in rows for prompt in (query, preference)
    ]
    inputs = tokenizer.apply_chat_template(
        conversations, add_generation_prompt=True, return_dict=True,
        tokenize=True, padding=True, return_tensors="pt", enable_thinking=False,
    ).to(model.device)
    tokens = model.generate(
        **inputs, do_sample=False, max_new_tokens=options["max_new_tokens"],
        pad_token_id=tokenizer.pad_token_id,
    )[:, inputs.input_ids.shape[1]:]
    labels = tokenizer.batch_decode(tokens, skip_special_tokens=True)
    for (row, _, _), query, preference in zip(rows, labels[::2], labels[1::2]):
        if query.strip() and preference.strip():
            yield {
                "user": row.user, "history": row.history, "target": row.target,
                "query": query.strip(), "preference": preference.strip(),
            }


def main():
    cfg = load_config("lc_rec")
    data, options = cfg["data"], cfg["teacher"]
    category = resolve_category(data)
    device = pick_device()
    sid_index = read_catalog(data, category, "index")
    texts = read_item_text(data, category, sid_index)
    rows = read_split(data, category, "train")
    examples = list(annotation_inputs(rows, texts, data["max_history"]))
    tokenizer = AutoTokenizer.from_pretrained(options["name"], padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(options["name"], torch_dtype=dtype).to(device).eval()
    batch_size = options["batch_size"]
    labels = []
    for start in tqdm(range(0, len(examples), batch_size), desc="LC-Rec annotations"):
        labels.extend(generate_labels(model, tokenizer, examples[start:start + batch_size], options))
    if not labels:
        raise ValueError("LC-Rec teacher produced no complete annotations")
    run_dir = output_dir(data, category)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "annotations.jsonl"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, delete=False) as handle:
        for label in labels:
            handle.write(json.dumps(label, ensure_ascii=False) + "\n")
    Path(handle.name).replace(path)
    print(f"{len(labels)} annotations → {path}")


if __name__ == "__main__":
    main()
