import ast
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import Dataset

from src.data.rqvae_embed import _parse_maybe_list
from src.data.sidreasoner_data import (
    FusionSeqRecDataset,
    SFTData,
    SidItemFeatDataset,
    SidSFTDataset,
    TitleHistory2SidSFTDataset,
    mask_assistant_response_only,
)
from src.data.splits import split_csv, split_rows
from src.models.sidreasoner import category_phrase


PROMPTS = {
    "seqrec": (
        ("Given this chronological history: {history}. Predict the next item.", "{sid}"),
        ("Which item should follow this sequence of interactions? {history}", "{sid}"),
        ("Recommend one item for a user who interacted with {history}, in that order.", "{sid}"),
    ),
    "itemsearch": (
        ("Find an item for this request: {query}", "{sid}"),
        ("The user interacted with {history}. Find an item matching this request: {query}", "{sid}"),
    ),
    "preferenceobtain": (
        ("Infer the user's preferences from these past interactions: {history}", "{preference}"),
        ("Summarize what the user tends to look for based on this history: {history}", "{preference}"),
    ),
}


@dataclass(frozen=True)
class Interaction:
    user: str
    history: tuple[int, ...]
    target: int


def output_dir(data, category):
    return Path(data["output_root"]) / category


def read_split(data, category, split):
    return [
        Interaction(row["user_id"], tuple(ast.literal_eval(row["history_item_id"])),
                    int(row["item_id"]))
        for row in split_rows(data["root"], category, split)
    ]


def read_catalog(data, category, kind):
    path = Path(data["root"]) / "index" / f"{category}.{kind}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def read_item_text(data, category, sid_index):
    items = read_catalog(data, category, "item")
    texts = {}
    for item in sid_index:
        meta = items[item]
        title = (meta["title"] or f"Item {item}").strip()[:160]
        description = _parse_maybe_list(meta["description"])[:1024] or title
        texts[int(item)] = {"title": title, "description": description}
    return texts


def history_text(history, lookup):
    return ", ".join(lookup[item] for item in history)


def sequence_rows(rows, sids, max_history):
    return [
        {"history": history_text(row.history[-max_history:], sids), "sid": sids[row.target]}
        for row in rows
    ]


def alignment_paths(data, category):
    root = Path(data["root"])
    item = root / "index" / f"{category}.item.json"
    snapshot = os.environ.get("LC_REC_SID_ROOT")
    if snapshot:
        folder = Path(snapshot) / category
        return {
            "item_file": item,
            "index_file": folder / f"{category}.index.json",
            "train_file": folder / "train_5_2016-10-2018-11.csv",
            "valid_file": folder / "valid_5_2016-10-2018-11.csv",
        }
    return {
        "item_file": item,
        "index_file": root / "index" / f"{category}.index.json",
        "train_file": split_csv(root, category, "train"),
        "valid_file": split_csv(root, category, "valid"),
    }


def alignment_datasets(paths, tokenizer, max_length, category, seed):
    common = dict(
        tokenizer=tokenizer, max_len=max_length, seed=seed,
        category=category_phrase(category), mask_assistant=True,
    )
    catalog = dict(item_file=paths["item_file"], index_file=paths["index_file"])
    train = paths["train_file"]
    tasks = [
        SidSFTDataset(train_file=train, **common),
        SidItemFeatDataset(**catalog, **common),
        FusionSeqRecDataset(train_file=train, **catalog, **common),
        SFTData(train_file=train, **common),
        TitleHistory2SidSFTDataset(train_file=train, **catalog, **common),
    ]
    valid = SidSFTDataset(train_file=paths["valid_file"], **common)
    return tasks, valid


def annotation_datasets(annotations, data, category, sid_index, tokenizer, max_length):
    rows = read_split(data, category, "train")
    sids = {int(item): "".join(tokens) for item, tokens in sid_index.items()}
    sequential = sequence_rows(rows, sids, data["max_history"])
    by_interaction = {(r.user, r.history, r.target): row for r, row in zip(rows, sequential)}
    labeled = []
    with annotations.open(encoding="utf-8") as handle:
        for line in handle:
            label = json.loads(line)
            key = (label["user"], tuple(label["history"]), label["target"])
            labeled.append({**by_interaction[key], "query": label["query"], "preference": label["preference"]})
    return [
        InstructionDataset(labeled, PROMPTS[task], tokenizer, max_length)
        for task in ("itemsearch", "preferenceobtain")
    ]


def sid_prompt_ids(tokenizer, history, max_length):
    messages = [
        {"role": "system", "content": SidSFTDataset.system_prompt},
        {"role": "user", "content": SidSFTDataset.user_prompt.format(history=history)},
    ]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )[-max_length:]


def prompt_ids(tokenizer, instruction, max_length):
    prompt = f"### Instruction:\n{instruction}\n\n### Response:"
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    return bos + tokens[-(max_length - len(bos)):]


class InstructionDataset(Dataset):
    def __init__(self, rows, templates, tokenizer, max_length):
        self.rows = rows
        self.templates = templates
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        prompt, response = random.choice(self.templates)
        row = self.rows[index]
        if self.tokenizer.chat_template:
            answer = response.format_map(row)
            messages = [
                {"role": "user", "content": prompt.format_map(row)},
                {"role": "assistant", "content": answer},
            ]
            ids, mask, labels = mask_assistant_response_only(
                self.tokenizer, messages, answer, self.max_length
            )
            return {"input_ids": ids, "attention_mask": mask, "labels": labels}
        answer = self.tokenizer.encode(response.format_map(row), add_special_tokens=False)
        answer = answer[:self.max_length // 2 - 1] + [self.tokenizer.eos_token_id]
        prefix = prompt_ids(self.tokenizer, prompt.format_map(row), self.max_length - len(answer))
        return {"input_ids": prefix + answer, "labels": [-100] * len(prefix) + answer}
