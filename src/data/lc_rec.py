import ast
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import ConcatDataset, Dataset

from src.data.rqvae_embed import _parse_maybe_list


PROMPTS = {
    "seqrec": (
        ("Given this chronological history: {history}. Predict the next item.", "{sid}"),
        ("Which item should follow this sequence of interactions? {history}", "{sid}"),
        ("Recommend one item for a user who interacted with {history}, in that order.", "{sid}"),
    ),
    "item2index": (
        ('Give the semantic ID of the item titled "{title}".', "{sid}"),
        ("Which item ID matches this description? {description}", "{sid}"),
        ("Identify the item by its title and details: {title}. {description}", "{sid}"),
    ),
    "index2item": (
        ("What is the title of item {sid}?", "{title}"),
        ("Describe item {sid}.", "{description}"),
        ("Give the title and details of item {sid}.", "{title}\n{description}"),
    ),
    "fusionseqrec": (
        ("Predict the title of the next item after {history}.", "{title}"),
        ("What features might the user want in the next item after {history}?", "{description}"),
        ("Given the ordered item titles {history_titles}, predict the next item's ID.", "{sid}"),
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
    path = Path(data["root"]) / split / f"{category}_5_2016-10-2018-11.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            Interaction(row["user_id"], tuple(ast.literal_eval(row["history_item_id"])),
                        int(row["item_id"]))
            for row in csv.DictReader(handle)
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


def training_rows(rows, sids, texts, data, seed, annotations=None):
    max_history = data["max_history"]
    sequential = sequence_rows(rows, sids, max_history)
    catalog = [{**text, "sid": sids[item]} for item, text in texts.items()]
    titles = {item: text["title"] for item, text in texts.items()}
    positions = range(len(rows))
    if 0 < data["fusion_samples"] < len(rows):
        positions = random.Random(seed).sample(positions, data["fusion_samples"])
    fusion = [
        {**sequential[pos], **texts[rows[pos].target],
         "history_titles": history_text(rows[pos].history[-max_history:], titles)}
        for pos in positions
    ]
    tasks = {
        "seqrec": sequential,
        "item2index": catalog,
        "index2item": catalog,
        "fusionseqrec": fusion,
    }
    if annotations is not None:
        search, preference = [], []
        by_interaction = {(r.user, r.history, r.target): row for r, row in zip(rows, sequential)}
        with annotations.open(encoding="utf-8") as handle:
            for line in handle:
                label = json.loads(line)
                key = (label["user"], tuple(label["history"]), label["target"])
                row = by_interaction[key]
                search.append({**row, "query": label["query"]})
                preference.append({**row, "preference": label["preference"]})
        tasks.update(itemsearch=search, preferenceobtain=preference)
    return tasks


def prompt_ids(tokenizer, instruction, max_length):
    prompt = f"### Instruction:\n{instruction}\n\n### Response:"
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    return bos + tokens[-(max_length - len(bos)):]


class InstructionDataset(Dataset):
    def __init__(self, rows, templates, tokenizer, max_length, *, sample_prompt=True):
        self.rows = rows
        self.templates = templates
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.sample_prompt = sample_prompt

    def __len__(self):
        return len(self.rows) * (1 if self.sample_prompt else len(self.templates))

    def __getitem__(self, index):
        if self.sample_prompt:
            prompt, response = random.choice(self.templates)
        else:
            index, template = divmod(index, len(self.templates))
            prompt, response = self.templates[template]
        row = self.rows[index]
        answer = self.tokenizer.encode(response.format_map(row), add_special_tokens=False)
        answer = answer[:self.max_length // 2 - 1] + [self.tokenizer.eos_token_id]
        prefix = prompt_ids(self.tokenizer, prompt.format_map(row), self.max_length - len(answer))
        return {"input_ids": prefix + answer, "labels": [-100] * len(prefix) + answer}


def training_dataset(tasks, tokenizer, max_length):
    return ConcatDataset([
        InstructionDataset(rows, PROMPTS[task], tokenizer, max_length)
        for task, rows in tasks.items()
    ])
