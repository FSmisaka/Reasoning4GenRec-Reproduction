"""Amazon splits and chat formatting shared by all GainReason stages."""

import ast
import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path


SID_BEGIN_TOKEN = "<|sid_begin|>"
SID_END_TOKEN = "<|sid_end|>"
REASONING_OPEN = "<think>"
REASONING_CLOSE = "</think>"
SID_AFTER_REASONING = f"\n\n{SID_BEGIN_TOKEN}"
STEP_RE = re.compile(r"<Step>\s*((?:(?!</?Step>).)+?)\s*</Step>", re.DOTALL)
_SID_RE = re.compile(r"<a_\d+><b_\d+><c_\d+>(?:<d_\d+>)?")
_SYSTEM = "You are a helpful assistant.\n"
DIRECT_PROMPT = (
    "The user has interacted with items {history} in chronological order. "
    "Can you predict the next possible item that the user may expect?"
)


@dataclass(frozen=True)
class GainReasonExample:
    history: tuple[str, ...]
    target: str
    history_titles: tuple[str, ...]
    target_title: str
    history_item_ids: tuple[int, ...]
    target_item_id: int
    user_id: str


def sid_index_path(data_root, category):
    return Path(data_root) / "index" / f"{category}.index.json"


def load_sid_index(data_root, category):
    with sid_index_path(data_root, category).open(encoding="utf-8") as handle:
        return {int(item): "".join(tokens) for item, tokens in json.load(handle).items()}


def sample_records(records, size, seed):
    if 0 < size < len(records):
        return random.Random(seed).sample(records, size)
    return records


def load_split(data_root, category, split, *, max_history=None, sample=-1, seed=42):
    path = Path(data_root) / split / f"{category}_5_2016-10-2018-11.csv"
    if max_history is not None and max_history < 1:
        raise ValueError("max_history must be positive")
    start = -max_history if max_history is not None else 0
    with path.open(encoding="utf-8", newline="") as handle:
        rows = sample_records(list(csv.DictReader(handle)), sample, seed)
    return [
        GainReasonExample(
            history=tuple(ast.literal_eval(row["history_item_sid"])[start:]),
            target=row["item_sid"],
            history_titles=tuple(ast.literal_eval(row["history_item_title"])[start:]),
            target_title=row["item_title"],
            history_item_ids=tuple(map(int, ast.literal_eval(row["history_item_id"])[start:])),
            target_item_id=int(row["item_id"]),
            user_id=row["user_id"],
        )
        for row in rows
    ]


def chat_prompt_ids(tokenizer, user, *, thinking, system_prompt=_SYSTEM):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user},
    ]
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=False, enable_thinking=thinking,
    )
    suffix = tokenizer.decode(ids[-12:], skip_special_tokens=False).rstrip()
    if thinking and not suffix.endswith(REASONING_OPEN):
        # Earlier Qwen3 templates leave the opening tag to the model.
        ids += tokenizer.encode(f"{REASONING_OPEN}\n", add_special_tokens=False)
    elif not thinking and not suffix.endswith(REASONING_CLOSE):
        ids += tokenizer.encode(f"{REASONING_OPEN}\n\n{REASONING_CLOSE}\n\n", add_special_tokens=False)
    return ids


def reasoning_prompt(history):
    return (
        f"The user has sequentially interacted with items {', '.join(history)}. "
        "Can you recommend the next item for him? Let's think step by step before making "
        "recommendation. When reasoning, output only <Step>...</Step> blocks. "
        "After thinking, directly output the item semantic IDs."
    )


def reasoning_prompt_ids(tokenizer, history):
    return chat_prompt_ids(tokenizer, reasoning_prompt(history), thinking=True)


def wrap_sid(sid):
    return f"{SID_BEGIN_TOKEN}{sid}{SID_END_TOKEN}"


def reasoning_response(reasoning, sid):
    return f"{reasoning}\n{REASONING_CLOSE}{SID_AFTER_REASONING}{sid}{SID_END_TOKEN}"


def clean_reasoning(value):
    """Normalize offline teacher output to whole Step blocks."""
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if REASONING_CLOSE in value:
        thought, answer = value.split(REASONING_CLOSE, 1)
        # Qwen3 teacher output may put the requested blocks in its final answer.
        value = answer if STEP_RE.search(answer) else thought
    steps = (step.strip() for step in STEP_RE.findall(value))
    return "\n".join(f"<Step>{step}</Step>" for step in steps if step and step not in {"...", "…"})


def reasoning_path(data_cfg, category):
    pattern = data_cfg.get("reasoning_file")
    if pattern:
        return Path(str(pattern).format(category=category))
    return (
        Path(data_cfg["root"]) / "rec_reasoning_verl" / category / "train_reasoning_4step.jsonl"
    )


def load_reasoning(path, train_examples, max_history=None, *, sample=-1, seed=42):
    """Load native GainReason JSONL, checking that each example matches the active train split."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing GainReason offline reasoning data at {path}. "
            "Set data.reasoning_file or run the gainreason-teacher target first."
        )
    eligible = {(row.history, row.target) for row in train_examples}
    start = -max_history if max_history is not None else 0
    records = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            history = row["history_item_sid"]
            if isinstance(history, str):
                history = _SID_RE.findall(history)
            history = tuple(history[start:])
            target = str(row["item_sid"]).strip()
            if (history, target) not in eligible:
                raise ValueError(f"{path}:{number} does not match the active Amazon training split")
            reasoning = clean_reasoning(row["reasoning"])
            if reasoning:
                records.append((history, target, reasoning))
    if not records:
        raise ValueError(f"{path} contains no usable <Step> reasoning records")
    return sample_records(records, sample, seed)
