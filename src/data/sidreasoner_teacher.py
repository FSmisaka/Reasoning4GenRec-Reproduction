"""Generate the SIDReasoner enrichment corpora with gpt-6-luna."""

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from config import load_config

LUNA = "gpt-6-luna"
DEFAULT_BASE_URL = "https://svip.xty.app/v1"
PROMPTS_FILE = Path("../SIDReasoner/cases of data and prompts.md")
PROMPT_HEADINGS = (
    "Stage 1 · Comprehensive Analysis",
    "Stage 2 · Integration",
    "Stage 1 · Reasoning Generation",
    "Stage 2 · Integration with SIDs",
)
SID = re.compile(r"<a_\d+><b_\d+><c_\d+>")
ANALYSIS_KEYS = ("detailed_description", "use_cases", "target_audience", "key_features", "related_keywords")


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def selected_teacher(data_cfg):
    teacher = os.environ.get("SIDREASONER_TEACHER") or data_cfg.get("teacher", "official")
    if teacher not in ("official", LUNA):
        raise ValueError(f"SIDREASONER_TEACHER must be official or {LUNA}, got {teacher!r}")
    return teacher


def teacher_data_paths(index_file, teacher, indices=None):
    index_file = Path(index_file)
    category = index_file.name.removesuffix(".index.json")
    tag = ""
    if teacher == LUNA:
        indices = read_json(index_file) if indices is None else indices
        tag = f".{LUNA}.{fingerprint(indices)[:12]}"
    return (
        index_file.with_name(f"{category}.item_enhanced_v2{tag}.json"),
        index_file.with_name(f"{category}.integrated_narrative{tag}.csv"),
    )


def require_teacher_files(teacher, *paths):
    if teacher == LUNA:
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing. Run python -m src.data.sidreasoner_teacher first.")


def load_prompts(path):
    text = path.read_text(encoding="utf-8")
    sections = dict(re.findall(r"^#### ([^\n]+)\n(.*?)(?=^#{1,4} |\Z)", text, re.M | re.S))
    prompts = []
    for heading in PROMPT_HEADINGS:
        lines = sections.get(heading, "").splitlines()
        prompt = "\n".join(line[1:].lstrip() for line in lines if line.startswith(">")).strip()
        if not prompt:
            raise ValueError(f"Missing published prompt {heading!r} in {path}")
        prompts.append(prompt)
    return tuple(prompts)


def parse_analysis(text):
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3].strip()
    data = json.loads(text)
    if not isinstance(data, dict) or any(not data.get(key) for key in ANALYSIS_KEYS):
        raise ValueError("incomplete item analysis JSON")
    return data


def validate_sids(text, allowed, prefix=()):
    mentions = SID.findall(text)
    if set(mentions) - allowed or re.search(r"<[abc]_\d+>", SID.sub("", text)):
        raise ValueError("unexpected or incomplete SID")
    if mentions[:len(prefix)] != list(prefix):
        raise ValueError("missing required SID sequence")
    return text


class Teacher:
    def __init__(self, client, base_url, cache):
        self.client = client
        self.base_url = base_url
        self.cache = cache
        self.lock = Lock()

    def generate(self, prompt, data, parse):
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ]
        key = fingerprint([LUNA, self.base_url, messages])
        with self.lock:
            cached = self.cache.execute("SELECT answer FROM answers WHERE key = ?", (key,)).fetchone()
        if cached:
            return parse(cached[0])

        for attempt in range(3):
            reply = self.client.chat.completions.create(model=LUNA, messages=messages)
            choice = reply.choices[0]
            text = (choice.message.content or "").rsplit("</think>", 1)[-1].strip()
            try:
                if choice.finish_reason != "stop" or not text or "<think>" in text:
                    raise ValueError(f"no complete answer (finish_reason={choice.finish_reason})")
                parse(text)
            except ValueError:
                if attempt == 2:
                    raise
            else:
                break

        with self.lock, self.cache:
            self.cache.execute("INSERT OR IGNORE INTO answers VALUES (?, ?)", (key, text))
            cached = self.cache.execute("SELECT answer FROM answers WHERE key = ?", (key,)).fetchone()
        return parse(cached[0])


def generate_item(teacher, prompts, sid_parts, item):
    sid = "".join(sid_parts)
    metadata = {
        "Title": item["title"],
        "Brand": item.get("brand"),
        "Categories": item.get("categories"),
        "Description": item.get("description"),
        "Features": item.get("features"),
    }
    analysis = teacher.generate(
        prompts[0] + "\n\nReturn a JSON object with these keys: " + ", ".join(ANALYSIS_KEYS) + ".",
        metadata,
        parse_analysis,
    )
    narrative = teacher.generate(
        prompts[1].replace("{index}", sid),
        {**metadata, "SID_index": sid, "Enrichment from Stage 1": analysis},
        lambda text: validate_sids(text, {sid}, [sid]),
    )
    return {**item, "index": sid_parts, "llm_enhanced": analysis, "llm_stage2": narrative}


def generate_sequence(teacher, prompts, indices, items, row):
    history_ids = [str(item_id) for item_id in ast.literal_eval(row["history_item_id"])]
    history_titles = ast.literal_eval(row["history_item_title"])
    history_sids = ["".join(indices[item_id]) for item_id in history_ids]
    target_sid = "".join(indices[row["item_id"]])
    if history_sids != ast.literal_eval(row["history_item_sid"]) or target_sid != row["item_sid"]:
        raise ValueError(f"train CSV SID does not match index for user {row['user_id']}")
    history = [{"title": title, "sid": sid} for title, sid in zip(history_titles, history_sids, strict=True)]
    descriptions = [
        item | {"description": items[item_id].get("description") or item["title"]}
        for item, item_id in zip(history, history_ids, strict=True)
    ]
    reasoning = teacher.generate(
        prompts[2],
        {
            "User Interaction history": history,
            "Reference next item": row["item_title"],
            "Item Descriptions": descriptions,
        },
        lambda text: validate_sids(text, set(history_sids)),
    )
    narrative = teacher.generate(
        prompts[3],
        {
            "User interaction history": history,
            "Reference next item": {"title": row["item_title"], "sid": target_sid},
            "Reasoning path from Stage 1": reasoning,
        },
        lambda text: validate_sids(text, set(history_sids) | {target_sid}, history_sids),
    )
    return {**row, "reasoning_path": reasoning, "integrated_narrative": narrative}


def generate_rows(fn, rows, executor, workers, limit, desc):
    from tqdm import tqdm

    pending = islice(rows, limit)
    with tqdm(total=limit, desc=desc, unit="rows") as progress:
        while batch := list(islice(pending, workers * 4)):
            for row in executor.map(fn, batch):
                progress.update()
                yield row


def write_output(destination, write):
    if destination.exists():
        print(f"Already generated: {destination}")
        return
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False,
    )
    partial = Path(temporary.name)
    try:
        with temporary:
            write(temporary)
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Saved {destination}")


def main():
    data = load_config("sidreasoner")["data"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=data["categories"], required=True)
    parser.add_argument("--corpus", choices=("all", "items", "sequences"), default="all")
    parser.add_argument("--prompts-file", type=Path, default=PROMPTS_FILE)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Preview this many rows per corpus")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    api_key = os.environ.get("SIDREASONER_TEACHER_API_KEY")
    if not api_key:
        parser.error("Set SIDREASONER_TEACHER_API_KEY for the teacher endpoint")
    if not args.prompts_file.is_file():
        parser.error(f"Published prompt file not found: {args.prompts_file}. Use --prompts-file.")

    from openai import OpenAI

    root = Path(data["root"])
    category = data["categories"][args.dataset]
    index_file = root / "index" / f"{category}.index.json"
    indices = read_json(index_file)
    items = read_json(index_file.with_name(f"{category}.item.json"))
    item_path, sequence_path = teacher_data_paths(index_file, LUNA, indices)
    cache_path = item_path.with_name(f".{category}.{LUNA}.sqlite3")
    if args.limit is not None:
        item_path = item_path.with_suffix(f".preview-{args.limit}.json")
        sequence_path = sequence_path.with_suffix(f".preview-{args.limit}.csv")
    prompts = load_prompts(args.prompts_file)
    base_url = os.environ.get("SIDREASONER_TEACHER_BASE_URL", DEFAULT_BASE_URL)

    with (
        OpenAI(base_url=base_url, api_key=api_key, timeout=120.0, max_retries=2) as client,
        closing(sqlite3.connect(cache_path, check_same_thread=False)) as cache,
        ThreadPoolExecutor(max_workers=args.workers) as executor,
    ):
        cache.execute("PRAGMA journal_mode = WAL")
        with cache:
            cache.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, answer TEXT NOT NULL)")
        teacher = Teacher(client, base_url, cache)

        def write_items(output):
            def enrich(item_id):
                return item_id, generate_item(teacher, prompts, indices[item_id], items[item_id])

            rows = generate_rows(enrich, iter(items), executor, args.workers, args.limit, "Items")
            json.dump(dict(rows), output, ensure_ascii=False, indent=2)

        def write_sequences(output):
            def enrich(row):
                return generate_sequence(teacher, prompts, indices, items, row)

            train_path = root / "train" / f"{category}_5_2016-10-2018-11.csv"
            with train_path.open(encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                writer = csv.DictWriter(output, fieldnames=[*reader.fieldnames, "reasoning_path", "integrated_narrative"])
                writer.writeheader()
                writer.writerows(generate_rows(enrich, reader, executor, args.workers, args.limit, "Sequences"))

        if args.corpus in ("all", "items"):
            write_output(item_path, write_items)
        if args.corpus in ("all", "sequences"):
            write_output(sequence_path, write_sequences)


if __name__ == "__main__":
    main()
