"""Generate the SIDReasoner enrichment corpora with gpt-6-luna."""

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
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
FORMATTED_SID = re.compile(r"(<a_\d+>)\s*(<b_\d+>)\s*(<c_\d+>)")
SID_PART = re.compile(r"<[abc]_\d+>")
ANALYSIS_KEYS = ("detailed_description", "use_cases", "target_audience", "key_features", "related_keywords")


class MissingReply(Exception):
    pass


class InvalidReply(ValueError):
    pass


class IncompleteCorpus(Exception):
    pass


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
    text = FORMATTED_SID.sub(r"\1\2\3", text)
    mentions = SID.findall(text)
    unexpected = sorted(set(mentions) - allowed)
    incomplete = SID_PART.findall(SID.sub("", text))
    if unexpected or incomplete:
        raise ValueError(f"unexpected or incomplete SID ({', '.join((unexpected + incomplete)[:3])})")
    if mentions[:len(prefix)] != list(prefix):
        raise ValueError("missing required SID sequence")
    return text


def teacher_messages(prompt, data):
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
    ]


def reply_text(reply):
    if not reply.choices:
        raise ValueError("no choices returned")
    choice = reply.choices[0]
    text = (choice.message.content or "").rsplit("</think>", 1)[-1].strip()
    if choice.finish_reason != "stop" or not text or "<think>" in text:
        raise ValueError(f"no complete answer (finish_reason={choice.finish_reason})")
    return text


class Teacher:
    def __init__(self, client, base_url, cache):
        self.client = client
        self.base_url = base_url
        self.cache = cache
        self.lock = Lock()

    def generate(self, prompt, data, parse, *, step, retry_hint):
        if self.cache is None:
            raise MissingReply(step)
        messages = teacher_messages(prompt, data)
        # Keep the original request as the cache key for corrected replies too.
        key = fingerprint([LUNA, self.base_url, messages])
        with self.lock:
            cached = self.cache.execute("SELECT answer FROM answers WHERE key = ?", (key,)).fetchone()
        if cached:
            return parse(cached[0])
        if self.client is None:
            raise MissingReply(step)

        request = messages
        for attempt in range(3):
            reply = self.client.chat.completions.create(model=LUNA, messages=request)
            try:
                text = reply_text(reply)
                parsed = parse(text)
            except ValueError as error:
                if attempt == 2:
                    raise InvalidReply(f"{step}: {error}") from error
                request = [*messages, {
                    "role": "user",
                    "content": f"Retry the previous task. Validation failed ({error}). {retry_hint}",
                }]
            else:
                break

        with self.lock, self.cache:
            text = parsed if isinstance(parsed, str) else text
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
        step="item_analysis",
        retry_hint="Return only a complete JSON object with all requested keys.",
    )
    narrative = teacher.generate(
        prompts[1].replace("{index}", sid),
        {**metadata, "SID_index": sid, "Enrichment from Stage 1": analysis},
        lambda text: validate_sids(text, {sid}, [sid]),
        step="item_narrative",
        retry_hint=f"Include {sid} exactly as written and use it as the only item SID.",
    )
    return {**item, "index": sid_parts, "llm_enhanced": analysis, "llm_stage2": narrative}


def generate_sequence(teacher, prompts, indices, items, row):
    history_ids = [str(item_id) for item_id in ast.literal_eval(row["history_item_id"])]
    history_titles = ast.literal_eval(row["history_item_title"])
    history_sids = ["".join(indices[item_id]) for item_id in history_ids]
    allowed_sids = set(history_sids)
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
        lambda text: validate_sids(text, allowed_sids),
        step="sequence_reasoning",
        retry_hint=(
            f"If referring to an item, copy a complete SID verbatim from this history: {', '.join(history_sids)}. "
            "Describe the user's likely interests without naming a specific next item."
        ),
    )
    narrative = teacher.generate(
        prompts[3],
        {
            "User interaction history": history,
            "Reference next item": {"title": row["item_title"], "sid": target_sid},
            "Reasoning path from Stage 1": reasoning,
        },
        lambda text: validate_sids(text, allowed_sids | {target_sid}, history_sids),
        step="sequence_narrative",
        retry_hint=(
            f"Open with this exact SID sequence, including any repeats: {', '.join(history_sids)}. "
            f"After that, use only complete SIDs from this sequence and the reference SID {target_sid}."
        ),
    )
    return {**row, "reasoning_path": reasoning, "integrated_narrative": narrative}


def record_ids(row):
    return ("", row) if isinstance(row, str) else (row["user_id"], row["item_id"])


def generate_rows(fn, rows, executor, workers, limit, desc):
    from tqdm import tqdm

    def generate(row):
        try:
            return fn(row)
        except InvalidReply as error:
            return error

    pending = enumerate(islice(rows, limit), start=1)
    failed = 0
    with tqdm(total=limit, desc=desc, unit="rows") as progress:
        while batch := list(islice(pending, workers * 4)):
            results = executor.map(generate, (row for _, row in batch))
            for (number, row), result in zip(batch, results, strict=True):
                progress.update()
                if isinstance(result, InvalidReply):
                    failed += 1
                    user_id, item_id = record_ids(row)
                    tqdm.write(
                        f"{desc} row {number} (user_id={user_id!r}, item_id={item_id!r}): {result}",
                        file=sys.stderr,
                    )
                else:
                    yield result
    if failed:
        raise IncompleteCorpus(f"{desc}: {failed} rows still need valid replies")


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


@contextmanager
def read_cache(path):
    if not path.is_file():
        yield None
        return
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as cache:
        cache.execute("BEGIN")
        table = cache.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='answers'").fetchone()
        yield cache if table else None


def report_corpus(corpus, destination, rows, enrich, limit, pending_writer):
    published = destination.is_file()
    pending = Counter()
    total = 0
    for total, row in enumerate(islice(rows, limit), start=1):
        if published:
            continue
        try:
            enrich(row)
        except MissingReply as missing:
            step = str(missing)
            pending[step] += 1
            if pending_writer is not None:
                pending_writer.writerow([corpus, total, *record_ids(row), step])

    count = sum(pending.values())
    steps = ", ".join(f"{step}={pending[step]}" for step in sorted(pending))
    details = f" ({steps})" if steps else ""
    state = f". Output written to {destination}" if published else ". Output not written yet"
    stream = sys.stderr if pending_writer is not None else sys.stdout
    print(f"{corpus}: {total - count}/{total} rows complete, {count} pending{details}{state}", file=stream)


def teacher_api_key():
    parts = os.environ.get("SIDREASONER_TEACHER_API_KEY", "").split()
    if parts and parts[0].lower() == "bearer":
        parts = parts[1:]
    if len(parts) != 1 or not parts[0].isascii() or not parts[0].isprintable():
        raise ValueError("Set SIDREASONER_TEACHER_API_KEY to the model API key issued by your gateway")
    return parts[0]


@contextmanager
def teacher_client(base_url, api_key, max_retries=2):
    from openai import AuthenticationError, OpenAI

    with OpenAI(base_url=base_url, api_key=api_key, timeout=120.0, max_retries=max_retries) as client:
        try:
            yield client
        except AuthenticationError as error:
            host = error.response.url.host
            raise SystemExit(
                f"HTTP 401 from {host} for {LUNA}. Check that SIDREASONER_TEACHER_API_KEY "
                "is an enabled model API key issued by this gateway and "
                "SIDREASONER_TEACHER_BASE_URL matches its API address."
            ) from None


def main():
    data = load_config("sidreasoner")["data"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=data["categories"])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-api", action="store_true", help="Send one test request without loading data")
    modes.add_argument("--status", action="store_true", help="Read cached progress offline")
    modes.add_argument("--list-pending", action="store_true", help="Write pending input rows as CSV to stdout, offline")
    parser.add_argument("--corpus", choices=("all", "items", "sequences"), default="all")
    parser.add_argument("--prompts-file", type=Path, default=PROMPTS_FILE)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Preview this many rows per corpus")
    args = parser.parse_args()
    if not args.check_api and args.dataset is None:
        parser.error("--dataset is required")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    status_only = args.status or args.list_pending
    if not status_only:
        try:
            api_key = teacher_api_key()
        except ValueError as error:
            parser.error(str(error))
    base_url = os.environ.get("SIDREASONER_TEACHER_BASE_URL", DEFAULT_BASE_URL).strip()
    if not base_url:
        parser.error("SIDREASONER_TEACHER_BASE_URL is empty")
    if args.check_api:
        with teacher_client(base_url, api_key, max_retries=0) as client:
            client.chat.completions.create(
                model=LUNA,
                messages=[{"role": "user", "content": "Reply with OK."}],
            )
            print(f"API check passed for {LUNA} via {client.base_url.host}.")
        return

    if not args.prompts_file.is_file():
        parser.error(f"Published prompt file not found: {args.prompts_file}. Use --prompts-file.")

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
    train_path = root / "train" / f"{category}_5_2016-10-2018-11.csv"
    run_items = args.corpus in ("all", "items")
    run_sequences = args.corpus in ("all", "sequences")

    def enrich_item(teacher, item_id):
        return item_id, generate_item(teacher, prompts, indices[item_id], items[item_id])

    def enrich_sequence(teacher, row):
        return generate_sequence(teacher, prompts, indices, items, row)

    if status_only:
        pending_writer = None
        if args.list_pending:
            pending_writer = csv.writer(sys.stdout, lineterminator="\n")
            pending_writer.writerow(["corpus", "row", "user_id", "item_id", "missing_step"])
        with read_cache(cache_path) as cache:
            teacher = Teacher(None, base_url, cache)
            if run_items:
                report_corpus(
                    "items", item_path, items, lambda item_id: enrich_item(teacher, item_id),
                    args.limit, pending_writer,
                )
            if run_sequences:
                with train_path.open(encoding="utf-8", newline="") as source:
                    report_corpus(
                        "sequences", sequence_path, csv.DictReader(source),
                        lambda row: enrich_sequence(teacher, row), args.limit, pending_writer,
                    )
        return

    incomplete = []
    with (
        teacher_client(base_url, api_key) as client,
        closing(sqlite3.connect(cache_path, check_same_thread=False)) as cache,
        ThreadPoolExecutor(max_workers=args.workers) as executor,
    ):
        cache.execute("PRAGMA journal_mode = WAL")
        with cache:
            cache.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, answer TEXT NOT NULL)")
        teacher = Teacher(client, base_url, cache)

        def write_items(output):
            rows = generate_rows(
                lambda item_id: enrich_item(teacher, item_id), items, executor, args.workers, args.limit, "Items",
            )
            json.dump(dict(rows), output, ensure_ascii=False, indent=2)

        def write_sequences(output):
            with train_path.open(encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                writer = csv.DictWriter(output, fieldnames=[*reader.fieldnames, "reasoning_path", "integrated_narrative"])
                writer.writeheader()
                writer.writerows(generate_rows(
                    lambda row: enrich_sequence(teacher, row), reader, executor, args.workers, args.limit, "Sequences",
                ))

        for selected, path, write in (
            (run_items, item_path, write_items), (run_sequences, sequence_path, write_sequences),
        ):
            if selected:
                try:
                    write_output(path, write)
                except IncompleteCorpus as error:
                    incomplete.append(str(error))
    if incomplete:
        raise SystemExit(
            "\n".join(incomplete)
            + "\nValid replies are cached. Use --list-pending to inspect missing rows and rerun to resume."
        )


if __name__ == "__main__":
    main()
