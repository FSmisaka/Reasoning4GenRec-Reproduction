"""在相同的分层训练样本上比较官方、旧 Luna 和候选 Prompt 3/4。默认离线。"""

import argparse
import ast
import csv
import json
import os
import random
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

from tokenizers import Tokenizer

from config import load_config
from src.data import sidreasoner_teacher as teacher

P3 = "reasoning_path"
P4 = "integrated_narrative"
SID = teacher.SID
BUCKETS = ("1", "2-3", "4-6", "7+")


def bucket(n):
    return BUCKETS[0 if n == 1 else 1 if n <= 3 else 2 if n <= 6 else 3]


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from enumerate(csv.DictReader(stream), 1)


def sample_rows(path, size, seed):
    groups = defaultdict(list)
    for number, row in read_rows(path):
        groups[bucket(len(ast.literal_eval(row["history_item_sid"])))].append(number)
    if size > sum(map(len, groups.values())):
        raise ValueError("样本数超过训练集大小")
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < size:
        for name in BUCKETS:
            if groups[name] and len(selected) < size:
                selected.append(groups[name].pop())
    return selected


def paired_rows(train, paths, selected, indices):
    wanted = set(selected)
    rows = {n: row for n, row in read_rows(train) if n in wanted}
    pairs = {n: {} for n in selected}
    for n, row in rows.items():
        history = ast.literal_eval(row["history_item_sid"])
        expected = ["".join(indices[str(k)]) for k in ast.literal_eval(row["history_item_id"])]
        if not history or history != expected or row["item_sid"] != "".join(indices[row["item_id"]]):
            raise ValueError(f"训练集第 {n} 条与 SID 索引不一致")
    for label, path in paths.items():
        for n, row in read_rows(path):
            if n in wanted:
                diff = {k for k, v in rows[n].items() if row[k] != v}
                if diff and (label != "official" or diff - {"history_item_sid", "item_sid"}):
                    raise ValueError(f"{path} 第 {n} 条与训练集不一致")
                pairs[n][label] = {f: row[f] for f in (P3, P4)}
                # Official Office and Industrial CSVs use a different SID map for the same items.
                if diff:
                    history = ast.literal_eval(row["history_item_sid"])
                    if len(history) != len(ast.literal_eval(rows[n]["history_item_id"])) or not all(
                        SID.fullmatch(sid) for sid in [*history, row["item_sid"]]
                    ):
                        raise ValueError(f"{path} 第 {n} 条 SID 异常")
                    pairs[n][label].update(history_item_sid=row["history_item_sid"], item_sid=row["item_sid"])
        if any(label not in pairs[n] for n in selected):
            raise ValueError(f"{path} 缺少配对样本")
    return [{"row": n, "input": rows[n], "outputs": pairs[n]} for n in selected]


def load_tokenizer(cfg, category, indices, override, pairs):
    locations = [override] if override else [
        Path("runs/sidreasoner") / f"{category}_stage1_sft/final_checkpoint",
        Path("runs/sidreasoner") / f"{category}_stage2_activation/final_checkpoint",
        Path(cfg["model"]["base_model"]),
    ]
    for path in locations:
        path = path / "tokenizer.json" if path.is_dir() else path
        if path.is_file():
            tok = Tokenizer.from_file(str(path))
            tok.no_truncation()
            tok.no_padding()
            parts = {s for ids in indices.values() for s in ids}
            for pair in pairs:
                official = pair["outputs"]["official"]
                for field in ("history_item_sid", "item_sid"):
                    parts.update(teacher.SID_PART.findall(official.get(field, "")))
            tok.add_tokens(sorted(parts - set(tok.get_vocab())))
            return tok, str(path)
    raise ValueError("找不到本地 Qwen3 分词器，请指定 --tokenizer 路径或 tokenizer.json")


def metrics(field, text, row, tok, think_limit=256):
    history = ast.literal_eval(row["history_item_sid"])
    target = row["item_sid"]
    text = text.strip()
    ids = SID.findall(text)
    allowed = set(history)
    result = {
        "tokens": len(tok.encode(text, add_special_tokens=False).ids),
        "multi_paragraph": bool(re.search(r"\n\s*\n", text)),
        "no_sid": not ids,
        "history_coverage": len(allowed.intersection(ids)) / len(allowed),
        "malformed_sid": bool(re.search(r"<[abc]_", SID.sub("", text))),
        "history_title_match": any(
            len(title.strip()) >= 6 and title.strip().casefold() in text.casefold()
            for title in ast.literal_eval(row.get("history_item_title", "[]"))
        ),
    }
    if field == P3:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        last = SID.findall(sentences[-1])
        result.update(
            over_think_budget=len(tok.encode(f"<think>\n{text}\n</think>", add_special_tokens=False).ids) > think_limit,
            sid_in_last=bool(last),
            sids_only_in_last=bool(last) and len(last) == len(ids),
            i_see=bool(re.match(r"I see\b", text, re.I)),
            target_outside_history=target not in allowed and target in ids,
        )
    else:
        allowed.add(target)
        prefix = ids[:len(history)] == history
        result.update(
            ordered_history=prefix,
            target_present=target in ids,
            target_after_history=prefix and target in ids[len(history):],
            target_at_end=text.rstrip(".!? ").endswith(target),
            history_reused=prefix and bool((set(history) - {target}).intersection(ids[len(history):])),
        )
    result["unexpected_sid"] = bool(set(ids) - allowed)
    return result


def summarize(pairs, field, label):
    rows = [p["metrics"][label][field] for p in pairs]
    texts = [p["outputs"][label][field] for p in pairs]
    openings = Counter(" ".join(SID.sub("SID", s).lower().split()[:3]) for s in texts)
    top, count = openings.most_common(1)[0]
    stats = {
        "n": len(rows),
        **{k: mean(row[k] for row in rows) for k in rows[0]},
        "top_opening": top, "top_opening_rate": count / len(rows),
    }
    if field == P3:
        second = Counter()
        for text in texts:
            paragraphs = re.split(r"\n\s*\n", text.strip())
            if len(paragraphs) > 1:
                words = SID.sub("SID", paragraphs[1]).lower().split()
                second[" ".join(words[:2]).rstrip(",.:")] += 1
        top, count = second.most_common(1)[0] if second else ("", 0)
        stats.update(second_opening=top, second_opening_rate=count / len(rows))
    return stats


class Probe:
    """Reuse generate_sequence's payloads and validators, retaining the first answer only."""

    def __init__(self, client, url, db):
        self.client, self.url, self.db = client, url, db
        db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, text TEXT, error TEXT)")
        self.calls = 0
        self.hits = 0

    def request(self, messages):
        key = teacher.fingerprint([teacher.LUNA, self.url, messages])
        cached = self.db.execute("SELECT text, error FROM replies WHERE key=?", (key,)).fetchone()
        if cached:
            self.hits += 1
            return cached
        self.calls += 1
        reply = self.client.chat.completions.create(model=teacher.LUNA, messages=messages)
        try:
            text, error = teacher.reply_text(reply), None
        except ValueError as exc:
            text = (reply.choices[0].message.content or "") if reply.choices else ""
            error = str(exc)
        with self.db:
            self.db.execute("INSERT INTO replies VALUES (?, ?, ?)", (key, text, error))
        return text, error

    def generate(self, prompt, data, parse, *, step, retry_hint):
        field = P3 if step == "sequence_reasoning" else P4
        if not prompt:
            return self.previous if field == P3 else None
        if field == P4 and P3 in self.errors:
            self.errors[P4] = "skipped: invalid prompt 3 reply"
            return None
        text, error = self.request(teacher.teacher_messages(prompt, data))
        if not error:
            try:
                return parse(text)
            except ValueError as exc:
                error = str(exc)
        self.errors[field] = error
        return text

    def run(self, pair, prompts, indices, items):
        self.errors = {}
        self.previous = pair["outputs"].get("luna", {}).get(P3)
        row = teacher.generate_sequence(self, prompts, indices, items, pair["input"])
        pair["errors"] = self.errors
        pair["outputs"]["candidate"] = {
            field: row[field] for field, prompt in zip((P3, P4), prompts[2:])
            if prompt and row[field] is not None
        }


def report(pairs, tok, baselines, prompts, think_limit):
    for pair in pairs:
        row = pair["input"]
        pair["bucket"] = bucket(len(ast.literal_eval(row["history_item_sid"])))
        pair["metrics"] = {
            label: {f: metrics(f, fields[f], row | fields, tok, think_limit) for f in (P3, P4) if f in fields}
            for label, fields in pair["outputs"].items()
        }

    summary = {}
    for field, prompt in zip((P3, P4), prompts[2:]):
        labels = list(baselines)
        matched = pairs
        failures = 0
        if prompt:
            labels.append("candidate")
            failures = sum(field in p["errors"] for p in pairs)
            # Include rejected nonempty answers so prefix and invalid SID rates remain observable.
            matched = [p for p in pairs if p["outputs"]["candidate"].get(field)]
            print(f"{field}: 首次校验通过 {len(pairs)-failures}/{len(pairs)}，统计全部非空首答（含缓存）")
        summary[field] = {"failed_or_skipped": failures, "matched": len(matched)}
        if not matched:
            continue
        for name in ("all", *BUCKETS):
            group = [p for p in matched if name == "all" or p["bucket"] == name]
            if group:
                summary[field][name] = {k: summarize(group, field, k) for k in labels}
        print(f"\n{field}  n={len(matched)}")
        for k, v in summary[field]["all"].items():
            print(f"{k:10} {v['tokens']:6.1f} tokens  多段 {v['multi_paragraph']:.1%}  "
                  f"无 SID {v['no_sid']:.1%}  历史覆盖 {v['history_coverage']:.1%}")
            if field == P3:
                print(f"           末句有 SID {v['sid_in_last']:.1%}  仅末句有 SID {v['sids_only_in_last']:.1%}  "
                      f"I see {v['i_see']:.1%}")
                print(f"           含思考标签超过 {think_limit} tokens {v['over_think_budget']:.1%}  "
                      f"第二段最常见前两词 {v['second_opening']!r} {v['second_opening_rate']:.1%}")
            else:
                print(f"           历史顺序完整 {v['ordered_history']:.1%}  "
                      f"完整历史后出现目标 {v['target_after_history']:.1%}  "
                      f"正文再次引用历史 {v['history_reused']:.1%}  目标 SID 收尾 {v['target_at_end']:.1%}")
            print(f"           命中历史完整标题（至少 6 字符） {v['history_title_match']:.1%}")
            print(f"           SID 格式异常 {v['malformed_sid']:.1%}  范围外 SID {v['unexpected_sid']:.1%}")
            print(f"           最常见前三词 {v['top_opening']!r} {v['top_opening_rate']:.1%}")
    return summary


def main(argv=None):
    cfg = load_config("sidreasoner")
    data = cfg["data"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=data["categories"], default="games")
    parser.add_argument("--samples", type=int, default=20, help="样本总数，按历史长度分层")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt3", type=Path, help="推理 system prompt 纯文本文件")
    parser.add_argument("--prompt4", type=Path, help="叙述 system prompt 纯文本文件，单测时复用旧 Luna 推理")
    parser.add_argument("--generate", action="store_true", help="允许调用付费 API，每条每个选定 prompt 最多一次")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/sidreasoner_teacher_probe"))
    args = parser.parse_args(argv)
    if args.samples <= 0:
        parser.error("--samples 必须大于 0")
    if args.generate != bool(args.prompt3 or args.prompt4):
        parser.error("测试候选版本需要 --generate 和至少一个 --prompt3 / --prompt4；离线基线请省略这三项")
    prompts = [None, None]
    for path in (args.prompt3, args.prompt4):
        text = path.read_text(encoding="utf-8").strip() if path else None
        if path and not text:
            parser.error(f"{path} 为空")
        prompts.append(text)

    category = data["categories"][args.dataset]
    root = Path(data["root"])
    index = root / "index" / f"{category}.index.json"
    indices = teacher.read_json(index)
    train = root / "train" / f"{category}_5_2016-10-2018-11.csv"
    paths = {"official": teacher.teacher_data_paths(index, "official")[1]}
    luna = teacher.teacher_data_paths(index, teacher.LUNA, indices)[1]
    if luna.is_file():
        paths["luna"] = luna
    elif args.prompt4 and not args.prompt3:
        parser.error(f"单测 Prompt 4 需要 {luna}")
    else:
        print(f"未找到 {luna}，仅使用官方基线")
    selected = sample_rows(train, args.samples, args.seed)
    pairs = paired_rows(train, paths, selected, indices)
    if any("item_sid" in p["outputs"]["official"] for p in pairs):
        print("官方 SID 编码与当前索引不同，已按商品 ID 配对，使用各自编码评分")
    tok, tokenizer_path = load_tokenizer(cfg, category, indices, args.tokenizer, pairs)
    url = os.environ.get("SIDREASONER_TEACHER_BASE_URL", teacher.DEFAULT_BASE_URL).strip()
    out = args.output / args.dataset
    manifest = dict(model=teacher.LUNA, seed=args.seed, rows=selected, tokenizer=tokenizer_path,
                    prompt3=prompts[2], prompt4=prompts[3], index=teacher.fingerprint(indices),
                    baselines={k: str(v) for k, v in paths.items()})
    run = out / teacher.fingerprint([manifest, url])[:12]
    run.mkdir(parents=True, exist_ok=True)
    if args.generate:
        if not url:
            parser.error("SIDREASONER_TEACHER_BASE_URL 为空")
        items = teacher.read_json(index.with_name(f"{category}.item.json"))
        limit = args.samples * (bool(args.prompt3) + bool(args.prompt4))
        print(f"本次最多 {limit} 次 API 请求，无自动重试。", flush=True)
        with (
            teacher.teacher_client(url, teacher.teacher_api_key(), max_retries=0) as client,
            closing(sqlite3.connect(out / "probe.sqlite3")) as db,
        ):
            probe = Probe(client, url, db)
            for i, pair in enumerate(pairs, 1):
                probe.run(pair, prompts, indices, items)
                print(f"[{i}/{len(pairs)}] API {probe.calls}  缓存 {probe.hits}  {pair['errors'] or 'OK'}", flush=True)
            manifest.update(api_calls=probe.calls, cache_hits=probe.hits)
    manifest["think_limit"] = cfg.get("evaluation", {}).get("think_max_new_tokens", 256)
    summary = report(pairs, tok, paths, prompts, manifest["think_limit"])
    with (run / "samples.jsonl").open("w", encoding="utf-8") as f:
        for pair in pairs:
            print(json.dumps(pair, ensure_ascii=False), file=f)
    (run / "summary.json").write_text(json.dumps(
        {"run": manifest, "metrics": summary}, ensure_ascii=False, indent=2,
    ) + "\n", encoding="utf-8")
    print(f"报告和配对原文保存在 {run}")
    if any(p.get("errors") for p in pairs):
        raise SystemExit("部分首答未通过校验，详情见 samples.jsonl")


if __name__ == "__main__":
    main()
