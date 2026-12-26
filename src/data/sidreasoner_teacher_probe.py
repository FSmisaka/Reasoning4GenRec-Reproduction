"""配对比较官方、旧 Luna 和候选语料。商品用 Prompt 1/2，用户序列用 Prompt 3/4。默认离线。"""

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

P1 = "llm_enhanced"
P2 = "llm_stage2"
P3 = "reasoning_path"
P4 = "integrated_narrative"
FIELDS = (P1, P2, P3, P4)
STEP_FIELDS = {
    "item_analysis": P1, "item_narrative": P2,
    "sequence_reasoning": P3, "sequence_narrative": P4,
}
SID = teacher.SID
BUCKETS = ("1", "2-3", "4-6", "7+")
SECOND_PERSON = re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.I)
FIRST_PERSON = re.compile(r"\b(?:I|me|my|mine|myself|we|us|our|ours|ourselves)\b", re.I)
USER_REFERENCE = re.compile(r"\b(?:(?:the|this) user|they|them|their|theirs|themselves)\b", re.I)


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


def paired_items(items, paths, selected, indices):
    pairs = []
    for key in selected:
        sid = "".join(indices[key])
        if not SID.fullmatch(sid):
            raise ValueError(f"商品 {key} 的 SID 索引异常")
        pairs.append({"input": {**items[key], "item_id": key, "item_sid": sid}, "outputs": {}})
    for label, path in paths.items():
        enriched = teacher.read_json(path)
        for pair in pairs:
            row = pair["input"]
            key = row["item_id"]
            if key not in enriched or enriched[key].get("title") != row["title"]:
                raise ValueError(f"{path} 商品 {key} 缺失或标题不一致")
            item = enriched[key]
            sid = "".join(item.get("index") or "")
            if not SID.fullmatch(sid) or (label != "official" and sid != row["item_sid"]):
                raise ValueError(f"{path} 商品 {key} 的 SID 与索引不一致")
            pair["outputs"][label] = {P1: item.get(P1), P2: item.get(P2)}
            if sid != row["item_sid"]:
                pair["outputs"][label]["item_sid"] = sid
    return pairs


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


def prose(value):
    """只统计 JSON 值中的文字，避免把字段名计入人称、长度和开头。"""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return "\n".join(map(prose, value)).strip()
    return value.strip() if isinstance(value, str) else ""


def sentences(text):
    return re.split(r"(?<=[.!?])\s+", text.strip()) if text.strip() else []


def analysis_metrics(value):
    data = value if isinstance(value, dict) else {}
    result = {}
    for key in teacher.ANALYSIS_KEYS:
        result[f"{key}_second_person"] = bool(SECOND_PERSON.search(prose(data.get(key))))
    result["complete"] = all(prose(data.get(k)) for k in teacher.ANALYSIS_KEYS)
    result["description_length_ok"] = 2 <= len(sentences(prose(data.get("detailed_description")))) <= 3
    for key, low, high in (("use_cases", 2, 3), ("key_features", 3, 5), ("related_keywords", 5, 8)):
        entries = data.get(key)
        result[f"{key}_count_ok"] = (
            isinstance(entries, list) and low <= len(entries) <= high and all(map(prose, entries))
        )
    return result


def metrics(field, value, row, tok, think_limit=256):
    text = prose(value)
    result = {
        "tokens": len(tok.encode(text, add_special_tokens=False).ids),
        "second_person": bool(SECOND_PERSON.search(text)),
        "first_person": bool(FIRST_PERSON.search(text)),
        "user_reference": bool(USER_REFERENCE.search(text)),
    }
    if field == P1:
        return result | analysis_metrics(value)
    parts = sentences(text)
    last_sentence = parts[-1] if parts else ""
    target = row["item_sid"]
    ids = SID.findall(text)
    result.update(
        multi_paragraph=bool(re.search(r"\n\s*\n", text)),
        no_sid=not ids,
        malformed_sid=bool(re.search(r"<[abc]_", SID.sub("", text))),
        second_person_last=bool(SECOND_PERSON.search(last_sentence)),
    )
    if field == P2:
        title = row["title"].strip()
        result.update(
            sentences=len(parts),
            at_least_10_sentences=len(parts) >= 10,
            item_sid_present=target in ids,
            item_sid_count=ids.count(target),
            unexpected_sid=bool(set(ids) - {target}),
            title_match=len(title) >= 6 and title.casefold() in text.casefold(),
        )
        return result
    history = ast.literal_eval(row["history_item_sid"])
    allowed = set(history)
    result.update(
        history_coverage=len(allowed.intersection(ids)) / len(allowed),
        history_opening=bool(re.match(r"(?:the|your|this) history\b", text, re.I)),
        rather_than=bool(re.search(r"\brather\s+than\b", text, re.I)),
        history_title_match=any(
            len(title.strip()) >= 6 and title.strip().casefold() in text.casefold()
            for title in ast.literal_eval(row.get("history_item_title", "[]"))
        ),
    )
    if field == P3:
        last = SID.findall(last_sentence)
        result.update(
            prose_words=len(SID.sub(" ", text).split()),
            may_appeal=bool(re.search(r"\bmay\s+appeal\b", text, re.I)),
            i_see_anywhere=bool(re.search(r"\bi\s+see\b", text, re.I)),
            the_opening=bool(re.match(r"the\b", text, re.I)),
            history_sid_in_first=bool(parts and allowed.intersection(SID.findall(parts[0]))),
            you_might_last=bool(re.match(r"you might\b", last_sentence, re.I)),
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
            target_final_sid=prefix and len(ids) > len(history) and ids[-1] == target,
            target_at_end=text.rstrip(".!? ").endswith(target),
            history_reused=prefix and bool((set(history) - {target}).intersection(ids[len(history):])),
        )
    result["unexpected_sid"] = bool(set(ids) - allowed)
    return result


def summarize(pairs, field, label):
    rows = [p["metrics"][label][field] for p in pairs]
    texts = [prose(p["outputs"][label][field]) for p in pairs]
    openings = Counter(" ".join(SID.sub("SID", s).lower().split()[:3]) for s in texts)
    top, count = openings.most_common(1)[0]
    stats = {
        "n": len(rows),
        **{k: mean(row[k] for row in rows) for k in rows[0]},
        "top_opening": top, "top_opening_rate": count / len(rows),
    }
    if field in (P3, P4):
        endings = Counter(
            " ".join(SID.sub("SID", sentences(text)[-1]).lower().split()[:2]) for text in texts if text
        )
        top, count = endings.most_common(1)[0] if endings else ("", 0)
        stats.update(last_opening=top, last_opening_rate=count / len(rows))
    if field == P3:
        second = Counter()
        phrases = Counter()
        for text in texts:
            # Count each phrase once per note, without joining across SIDs or sentences.
            note_phrases = set()
            for fragment in re.split(r"[.!?\n]", SID.sub(".", text)):
                words = re.findall(r"[a-z]+(?:['’][a-z]+)*", fragment.lower())
                note_phrases.update(" ".join(words[i:i+4]) for i in range(len(words) - 3))
            phrases.update(sorted(note_phrases))
            paragraphs = re.split(r"\n\s*\n", text.strip())
            if len(paragraphs) > 1:
                words = SID.sub("SID", paragraphs[1]).lower().split()
                second[" ".join(words[:2]).rstrip(",.:")] += 1
        top, count = second.most_common(1)[0] if second else ("", 0)
        stats.update(second_opening=top, second_opening_rate=count / len(rows))
        top, count = phrases.most_common(1)[0] if phrases else ("", 0)
        stats.update(top_fourgram=top, top_fourgram_rate=count / len(rows))
    return stats


class Probe:
    """Reuse the production payloads and validators, retaining the first answer only."""

    def __init__(self, client, url, db, model=teacher.LUNA):
        self.client, self.url, self.db = client, url, db
        self.model = model
        db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, text TEXT, error TEXT)")
        self.calls = 0
        self.hits = 0

    def request(self, messages):
        key = teacher.fingerprint([self.model, self.url, messages])
        cached = self.db.execute("SELECT text, error FROM replies WHERE key=?", (key,)).fetchone()
        if cached:
            self.hits += 1
            return cached
        self.calls += 1
        reply = self.client.chat.completions.create(model=self.model, messages=messages)
        try:
            text, error = teacher.reply_text(reply), None
        except ValueError as exc:
            text = (reply.choices[0].message.content or "") if reply.choices else ""
            error = str(exc)
        with self.db:
            self.db.execute("INSERT INTO replies VALUES (?, ?, ?)", (key, text, error))
        return text, error

    def generate(self, prompt, data, parse, *, step, retry_hint):
        field = STEP_FIELDS[step]
        if field not in self.selected:
            return self.previous if field == self.first else None
        if self.first in self.errors:
            self.errors[field] = f"skipped: invalid {self.first} reply"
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
        self.selected = [f for f, prompt in zip(FIELDS, prompts, strict=True) if prompt]
        source = pair["input"]
        self.first = P3 if "history_item_sid" in source else P1
        self.previous = pair["outputs"].get("luna", {}).get(self.first)
        if self.first == P1:
            key = source["item_id"]
            # generate_item formats both prompt strings before invoking generate.
            row = teacher.generate_item(self, [p or "" for p in prompts], indices[key], items[key])
        else:
            row = teacher.generate_sequence(self, prompts, indices, items, source)
        pair["errors"] = self.errors
        pair["outputs"]["candidate"] = {f: row[f] for f in self.selected if row[f] is not None}


def print_stats(field, label, v, think_limit):
    print(f"{label:10} {v['tokens']:6.1f} tokens  第二人称 {v['second_person']:.1%}  "
          f"第一人称 {v['first_person']:.1%}  the/this user 或 they 等 {v['user_reference']:.1%}")
    if field == P1:
        print(f"           五字段齐全 {v['complete']:.1%}  描述约 2–3 句 {v['description_length_ok']:.1%}  "
              f"用途 2–3 条 {v['use_cases_count_ok']:.1%}  特征 3–5 条 {v['key_features_count_ok']:.1%}  "
              f"关键词 5–8 条 {v['related_keywords_count_ok']:.1%}")
        print("           各字段第二人称  " + "  ".join(
            f"{key} {v[key + '_second_person']:.1%}" for key in teacher.ANALYSIS_KEYS
        ))
    else:
        print(f"           末句第二人称 {v['second_person_last']:.1%}  多段 {v['multi_paragraph']:.1%}  "
              f"无 SID {v['no_sid']:.1%}  SID 格式异常 {v['malformed_sid']:.1%}  范围外 SID {v['unexpected_sid']:.1%}")
    if field == P2:
        print(f"           平均约 {v['sentences']:.1f} 句  至少 10 句 {v['at_least_10_sentences']:.1%}  "
              f"商品 SID 命中 {v['item_sid_present']:.1%}  平均引用 {v['item_sid_count']:.1f} 次  "
              f"命中完整标题（至少 6 字符） {v['title_match']:.1%}")
    if field in (P3, P4):
        print(f"           历史覆盖 {v['history_coverage']:.1%}  命中历史完整标题（至少 6 字符） {v['history_title_match']:.1%}")
        print(f"           The/This/Your history 开头 {v['history_opening']:.1%}  rather than {v['rather_than']:.1%}  "
              f"末句最常见前两词 {v['last_opening']!r} {v['last_opening_rate']:.1%}")
    if field == P3:
        print(f"           正文约 {v['prose_words']:.1f} 词  The 开头 {v['the_opening']:.1%}  "
              f"全文 I see {v['i_see_anywhere']:.1%}  may appeal {v['may_appeal']:.1%}  "
              f"最常见连续四词 {v['top_fourgram']!r} {v['top_fourgram_rate']:.1%}")
        print(f"           首句有历史 SID {v['history_sid_in_first']:.1%}  末句有 SID {v['sid_in_last']:.1%}  "
              f"仅末句有 SID {v['sids_only_in_last']:.1%}  I see 开头 {v['i_see']:.1%}  末句 You might {v['you_might_last']:.1%}")
        print(f"           含思考标签超过 {think_limit} tokens {v['over_think_budget']:.1%}  "
              f"第二段最常见前两词 {v['second_opening']!r} {v['second_opening_rate']:.1%}")
    elif field == P4:
        print(f"           历史顺序完整 {v['ordered_history']:.1%}  完整历史后出现目标 {v['target_after_history']:.1%}  "
              f"正文再次引用历史 {v['history_reused']:.1%}  最后一个 SID 为目标（完整历史后） {v['target_final_sid']:.1%}  "
              f"全文以目标 SID 收尾 {v['target_at_end']:.1%}")
    print(f"           最常见前三词 {v['top_opening']!r} {v['top_opening_rate']:.1%}")


def report(pairs, tok, baselines, prompts, think_limit):
    sequences = "history_item_sid" in pairs[0]["input"]
    fields = (P3, P4) if sequences else (P1, P2)
    for pair in pairs:
        row = pair["input"]
        if sequences:
            pair["bucket"] = bucket(len(ast.literal_eval(row["history_item_sid"])))
        pair["metrics"] = {
            label: {f: metrics(f, output[f], row | output, tok, think_limit) for f in fields if f in output}
            for label, output in pair["outputs"].items()
        }

    summary = {}
    for field in fields:
        labels = list(baselines)
        matched = pairs
        failures = 0
        if prompts[FIELDS.index(field)]:
            labels.append("candidate")
            failures = sum(field in p["errors"] for p in pairs)
            # Include rejected nonempty answers so prefix and invalid SID rates remain observable.
            matched = [p for p in pairs if p["outputs"]["candidate"].get(field)]
            print(f"{field}: 首次校验通过 {len(pairs)-failures}/{len(pairs)}，统计全部非空首答（含缓存）")
        summary[field] = {"failed_or_skipped": failures, "matched": len(matched)}
        if not matched:
            continue
        for name in (("all", *BUCKETS) if sequences else ("all",)):
            group = [p for p in matched if name == "all" or p["bucket"] == name]
            if group:
                summary[field][name] = {k: summarize(group, field, k) for k in labels}
        print(f"\n{field}  n={len(matched)}")
        for k, v in summary[field]["all"].items():
            print_stats(field, k, v, think_limit)
    return summary


def main(argv=None):
    cfg = load_config("sidreasoner")
    data = cfg["data"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=data["categories"], default="games")
    parser.add_argument("--model", default=teacher.LUNA, help="候选模型名，仅影响探针请求、缓存和报告，不改变对照语料")
    parser.add_argument("--corpus", choices=("items", "sequences"), help="默认 sequences，指定 Prompt 1/2 时默认 items")
    parser.add_argument("--samples", type=int, default=20, help="样本总数，商品随机抽样，序列按历史长度分层")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt1", type=Path, help="商品分析 system prompt 纯文本文件，自动追加 JSON 字段要求")
    parser.add_argument("--prompt2", type=Path, help="商品文案 system prompt 纯文本文件，单测时复用旧 Luna 商品分析")
    parser.add_argument("--prompt3", type=Path, help="推理 system prompt 纯文本文件")
    parser.add_argument("--prompt4", type=Path, help="叙述 system prompt 纯文本文件，单测时复用旧 Luna 推理")
    parser.add_argument("--generate", action="store_true", help="允许调用付费 API，每条每个选定 prompt 最多一次")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/sidreasoner_teacher_probe"))
    args = parser.parse_args(argv)
    args.model = args.model.strip()
    if not args.model:
        parser.error("--model 不能为空")
    if args.samples <= 0:
        parser.error("--samples 必须大于 0")
    prompt_paths = (args.prompt1, args.prompt2, args.prompt3, args.prompt4)
    corpus = args.corpus or ("items" if args.prompt1 or args.prompt2 else "sequences")
    is_items = corpus == "items"
    if any(prompt_paths[2:] if is_items else prompt_paths[:2]):
        parser.error("请分开运行两类探针：items 用 --prompt1/2，sequences 用 --prompt3/4")
    if args.generate != any(prompt_paths):
        parser.error("测试候选版本需要 --generate 和至少一个 prompt 文件；离线基线请省略这些参数")
    prompts = []
    for path in prompt_paths:
        text = path.read_text(encoding="utf-8").strip() if path else None
        if path and not text:
            parser.error(f"{path} 为空")
        prompts.append(text)

    category = data["categories"][args.dataset]
    root = Path(data["root"])
    index = root / "index" / f"{category}.index.json"
    indices = teacher.read_json(index)
    file_index = 0 if is_items else 1
    paths = {"official": teacher.teacher_data_paths(index, "official")[file_index]}
    luna = teacher.teacher_data_paths(index, teacher.LUNA, indices)[file_index]
    if luna.is_file():
        paths["luna"] = luna
    elif (args.prompt4 and not args.prompt3) or (args.prompt2 and not args.prompt1):
        parser.error(f"单测 Prompt {2 if is_items else 4} 需要 {luna}")
    else:
        print(f"未找到 {luna}，仅使用官方基线")
    if is_items or args.generate:
        items = teacher.read_json(index.with_name(f"{category}.item.json"))
    if is_items:
        if args.samples > len(items):
            parser.error(f"样本数超过商品数量 {len(items)}")
        keys = sorted(items)
        random.Random(args.seed).shuffle(keys)
        selected = keys[:args.samples]
        pairs = paired_items(items, paths, selected, indices)
        if args.prompt2 and not args.prompt1:
            for pair in pairs:
                try:
                    teacher.parse_analysis(json.dumps(pair["outputs"]["luna"][P1]))
                except ValueError:
                    parser.error(f"商品 {pair['input']['item_id']} 的旧 Luna 分析不完整，无法单测 Prompt 2")
    else:
        train = root / "train" / f"{category}_5_2016-10-2018-11.csv"
        selected = sample_rows(train, args.samples, args.seed)
        pairs = paired_rows(train, paths, selected, indices)
    if any("item_sid" in p["outputs"]["official"] for p in pairs):
        print("官方 SID 编码与当前索引不同，已按商品 ID 配对，使用各自编码评分")
    tok, tokenizer_path = load_tokenizer(cfg, category, indices, args.tokenizer, pairs)
    url = os.environ.get("SIDREASONER_TEACHER_BASE_URL", teacher.DEFAULT_BASE_URL).strip()
    out = args.output / args.dataset
    manifest = dict(model=args.model, seed=args.seed, rows=selected, tokenizer=tokenizer_path,
                    prompt3=prompts[2], prompt4=prompts[3], index=teacher.fingerprint(indices),
                    baselines={k: str(v) for k, v in paths.items()})
    if is_items:
        manifest.update(corpus=corpus, prompt1=prompts[0], prompt2=prompts[1])
    run = out / teacher.fingerprint([manifest, url])[:12]
    if args.generate:
        out.mkdir(parents=True, exist_ok=True)
        if not url:
            parser.error("SIDREASONER_TEACHER_BASE_URL 为空")
        limit = args.samples * sum(map(bool, prompts))
        print(f"候选模型 {args.model}，本次最多 {limit} 次 API 请求，无自动重试。", flush=True)
        with (
            teacher.teacher_client(url, teacher.teacher_api_key(), max_retries=0) as client,
            closing(sqlite3.connect(out / "probe.sqlite3")) as db,
        ):
            probe = Probe(client, url, db, args.model)
            for i, pair in enumerate(pairs, 1):
                probe.run(pair, prompts, indices, items)
                print(f"[{i}/{len(pairs)}] API {probe.calls}  缓存 {probe.hits}  {pair['errors'] or 'OK'}", flush=True)
            manifest.update(api_calls=probe.calls, cache_hits=probe.hits)
    manifest["think_limit"] = cfg.get("evaluation", {}).get("think_max_new_tokens", 256)
    summary = report(pairs, tok, paths, prompts, manifest["think_limit"])
    run.mkdir(parents=True, exist_ok=True)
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
