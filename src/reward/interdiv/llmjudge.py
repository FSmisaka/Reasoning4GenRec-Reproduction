"""LLM-as-a-Judge CoT 相似度 scorer(vLLM OpenAI 兼容接口, 异步批量)。

position 由 SID 匹配得出。Judge 只请求 relation / profile，同批复用分类。
Python 对配对标签查表计算 sim = mean(score) / 4，diversity = 1 - sim。

块(block)协议: judge 需要用户历史, 而 DiverBleu/NgramJaccard 的
``similarity(a, b)`` 只收文本。约定 a/b 为
``render_block(history_lines, cot)`` 渲染的块, 内部按 ``<<COT>>`` 行
切开历史与 CoT 再填模板。

使用独立 Judge 时的启动命令（Make 入口默认托管本机服务，见 README）：
    vllm serve ../Qwen3-8B --served-model-name Qwen3-8B --port 8000
"""

import asyncio
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from src.reward.interdiv.judge_scoring import FALLBACK_SCORE, SCORE_KEYS, TYPE_LABELS, score_type_pair

from .cot_utils import SID_TRIPLET_RE

BLOCK_SEP = "\n<<COT>>\n"
_TEMPLATE_FIELD = re.compile(r"\{\{(history|cot)\}\}")
_PROFILE_EVIDENCE_FIELDS = ("preferences", "integration_evidence")
_TYPE_OBJECT = re.compile(rf'\{{\s*"(?:{"|".join((*SCORE_KEYS, *_PROFILE_EVIDENCE_FIELDS))})"\s*:')


def render_block(history_lines: list, cot: str) -> str:
    return "\n".join(history_lines) + BLOCK_SEP + cot


def split_block(block: str) -> tuple:
    history, _, cot = block.partition(BLOCK_SEP)
    return history, cot


def judge_position(history: str, cot: str) -> str:
    """Classify where the CoT's exact SID matches occur in the ordered history."""
    history_sids = [
        match.group()
        for row in history.splitlines()
        if (match := SID_TRIPLET_RE.match(row))
    ]
    earlier_sids = set(history_sids)
    if len(earlier_sids) < 2:
        return "Unavailable"

    latest_sid = history_sids[-1]
    # A repeat of the final row's SID still counts as latest.
    earlier_sids.remove(latest_sid)
    cited = set(SID_TRIPLET_RE.findall(cot))
    cites_earlier = not earlier_sids.isdisjoint(cited)
    if latest_sid in cited:
        return "Both" if cites_earlier else "Latest only"
    return "Earlier only" if cites_earlier else "Unavailable"


def parse_type(text: str, dimension: str) -> str | None:
    """Read the requested dimension's label from the final classification object."""
    objects = list(_TYPE_OBJECT.finditer(text or ""))
    if not objects:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[objects[-1].start():])
    except json.JSONDecodeError:
        return None

    allowed_fields = {"profile", *_PROFILE_EVIDENCE_FIELDS} if dimension == "profile" else {dimension}
    if obj.keys() - allowed_fields:
        return None
    label = obj.get(dimension)
    return label if label in TYPE_LABELS[dimension] else None


@dataclass(frozen=True, slots=True)
class JudgeDimensionResponse:
    label: str | None
    raw_response: str | None = None
    finish_reason: str | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class JudgeClassification:
    types: dict[str, str] | None
    raw_response: str | None = None
    finish_reason: str | None = None
    completion_tokens: int | None = None
    dimension_responses: dict[str, JudgeDimensionResponse] | None = None


class HistoryLookup:
    """(split, index) -> ['<a_x><b_y><c_z> - title', ...], 源自原始 split CSV。

    CSV 与训练 parquet 行号一一一致(同 src/data/sidreasoner_user_embed.py
    的对齐口径), history_item_sid / history_item_title 列为 list 的 str repr。
    data_root 为 split 目录的上级(默认 data/raw/Amazon)。
    """

    def __init__(self, data_root: str, category: str):
        self.data_root = data_root
        self.category = category
        self._cache: dict = {}

    def _csv(self, split: str):
        import pandas as pd

        if split not in self._cache:
            path = os.path.join(
                self.data_root, split, f"{self.category}_5_2016-10-2018-11.csv"
            )
            self._cache[split] = pd.read_csv(
                path, usecols=["history_item_sid", "history_item_title"]
            )
        return self._cache[split]

    def lines(self, split: str, index: int) -> list:
        import ast

        row = self._csv(str(split)).iloc[int(index)]
        sids = ast.literal_eval(row["history_item_sid"])
        titles = ast.literal_eval(row["history_item_title"])
        return [f"{s} - {t}" for s, t in zip(sids, titles)]


class LLMJudge:
    """异步批量 CoT 相似度 judge。

    Args:
        base_url: OpenAI 兼容服务地址(vLLM serve)。
        model: served model 名。
        concurrency: 并发请求数上限。
        temperature / max_tokens: judge 解码参数（输出类型 JSON）。
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen3-8B",
        concurrency: int = 32,
        temperature: float = 0.0,
        max_tokens: int = 320,
    ):
        self.base_url = base_url
        self.model = model
        self.concurrency = int(concurrency)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.templates = {
            dim: Path(__file__).with_name(f"judge_prompt_{dim}.txt").read_text(encoding="utf-8")
            for dim in ("relation", "profile")
        }
        # CoT-level counters for comparison with earlier probe runs.
        self.n_calls = 0
        self.n_fallback = 0
        self.dimension_counts = {
            dim: {"submitted_count": 0, "parsed_count": 0, "fallback_count": 0}
            for dim in SCORE_KEYS
        }
        # 两端均解析成功的配对，与最近一次 judge_pairs 的输入对齐。
        self.last_parsed = []
        # 最近一次 similarities 使用的逐维分数，含训练回退分。
        self.last_scores = []
        # The probe can observe replies in input order, including failed parses.
        self.response_observer = None

    async def _classify_async(self, blocks: list[str]) -> list[JudgeClassification]:
        from openai import AsyncOpenAI, DefaultAsyncHttpxClient

        client_options = {}
        # Match the managed Judge's health check and connect directly to loopback.
        if urlsplit(self.base_url).hostname in {"localhost", "127.0.0.1", "::1"}:
            client_options["http_client"] = DefaultAsyncHttpxClient(trust_env=False)
        client = AsyncOpenAI(base_url=self.base_url, api_key="EMPTY", **client_options)
        sem = asyncio.Semaphore(self.concurrency)
        observe = self.response_observer

        async def classify_dimension(dimension: str, fields: dict[str, str]) -> JudgeDimensionResponse:
            async with sem:
                prompt = _TEMPLATE_FIELD.sub(lambda match: fields[match[1]], self.templates[dimension])
                r = await client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
            choice = r.choices[0]
            raw = choice.message.content
            label = parse_type(raw or "", dimension)
            counts = self.dimension_counts[dimension]
            counts["submitted_count"] += 1
            counts["parsed_count" if label is not None else "fallback_count"] += 1
            if observe is None:
                return JudgeDimensionResponse(label)
            return JudgeDimensionResponse(
                label, raw, getattr(choice, "finish_reason", None),
                getattr(getattr(r, "usage", None), "completion_tokens", None),
            )

        async def one(block: str) -> JudgeClassification:
            history, cot = split_block(block)
            position = judge_position(history, cot)
            fields = {"history": history, "cot": cot}
            responses = await asyncio.gather(*(classify_dimension(dim, fields) for dim in self.templates))
            by_dim = {"position": JudgeDimensionResponse(position, completion_tokens=0)}
            by_dim.update(zip(self.templates, responses, strict=True))
            labels = {dim: reply.label for dim, reply in by_dim.items() if reply.label is not None}
            types = labels if len(labels) == len(SCORE_KEYS) else None
            self.n_calls += 1
            if types is None:
                self.n_fallback += 1
            if observe is None:
                return JudgeClassification(types)
            # Preserve endpoint-level fields alongside each untouched reply.
            reasons = {reply.finish_reason for reply in responses}
            tokens = [reply.completion_tokens for reply in responses if reply.completion_tokens is not None]
            return JudgeClassification(
                types=types,
                raw_response=json.dumps({dim: reply.raw_response for dim, reply in by_dim.items()},
                                        ensure_ascii=False),
                finish_reason=reasons.pop() if len(reasons) == 1 else "mixed",
                completion_tokens=sum(tokens) if len(tokens) == len(responses) else None,
                dimension_responses=by_dim,
            )

        try:
            return await asyncio.gather(*(one(block) for block in blocks))
        finally:
            await client.close()

    def judge_pairs(self, pairs: list) -> list:
        """同批每条 (history, CoT) 在每个维度只分类一次，配对时查表。"""
        self.last_parsed = []
        pairs = list(pairs)
        if not pairs:
            return []

        blocks = list(dict.fromkeys(block for pair in pairs for block in pair))
        responses = asyncio.run(self._classify_async(blocks))
        by_block = dict(zip(blocks, responses, strict=True))
        scores_by_pair = {}
        results = []
        observe = self.response_observer
        for a, b in pairs:
            pair = (a, b)
            response_a, response_b = by_block[a], by_block[b]
            types_a, types_b = response_a.types, response_b.types
            parsed = types_a is not None and types_b is not None
            if pair not in scores_by_pair:
                if parsed:
                    scores_by_pair[pair] = {
                        dim: score_type_pair(dim, types_a[dim], types_b[dim])
                        for dim in SCORE_KEYS
                    }
                else:
                    scores_by_pair[pair] = dict.fromkeys(SCORE_KEYS, FALLBACK_SCORE)
            scores = scores_by_pair[pair]
            self.last_parsed.append(parsed)
            results.append(scores)
            if observe is not None:
                observe(pair, response_a, response_b, scores)
        return results

    def similarities(self, pairs: list) -> list:
        self.last_scores = self.judge_pairs(pairs)
        return [sum(s.values()) / (4.0 * len(SCORE_KEYS)) for s in self.last_scores]

    def similarity(self, a: str, b: str) -> float:
        return self.similarities([(a, b)])[0]

    def diversity(self, a: str, b: str) -> float:
        return 1.0 - self.similarity(a, b)

    def diversities(self, target: str, refs: list) -> list:
        """一条 rollout vs K 条 reference，复用 rollout 的分类。"""
        return [1.0 - s for s in self.similarities([(target, r) for r in refs])]
