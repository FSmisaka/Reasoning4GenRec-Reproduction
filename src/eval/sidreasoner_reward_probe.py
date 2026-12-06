"""Score a Stage 2 rollout cache and report group statistics and real CoT comparisons."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
import importlib.util
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean, pstdev

import numpy as np

from config import load_config
from src.data.sid_switch import sid_suffix
from src.data.sidreasoner_user_embed import default_embedding_path
from src.eval.sidreasoner_rollout_cache import CACHE_VERSION, atomic_output, default_cache_path
from src.reward.direct_recommendation_interdiv import _build_base_computer, build_diversity_addon
from src.reward.interdiv.cot_utils import extract_cot, is_recommendation_success, is_usable_cot
from src.reward.interdiv.judge_scoring import SCORE_KEYS
from src.reward.interdiv.llmjudge import split_block
from src.reward.interdiv.shaping import normalize_td, resolve_td_norm
from src.reward.sid_rewards.base import extract_sid_tokens
from src.train.common import resolve_category

DIVERSITY = {"ngram": "ngram_jaccard", "bleu": "bleu", "llmjudge": "llmjudge", "niche": "niche"}
CORRECTNESS = {
    "steprule": "steprule",
    "rollout-beam": "onerec_rollout_beam",
    "rollout-beam-div": "onereason_div_rollout_beam",
}
CASE_LIMIT = 100
JUDGE_RESPONSE_SAMPLE_LIMIT = 100


class JudgeResponseSampler:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.seen = 0
        self.samples = []
        self.submitted_count = 0
        self.fallback_count = 0
        self.dimension_counts = {
            dimension: dict.fromkeys(("submitted_count", "parsed_count", "fallback_count"), 0)
            for dimension in SCORE_KEYS
        }

    def add(self, pair, response_a, response_b, scores):
        self.seen += 1
        slot = len(self.samples)
        if slot == JUDGE_RESPONSE_SAMPLE_LIMIT:
            slot = self.rng.randrange(self.seen)
            if slot >= JUDGE_RESPONSE_SAMPLE_LIMIT:
                return

        sample = {
            "parsed": response_a.types is not None and response_b.types is not None,
            "scores": scores,
        }
        for side, block, response in zip(("a", "b"), pair, (response_a, response_b), strict=True):
            history, cot = split_block(block)
            sample[side] = {
                "history": history,
                "cot": cot,
                "raw_response": response.raw_response,
                "finish_reason": response.finish_reason,
                "completion_tokens": response.completion_tokens,
                "types": response.types,
            }
            if response.dimension_responses is not None:
                sample[side]["dimension_responses"] = {
                    dimension: {
                        "label": result.label,
                        "raw_response": result.raw_response,
                        "finish_reason": result.finish_reason,
                        "completion_tokens": result.completion_tokens,
                    }
                    for dimension, result in response.dimension_responses.items()
                }
        if slot == len(self.samples):
            self.samples.append(sample)
        else:
            self.samples[slot] = sample


def parse_overrides(values):
    overrides = {}
    for value in values:
        key, sep, raw = value.partition("=")
        if not key or not sep:
            raise ValueError(f"--reward-kwargs 需要 k=v: {value!r}")
        try:
            overrides[key] = json.loads(raw)
        except json.JSONDecodeError:
            overrides[key] = raw
    return overrides


def _probe_reward_overrides(args):
    overrides = parse_overrides(args.reward_kwargs)
    if args.diversity == "llmjudge":
        for setting, variable in (
            ("judge_base_url", "JUDGE_URL"),
            ("judge_model", "JUDGE_MODEL"),
            ("judge_concurrency", "JUDGE_CONCURRENCY"),
        ):
            if setting not in overrides and (value := os.environ.get(variable)):
                overrides[setting] = int(value) if setting == "judge_concurrency" else value
    return overrides


def _probe_judge_options(args, cfg, overrides, *, category, suffix):
    if args.diversity != "llmjudge":
        return None

    from src.reward.interdiv.judge_server import (
        DEFAULT_JUDGE_URL,
        STAGE1_JUDGE_MODEL,
        resolve_judge_model,
        stage1_judge_checkpoint,
    )

    judge_cfg = cfg["rl"].get("inter_query_diversity", {})
    model_path = args.judge_model_path
    model_name = overrides.get("judge_model")
    if args.judge_stage1:
        model_path = stage1_judge_checkpoint(cfg, category=category, suffix=suffix)
        model_name = model_name or STAGE1_JUDGE_MODEL

    autostart_default = "1" if model_path is not None else "0"
    if (
        os.environ.get("JUDGE_AUTOSTART", autostart_default) != "1"
        or "judge_base_url" in overrides
        or judge_cfg.get("judge_base_url", DEFAULT_JUDGE_URL) != DEFAULT_JUDGE_URL
    ):
        return None

    model_name, model_path = resolve_judge_model(
        cfg, model_name=model_name, model_path=model_path,
    )
    return {
        "profile": "probe",
        "model_name": model_name,
        "concurrency": overrides.get("judge_concurrency"),
        "model_path": str(model_path),
    }


def load_custom_reward(path, name, per_row, kwargs):
    spec = importlib.util.spec_from_file_location("_offline_reward_probe", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"无法加载 reward 入口: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, name)

    def score(rows):
        inputs = [
            {
                "data_source": row["data_source"],
                "solution_str": row["solution_str"],
                "ground_truth": row["ground_truth"],
                "extra_info": {**row["extra_info"], "history": row["history"]},
            }
            for row in rows
        ]
        raw = (
            [fn(**row, **kwargs) for row in inputs]
            if per_row else fn(
                data_sources=[row["data_source"] for row in inputs],
                solution_strs=[row["solution_str"] for row in inputs],
                ground_truths=[row["ground_truth"] for row in inputs],
                extra_infos=[row["extra_info"] for row in inputs],
                **kwargs,
            )
        )
        return [item if isinstance(item, dict) else {"score": item} for item in raw]

    return score


def normalize_custom_diversity(rows, results, mode, success_mode, sid_length):
    groups = defaultdict(list)
    prepared = []
    for i, (row, result) in enumerate(zip(rows, results, strict=True)):
        extra = row["extra_info"]
        groups[(extra["split"], extra["index"])].append(i)
        result = dict(result)
        if "cot_ok" not in result:
            result["cot_ok"] = is_usable_cot(extract_cot(row["solution_str"]))
        if "success" not in result:
            result["success"] = is_recommendation_success(
                row["solution_str"], row["ground_truth"], num_sid=sid_length, mode=success_mode,
            )
        prepared.append(result)

    values = normalize_td(
        [result["score"] for result in prepared], groups.values(),
        [result["success"] and result["cot_ok"] for result in prepared], mode,
    )
    for result, value in zip(prepared, values, strict=True):
        result["score"] = float(value)
    return prepared


def configure_reward(cfg, category, meta, args, *, overrides=None, judge_responses=None):
    if overrides is None:
        overrides = _probe_reward_overrides(args)
    if overrides.get("combine", "add") != "add":
        raise ValueError("离线探针的正确性与多样性 reward 使用加法合并（combine=add）。")

    rl = cfg["rl"]
    diversity_cfg = rl.get("inter_query_diversity", {})
    norm_source = overrides if {"norm", "td_norm"} & overrides.keys() else diversity_cfg
    norm = resolve_td_norm(norm_source.get("norm", norm_source.get("td_norm", "none")))
    base_kwargs = {
        **rl.get("reward_kwargs", {}), **overrides,
        "correctness_reward_type": CORRECTNESS[args.correctness],
        "num_sid_levels": meta["sid_length"],
    }
    computer, _ = _build_base_computer(base_kwargs)
    settings = {"correctness": base_kwargs}

    addon = None
    custom_score = None
    if args.diversity == "custom":
        custom_kwargs = {k: value for k, value in overrides.items() if k not in {"norm", "td_norm"}}
        custom_score = load_custom_reward(
            args.reward_entry, args.reward_name, args.per_row, custom_kwargs
        )
        success_mode = overrides.get("success_mode", diversity_cfg.get("success_mode", "full"))
        settings["diversity"] = {**custom_kwargs, "td_norm": norm, "success_mode": success_mode}
    else:
        kwargs = dict(diversity_cfg)
        kwargs["user_embedding_path"] = (
            kwargs.get("user_embedding_path")
            or default_embedding_path(category, kwargs.get("user_encoder_type", "sasrec"))
        )
        kwargs["model_path"] = meta["model"]
        kwargs.update(overrides)
        kwargs.pop("norm", None)
        kwargs["td_norm"] = norm
        kwargs["similarity"] = DIVERSITY[args.diversity]
        kwargs["combine"] = "add"
        if args.diversity == "ngram":
            kwargs["ngram_n"] = args.ngram_n or int(kwargs.get("ngram_n", 1))
        addon = build_diversity_addon(kwargs)
        if judge_responses is not None:
            addon.scorer.response_observer = judge_responses.add
        settings["diversity"] = kwargs

    def score(rows):
        base_rewards = [
            computer.compute(
                data_source=row["data_source"], solution_str=row["solution_str"],
                ground_truth=row["ground_truth"], extra_info=row["extra_info"],
            )
            for row in rows
        ]
        if custom_score is not None:
            results = custom_score(rows)
            if norm != "none":
                results = normalize_custom_diversity(
                    rows, results, norm, success_mode, meta["sid_length"],
                )
            combined = []
            for result, base in zip(results, base_rewards, strict=True):
                intrinsic = float(result["score"])
                combined.append({
                    **result, "base_reward": base, "intrinsic": intrinsic, "score": base + intrinsic,
                })
            return combined
        results = addon.compute_batch(rows, base_rewards, trainer_step=args.shaping_step, probe=True)
        if judge_responses is not None:
            judge_responses.submitted_count = addon.scorer.n_calls
            judge_responses.fallback_count = addon.scorer.n_fallback
            judge_responses.dimension_counts = addon.scorer.dimension_counts
        return results

    return score, settings


def flatten_batch(batch, rollout_n):
    rows, groups = [], []
    for query in batch["queries"]:
        if len(query["rollouts"]) != rollout_n:
            raise ValueError(f"缓存 query {query['extra_info']} 的 rollout 数与元数据不符。")
        start = len(rows)
        for j, rollout in enumerate(query["rollouts"]):
            rows.append({
                "data_source": query["data_source"],
                "solution_str": rollout["solution_str"],
                "ground_truth": query["ground_truth"],
                "history": query["history"],
                "rollout_index": j,
                "extra_info": {
                    **query["extra_info"], "beam_search_results": rollout["beam_search_results"],
                },
            })
        groups.append(range(start, len(rows)))
    return rows, groups


def target_rank(row, sid_length):
    target = extract_sid_tokens(row["ground_truth"])
    beams = row["extra_info"]["beam_search_results"]
    if len(target) != sid_length:
        raise ValueError(f"缓存里的目标 SID 无效: {row['ground_truth']!r}")
    for rank, beam in enumerate(beams, 1):
        if extract_sid_tokens(beam)[:sid_length] == target:
            return rank
    return math.inf


def eligible(result):
    return result.get("cot_ok") and result.get("success") and (result.get("n_refs") or 0) >= 1


def describe_rollout(row, result, rank):
    return {
        "query": {key: row["extra_info"][key] for key in ("split", "index")},
        "rollout_index": row["rollout_index"],
        "history": row["history"],
        "cot": extract_cot(row["solution_str"]),
        "cot_ok": bool(result.get("cot_ok")),
        "success": bool(result.get("success")),
        "n_refs": result.get("n_refs"),
        "td": result.get("td"),
        "td_used": result.get("td_used"),
        "intrinsic": result.get("intrinsic"),
        "base_reward": result.get("base_reward"),
        "reward": float(result["score"]),
        "target_rank": rank if math.isfinite(rank) else None,
    }


def describe_case(i, rows, results, ranks):
    case = describe_rollout(rows[i], results[i], ranks[i])
    case["references"] = []
    for detail in results[i].get("references", []):
        j = detail["row_index"]
        reference = describe_rollout(rows[j], results[j], ranks[j])
        reference["user_similarity"] = detail.get("user_similarity")
        reference["pair_td"] = detail.get("td")
        if "judge_similarity" in detail:
            reference["pair_judge_similarity"] = detail["judge_similarity"]
        case["references"].append(reference)
    return case


@dataclass
class RewardStats:
    means: list[float] = field(default_factory=list)
    stds: list[float] = field(default_factory=list)
    covered_queries: int = 0
    concordance: list[float] = field(default_factory=list)
    informative_pairs: int = 0

    def add_group(self, scores, group, candidates, control, ranks, *, has_coverage=True):
        values = [scores[i] for i in group]
        self.means.append(fmean(values))
        self.stds.append(pstdev(values))

        covered = False
        comparisons = []
        for i, j in combinations(candidates, 2):
            if control is not None and control[i] != control[j]:
                continue
            covered = True
            if ranks[i] != ranks[j]:
                comparisons.append(
                    0.5 if scores[i] == scores[j]
                    else float((scores[i] > scores[j]) == (ranks[i] < ranks[j]))
                )
        self.covered_queries += has_coverage and covered
        self.informative_pairs += len(comparisons)
        if comparisons:
            self.concordance.append(fmean(comparisons))

    def summary(self, coverage_available=True):
        n_queries = len(self.means)
        return {
            "within_group_mean": fmean(self.means),
            "within_group_std": fmean(self.stds),
            "zero_variance_rate": self.stds.count(0.0) / n_queries,
            "effective_comparison_coverage": {
                "rate": self.covered_queries / n_queries if coverage_available else None,
                "covered_queries": self.covered_queries,
            },
            "target_rank_concordance": {
                "rate": fmean(self.concordance) if self.concordance else None,
                "informative_queries": len(self.concordance),
                "informative_pairs": self.informative_pairs,
            },
        }


@dataclass
class NicheProbeStats:
    totals: Counter = field(default_factory=Counter)
    samples: Counter = field(default_factory=Counter)

    def add(self, metric, value):
        self.totals[metric] += value
        self.samples[metric] += 1

    def mean(self, metric):
        n = self.samples[metric]
        return self.totals[metric] / n if n else None

    def add_count_and_fraction(self, label, count, denominator):
        self.add(f"{label}_count", count)
        if denominator:
            self.add(f"{label}_fraction", count / denominator)

    def add_group(self, probe_rows):
        history_count = probe_rows[0]["history_niche_item_count"]
        self.add("history_niche_item_count", history_count)
        self.add("history_without_niche_query", history_count == 0)
        for row in probe_rows:
            cot = row["cot_counts"]
            if cot is None:
                continue
            self.add_count_and_fraction(
                "outside_history_niche_sid", cot["outside_history_niche_sid_count"],
                cot["niche_sid_count"],
            )
            self.add_count_and_fraction(
                "hallucinated_sid", cot["hallucinated_sid_count"], cot["complete_sid_count"],
            )
            sentence_counts = cot["sentence_counts"]
            self.add(
                "missing_niche_or_popular_sentence",
                sentence_counts["niche_only"] == 0 or sentence_counts["popular_only"] == 0,
            )
            valid_sentences = sum(sentence_counts.values())
            for label, count in sentence_counts.items():
                self.add_count_and_fraction(f"{label}_sentence", count, valid_sentences)

    def summary(self):
        return {
            "n_cots": self.samples["hallucinated_sid_count"],
            "d1": {
                "outside_history_niche_sid_count_mean": self.mean("outside_history_niche_sid_count"),
                "outside_history_niche_sid_fraction_mean": self.mean("outside_history_niche_sid_fraction"),
                "history_niche_item_count_mean": self.mean("history_niche_item_count"),
                "history_without_niche_query_fraction": self.mean("history_without_niche_query"),
                "hallucinated_sid_count_mean": self.mean("hallucinated_sid_count"),
                "hallucinated_sid_fraction_mean": self.mean("hallucinated_sid_fraction"),
                "cots_with_niche_sids": self.samples["outside_history_niche_sid_fraction"],
                "cots_with_complete_sids": self.samples["hallucinated_sid_fraction"],
            },
            "d2": {
                f"{label}_sentence_{metric}_mean": self.mean(f"{label}_sentence_{metric}")
                for label in ("niche_only", "popular_only", "mixed")
                for metric in ("count", "fraction")
            } | {
                "cots_with_valid_sid_sentences": self.samples["niche_only_sentence_fraction"],
                "cots_missing_niche_or_popular_sentence_fraction": self.mean(
                    "missing_niche_or_popular_sentence"
                ),
            },
        }


def analyze(batches, meta, score, reward, case_seed):
    counts = defaultdict(int)
    fields = {"diversity": "intrinsic", "correctness": "base_reward", "total": "score"}
    stats = {component: RewardStats() for component in fields}
    niche_stats = NicheProbeStats() if reward == "niche" else None
    eligible_means, eligible_stds, cases = [], [], []
    judge_rollouts = []
    judge_score_counts = {key: dict.fromkeys(range(4, -1, -1), 0) for key in SCORE_KEYS}
    rng = random.Random(case_seed)

    for batch in batches:
        rows, groups = flatten_batch(batch, meta["rollout_n"])
        results = score(rows)
        if len(results) != len(rows):
            raise ValueError("reward 返回的分数数量与 rollout 数量不一致。")
        for result in results:
            n_refs = result.get("n_refs")
            if n_refs is not None:
                counts["rollouts_with_reference_diagnostics"] += 1
                counts["rollouts_with_reference"] += n_refs >= 1
        # The training reward manager stores scores as float32 before GRPO.
        reward_values = {}
        for component, key in fields.items():
            values = np.asarray([result[key] for result in results], dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"{component} reward 必须是有限数值。")
            reward_values[component] = values.tolist()
        ranks = [target_rank(row, meta["sid_length"]) for row in rows]

        for group in groups:
            counts["queries"] += 1
            if niche_stats is not None:
                niche_stats.add_group([results[i]["niche_probe"] for i in group])
            has_reference_diagnostics = any(results[i].get("n_refs") is not None for i in group)
            counts["queries_with_diagnostics"] += has_reference_diagnostics
            valid = [i for i in group if eligible(results[i])]
            counts["queries_with_eligible_reference"] += bool(valid)
            diversity = reward_values["diversity"]
            correctness = reward_values["correctness"]
            stats["diversity"].add_group(
                diversity, group, valid if has_reference_diagnostics else group,
                correctness, ranks, has_coverage=has_reference_diagnostics,
            )
            stats["correctness"].add_group(correctness, group, group, diversity, ranks)
            stats["total"].add_group(reward_values["total"], group, group, None, ranks)

            if reward == "ngram" and valid:
                eligible_scores = [diversity[i] for i in valid]
                eligible_means.append(fmean(eligible_scores))
                eligible_stds.append(pstdev(eligible_scores))

            case_candidates = valid
            if reward == "llmjudge":
                case_candidates = []
                for i in group:
                    similarities = []
                    for detail in results[i]["references"]:
                        if "judge_scores" not in detail:
                            continue
                        counts["judge_submitted_pairs"] += 1
                        scores = detail["judge_scores"]
                        if scores is None:
                            continue
                        counts["judge_parsed_pairs"] += 1
                        for dimension, value in scores.items():
                            judge_score_counts[dimension][value] += 1
                        similarities.append(detail["judge_similarity"])
                    if len(similarities) < 2:
                        continue
                    extra = rows[i]["extra_info"]
                    judge_rollouts.append({
                        "query": {"split": extra["split"], "index": extra["index"]},
                        "rollout_index": rows[i]["rollout_index"],
                        "n_valid_neighbors": len(similarities),
                        "mean": fmean(similarities),
                        "std": pstdev(similarities),
                    })
                    case_candidates.append(i)

            for i in case_candidates:
                details = results[i].get("references", [])
                if reward == "ngram":
                    counts["ngram_pairs"] += len(details)
                    counts["zero_overlap_pairs"] += sum(detail["td"] == 1.0 for detail in details)
                if not details:
                    continue
                counts["eligible_cases"] += 1
                # Reservoir sampling gives every eligible comparison the same chance of inclusion.
                if len(cases) < CASE_LIMIT:
                    cases.append(describe_case(i, rows, results, ranks))
                else:
                    slot = rng.randrange(counts["eligible_cases"])
                    if slot < CASE_LIMIT:
                        cases[slot] = describe_case(i, rows, results, ranks)

    if counts["queries"] != meta["n_queries"] or not counts["queries"]:
        raise ValueError("缓存里的 query 数与元数据不符，或缓存为空。")

    n_rollouts = counts["queries"] * meta["rollout_n"]
    summary = {
        "n_queries": counts["queries"],
        "n_rollouts": n_rollouts,
        "diversity": stats["diversity"].summary(bool(counts["queries_with_diagnostics"])),
        "correctness": stats["correctness"].summary(),
        "total": stats["total"].summary(),
    }
    summary["diversity"]["effective_comparison_coverage"].update({
        "queries_with_eligible_reference": counts["queries_with_eligible_reference"],
        "queries_with_diagnostics": counts["queries_with_diagnostics"],
    })
    with_reference = counts["rollouts_with_reference"]
    with_diagnostics = counts["rollouts_with_reference_diagnostics"]
    summary["diversity"]["rollout_reference_coverage"] = {
        "rate": with_reference / n_rollouts if with_diagnostics == n_rollouts else None,
        "rollouts_with_reference": with_reference,
        "rollouts_with_diagnostics": with_diagnostics,
    }
    specific = {}
    if niche_stats is not None:
        specific = niche_stats.summary()
    if reward == "ngram":
        total = counts["ngram_pairs"]
        specific["zero_overlap"] = {
            "rate": counts["zero_overlap_pairs"] / total if total else None,
            "zero_overlap_pairs": counts["zero_overlap_pairs"],
            "compared_pairs": total,
        }
        specific.update({
            "eligible_within_group_mean": fmean(eligible_means) if eligible_means else None,
            "eligible_within_group_std": fmean(eligible_stds) if eligible_stds else None,
            "eligible_queries": len(eligible_means),
        })
    if reward == "llmjudge":
        submitted = counts["judge_submitted_pairs"]
        parsed = counts["judge_parsed_pairs"]
        specific["score_distribution"] = {
            "submitted_pair_count": submitted,
            "parsed_pair_count": parsed,
            "fallback_pair_count": submitted - parsed,
            "counts": judge_score_counts,
        }
        specific["neighbor_similarity"] = {
            "eligible_rollout_count": len(judge_rollouts),
            "compared_pair_count": sum(row["n_valid_neighbors"] for row in judge_rollouts),
            "mean_of_rollout_means": fmean(row["mean"] for row in judge_rollouts)
            if judge_rollouts else None,
            "mean_of_rollout_stds": fmean(row["std"] for row in judge_rollouts)
            if judge_rollouts else None,
            "rollouts": judge_rollouts,
        }
    return {
        "summary": summary, "reward_specific": specific,
        "eligible_case_count": counts["eligible_cases"], "cases": cases,
    }


def main(argv=None, cfg=None, *, select_batches=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--diversity", choices=[*DIVERSITY, "custom"], required=True, help="多样性奖励。",
    )
    parser.add_argument(
        "--correctness", choices=CORRECTNESS, required=True, help="正确性奖励。",
    )
    parser.add_argument("--ngram-n", type=int)
    parser.add_argument("--shaping-step", type=int, default=0)
    parser.add_argument("--reward-entry", type=Path)
    parser.add_argument("--reward-name", default="rule_base_reward")
    parser.add_argument("--reward-kwargs", action="append", default=[])
    parser.add_argument("--per-row", action="store_true")
    parser.add_argument("--case-seed", type=int, default=0)
    local_judge_args = parser.add_mutually_exclusive_group()
    local_judge_args.add_argument("--judge-model-path", type=Path, help="本地自动启动的 Judge 模型目录。")
    local_judge_args.add_argument(
        "--judge-stage1", action="store_true", help="使用当前数据集和 SID 集对应的 Stage 1 SFT checkpoint 作为本地 Judge。",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.diversity == "custom" and not args.reward_entry:
        parser.error("--diversity custom 需要 --reward-entry。")
    if args.ngram_n is not None and (args.diversity != "ngram" or args.ngram_n < 1):
        parser.error("--ngram-n 仅用于 ngram，且必须是正整数。")
    if args.shaping_step < 0:
        parser.error("--shaping-step 必须非负。")

    cfg = cfg or load_config("sidreasoner")
    category = resolve_category(cfg["data"])
    suffix = sid_suffix(cfg["data"])
    cache = args.cache or default_cache_path(cfg, category)
    reward = args.diversity
    judge_responses = JudgeResponseSampler(args.case_seed) if reward == "llmjudge" else None
    sample_suffix = "_mini" if select_batches is not None else ""
    out = args.out or Path("results/reward_probe") / (
        f"{category}{suffix}_stage2_test_{args.correctness}_{reward}{sample_suffix}.json"
    )
    if (args.out is not None or reward != "ngram") and cache.resolve() == out.resolve():
        parser.error("--out 需要使用与 rollout 缓存不同的路径。")
    overrides = _probe_reward_overrides(args)
    judge_options = _probe_judge_options(args, cfg, overrides, category=category, suffix=suffix)
    if (args.judge_stage1 or args.judge_model_path is not None) and judge_options is None:
        flag = "--judge-stage1" if args.judge_stage1 else "--judge-model-path"
        parser.error(f"{flag} 需要 --diversity llmjudge 并启用本地 Judge 自动启动。")
    with cache.open(encoding="utf-8") as handle, ExitStack() as stack:
        generation = json.loads(handle.readline())["meta"]
        if (
            generation["cache_version"] != CACHE_VERSION
            or generation["category"] != category
            or generation["sid_suffix"] != suffix
        ):
            raise ValueError("缓存的版本、数据集或 SID 设置与当前探针不匹配。")
        batches = (json.loads(line) for line in handle)
        meta = generation
        sampling = None
        if select_batches is not None:
            batches, sampling = select_batches(batches, generation)
            meta = {**generation, "n_queries": sampling["n_queries"]}
        if judge_options is not None:
            from src.reward.interdiv.judge_server import local_judge

            base_url, concurrency = stack.enter_context(local_judge(**judge_options))
            overrides.update(
                judge_base_url=base_url,
                judge_concurrency=concurrency,
                judge_model=judge_options["model_name"],
            )
        score, settings = configure_reward(
            cfg, category, meta, args, overrides=overrides, judge_responses=judge_responses,
        )
        if judge_options is not None and (model_path := judge_options["model_path"]):
            settings["diversity"]["judge_model_path"] = str(Path(model_path).expanduser().resolve())
        if args.out is None and reward == "ngram":
            out = out.with_stem(f"{out.stem}_n{settings['diversity']['ngram_n']}")
            if cache.resolve() == out.resolve():
                parser.error("--out 需要使用与 rollout 缓存不同的路径。")
        report = analyze(batches, meta, score, reward, args.case_seed)
    if judge_responses is not None:
        report["reward_specific"].update({
            "classification_requests": {
                "submitted_count": judge_responses.submitted_count,
                "parsed_count": judge_responses.submitted_count - judge_responses.fallback_count,
                "fallback_count": judge_responses.fallback_count,
            },
            "classification_requests_by_dimension": judge_responses.dimension_counts,
            "judge_response_samples": judge_responses.samples,
        })
    with atomic_output(out) as handle:
        json.dump({
            "meta": {
                "cache": str(cache), "generation": generation, "reward": reward,
                **({"sampling": sampling} if sampling is not None else {}),
                "diversity": args.diversity,
                "correctness": args.correctness, "settings": settings,
                "shaping_step": args.shaping_step, "case_seed": args.case_seed,
                **({"custom": {
                    "entry": str(args.reward_entry), "name": args.reward_name,
                    "per_row": args.per_row,
                }} if args.diversity == "custom" else {}),
            },
            **report,
        }, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"[reward-probe] {out}")
    return out


if __name__ == "__main__":
    main()
