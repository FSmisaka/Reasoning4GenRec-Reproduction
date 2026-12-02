"""Compare niche-reward CoTs and neighbor summaries from Stage 3 think results."""

import argparse
import ast
import csv
from collections import defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from config import load_config
from src.analysis.diversity_analysis import strip_think_tags
from src.data.sidreasoner_user_embed import (
    build_configured_user_encoder, build_sid_to_item, history_sids_to_items,
)
from src.eval.result_routing import RESULT_ROOT, dataset_dir
from src.eval.sidreasoner_rollout_cache import atomic_output
from src.reward.interdiv.cot_utils import SUCCESS_MODES, is_recommendation_success, is_usable_cot
from src.reward.interdiv.neighbor import build_same_user_mask, topk_neighbors
from src.reward.interdiv.niche import NicheTextAnalyzer


@dataclass(frozen=True)
class EvalQuery:
    history: tuple[str, ...]
    target: str
    user_id: str

    @property
    def signature(self):
        return self.history, self.target


def read_test_queries(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            EvalQuery(tuple(sid.strip() for sid in ast.literal_eval(row["history_item_sid"])),
                      row["item_sid"].strip(), row["user_id"])
            for row in csv.DictReader(handle)
        ]


def align_records(path, records, test_queries):
    signatures = [
        (tuple(sid.strip() for sid in row["history_str"].split(",") if sid.strip()),
         row["output"].strip())
        for row in records
    ]
    # The evaluator writes the full test CSV in row order, including repeated signatures.
    if signatures == [query.signature for query in test_queries]:
        return list(range(len(records)))

    by_signature = defaultdict(list)
    for index, query in enumerate(test_queries):
        by_signature[query.signature].append(index)
    indices = []
    for pos, signature in enumerate(signatures):
        matches = by_signature.get(signature, [])
        if len(matches) != 1:
            raise ValueError(
                f"{path} 的第 {pos + 1} 条记录在测试 CSV 中匹配到 {len(matches)} 条 query。"
                "请使用与评测一致的 --test-csv。若历史和目标重复，请使用完整、有序的评测明细。"
            )
        indices.append(matches[0])
    if len(set(indices)) != len(indices):
        raise ValueError(f"{path} 为同一测试 query 保存了多条记录，请每份输入只使用一个评测 seed。")
    return indices


def collect_rollouts(sources, test_queries, text_analyzer, success_mode):
    rollouts = defaultdict(list)
    for source_index, path in enumerate(sources):
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        records = data.get("records") if isinstance(data, dict) else data
        if not isinstance(records, list) or not records:
            raise ValueError(f"{path} 没有逐条评测明细，请使用含 CoT 的贪心或单 seed 结果。")
        for row_index, row in enumerate(records):
            if not isinstance(row, dict) or not all(
                isinstance(row.get(key), str) for key in ("history_str", "output", "cot")
            ) or not isinstance(row.get("predict"), list):
                raise ValueError(
                    f"{path} 的第 {row_index + 1} 条记录需要 history_str、output、cot 和 predict。"
                )
        indices = align_records(path, records, test_queries)
        for row_index, (query_index, row) in enumerate(zip(indices, records, strict=True)):
            raw_cot = row["cot"]
            cot = strip_think_tags(raw_cot) or ""
            close_found = row.get("close_found")
            if close_found is not None and not isinstance(close_found, bool):
                raise ValueError(f"{path} 的第 {row_index + 1} 条记录 close_found 必须是布尔值。")
            # prompt_cot always ends with an added closing tag, so it cannot recover close_found.
            cot_ok = close_found and is_usable_cot(cot)
            prediction = row["predict"][0] if row["predict"] else ""
            if not isinstance(prediction, str):
                raise ValueError(f"{path} 的第 {row_index + 1} 条记录 predict[0] 必须是字符串。")
            success = is_recommendation_success(f"</think>\n{prediction}", row["output"], mode=success_mode)
            rollouts[query_index].append({
                "source_index": source_index,
                "row_index": row_index,
                "cot": raw_cot,
                "summary": text_analyzer.extract_summary(cot),
                "close_found": close_found,
                "cot_ok": cot_ok,
                "prediction": prediction,
                "success": success,
            })
    return rollouts


def comparison_records(query_indices, test_queries, rollouts, text_analyzer, neighbors, similarities):
    eligible = {
        index: [r for r in rollouts[index] if r["cot_ok"] and r["success"]]
        for index in query_indices
    }
    for pos, index in enumerate(query_indices):
        query = test_queries[index]
        refs = []
        for neighbor_pos, similarity in zip(neighbors[pos].tolist(), similarities[pos].tolist(), strict=True):
            if neighbor_pos < 0:
                continue
            neighbor_index = query_indices[neighbor_pos]
            if eligible[neighbor_index]:
                refs.append({
                    "query_index": neighbor_index,
                    "user_id": test_queries[neighbor_index].user_id,
                    "user_similarity": similarity,
                    "rollouts": eligible[neighbor_index],
                })
        for rollout in rollouts[index]:
            cot = strip_think_tags(rollout["cot"]) or ""
            niche, popular, mixed = text_analyzer.partition_sentences(cot)
            yield {
                "query_index": index,
                "user_id": query.user_id,
                "history_sids": query.history,
                "ground_truth": query.target,
                **rollout,
                "niche_sentences": sorted(niche),
                "popular_sentences": sorted(popular),
                "mixed_sentences": sorted(mixed),
                "neighbors": refs,
            }


def main(argv=None, cfg=None):
    cfg = cfg or load_config("sidreasoner")
    categories = cfg["data"]["categories"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="评测明细 JSON，可传多份同一 checkpoint 的单 seed 明细。")
    parser.add_argument("--dataset", choices=categories, help="默认取 DATASET 或结果路径中的数据集目录。")
    parser.add_argument("--test-csv", type=Path, help="评测用测试 CSV，默认取配置中该数据集的标准测试 CSV。")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), help="用户编码器设备，默认自动。")
    parser.add_argument("--out", type=Path, help="输出路径，默认镜像到 results/cot_inspection 下。")
    args = parser.parse_args(argv)

    first = args.results[0]
    first_absolute = Path(os.path.abspath(first))
    result_root = Path(RESULT_ROOT).absolute()
    if result_root in first_absolute.parents:
        relative_path = first_absolute.relative_to(result_root)
        dataset_folder = relative_path.parts[0]
    else:
        relative_path = None
        dataset_folder = first_absolute.parent.parent.name
    dataset = args.dataset or os.environ.get("DATASET") or next((
        name for name, category in categories.items()
        if dataset_dir(category) == dataset_folder
    ), None)
    if dataset not in categories:
        parser.error("无法确定数据集，请传 --dataset 或设置 DATASET。")
    category = categories[dataset]
    if relative_path is None:
        relative_path = Path(dataset_dir(category)) / first_absolute.parent.name / first.name
    out = args.out or Path("results/cot_inspection") / relative_path
    sources = {source.resolve() for source in args.results}
    if len(sources) != len(args.results) or out.resolve() in sources:
        parser.error("输入文件必须互不重复，且输出路径须与输入不同。")

    root = Path(cfg["data"]["root"])
    test_csv = args.test_csv or root / "test" / f"{category}_5_2016-10-2018-11.csv"
    iqd = cfg["rl"].get("inter_query_diversity", {})
    popularity = Path(iqd.get("niche_dict_path") or root / "niche" / category / "popularity.json")
    text_analyzer = NicheTextAnalyzer(popularity)
    index_path = root / "index" / f"{category}.index.json"
    if text_analyzer.sid_to_item != build_sid_to_item(index_path):
        raise ValueError(f"{popularity} 的 SID 映射与 {index_path} 不一致，请用当前 SID 集重建 niche 数据。")

    success_mode = iqd.get("success_mode", "full")
    if success_mode not in SUCCESS_MODES:
        raise ValueError(f"未知 success_mode: {success_mode!r}")
    test_queries = read_test_queries(test_csv)
    rollouts = collect_rollouts(args.results, test_queries, text_analyzer, success_mode)
    query_indices = sorted(rollouts)
    histories = [
        history_sids_to_items(test_queries[index].history, text_analyzer.sid_to_item, strict=True)
        for index in query_indices
    ]
    encoder_type = iqd.get("user_encoder_type", "sasrec")
    encoder = build_configured_user_encoder(encoder_type, category, iqd, device=args.device)
    batch_size = int(iqd.get("embed_batch_size", 256))
    embeddings = np.concatenate([
        encoder.encode_histories(histories[start:start + batch_size])
        for start in range(0, len(histories), batch_size)
    ])
    top_k = int(iqd.get("top_k_neighbors", 8))
    same_user_jaccard = float(iqd.get("same_user_jaccard", 0.8))
    exclude = build_same_user_mask(
        [frozenset(history) for history in histories], same_user_jaccard,
        user_ids=[test_queries[index].user_id for index in query_indices],
    )
    neighbors, similarities = topk_neighbors(torch.from_numpy(embeddings), top_k, exclude)

    meta = {
        "category": category,
        "sources": [str(path) for path in args.results],
        "test_csv": str(test_csv),
        "popularity": str(popularity),
        "user_encoder": encoder_type,
        "neighbor_scope": "queries_in_input_results",
        "top_k_neighbors": top_k,
        "same_user_jaccard": same_user_jaccard,
        "success_mode": success_mode,
        "success_prediction_field": "predict[0]",
        "n_queries": len(query_indices),
        "n_rollouts": sum(map(len, rollouts.values())),
        "n_rollouts_without_close_found": sum(
            r["close_found"] is None for group in rollouts.values() for r in group
        ),
    }
    if meta["n_rollouts_without_close_found"]:
        print(f"[cot-inspection] {meta['n_rollouts_without_close_found']} 条 rollout 缺少闭合诊断，未纳入邻居参考。",
              file=sys.stderr)
    records = comparison_records(query_indices, test_queries, rollouts, text_analyzer, neighbors, similarities)
    with atomic_output(out) as handle:
        handle.write('{"meta": ')
        json.dump(meta, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write(',\n"rollouts": [\n')
        for pos, record in enumerate(records):
            if pos:
                handle.write(",\n")
            json.dump(record, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n]}\n")
    print(f"[cot-inspection] {meta['n_rollouts']} 条 rollout -> {out}")
    return out


if __name__ == "__main__":
    main()
