"""跨 Query CoT 多样性奖励编排(In-batch Top-K 相似用户 + TD + DIVER 塑形)。

流程(对一次 reward 调用收到的整个 batch, B 个 query x G 个 rollout):
1. 按 (split, index) 把 rollout 分组到 query, 拒绝跨 query 混组;
2. 从离线缓存查每个 query 的用户向量与历史物品集合;
3. 排除自身与同用户(历史物品集合 Jaccard >= same_user_jaccard),
   余弦相似度 top-K 选出相似用户 N_K(q);
4. 每个邻居从其 G 个 rollout 中随机选一个"推荐成功"(SID 三级全匹配)
   的 CoT 作为 Reference, 无成功 rollout 的邻居不作为有效 Reference;
5. 对当前 query 的每个 rollout 独立计算
   d(o_{q,i}) = mean_{q' in valid} (1 - sim_BLEU(c_{q,i}, c~_{q'})),
   K_q = 0 时 d = 0;
6. DIVER 风格塑形:
   R' = R + lambda(t) * I * clip(gamma^T * d, 0, sigma),
   仅对 split == 'train' 的 batch 生效(验证集只算原始 reward)。

Hash 跳过用户表征、邻居检索和 reference 抽样，直接对所有跨 query
rollout 的哈希词频余弦相似度求均值，使用同一套奖励塑形。

lambda(t) 使用进程内的训练 batch 计数。指标日志优先使用 verl 当前训练步，
未传入训练步的直接调用使用进程内计数。
"""

import json
import os
import random
import time

import numpy as np

from .bleu import DiverBleu
from .cot_utils import extract_cot, is_usable_cot, recommendation_match
from .hash_diversity import compute_hash_diversity
from .llmjudge import HistoryLookup, LLMJudge, render_block
from .neighbor import build_same_user_mask, topk_neighbors
from .niche import NicheDiversityScorer
from .shaping import lambda_at, normalize_td, resolve_td_norm, shape_rewards
from .similarity import NgramJaccard
from .user_store import UserEmbeddingStore

#: niche 逐 rollout 诊断键的默认值。未评分 rollout(CoT 截断/过短)也必须
#: 带这些键: verl BatchRewardManager 按 key 把逐行 dict 聚合成等长数组,
#: batch 内缺键会导致 update_actor 前 check_consistency 断言失败
#: (key niche_c1 length 4079 != batch size 4096)。
_NICHE_DIAG_DEFAULTS = {
    "niche_c1": 0.0,
    "niche_c2": 0.0,
    "niche_c3": 0.0,
    "niche_c1_defined": 0,
    "niche_c2_defined": 0,
    "niche_c3_defined": 0,
    "niche_hist_count": 0,
    "niche_mentioned_count": 0,
}


class InterQueryDiversityAddon:
    """可插在任意逐行 base reward 之上的跨用户多样性奖励。"""

    def __init__(
        self,
        user_embedding_path: str | None = None,
        top_k_neighbors: int = 8,
        same_user_jaccard: float = 0.8,
        bleu_div_len: int = 1000,
        lambda_init: float = 0.2,
        lambda_final: float = 0.0,
        decay_steps: int = 300,
        gamma: float = 1.0,
        sigma: float = 0.5,
        model_path: str = None,
        metrics_path: str = None,
        log_every: int = 1,
        seed: int = 0,
        device: str = "cpu",
        success_mode: str = "full",
        reference_mode: str = "success",
        bleu_smoothing: str = "none",
        td_norm: str = "none",
        similarity: str = "bleu",
        ngram_n: int = 1,
        combine: str = "add",
        judge_base_url: str = "http://localhost:8000/v1",
        judge_model: str = "Qwen3-8B",
        judge_concurrency: int = 32,
        niche_dict_path: str = None,
        niche_lexstats_path: str = None,
        niche_sif_path: str = None,
        niche_summary_method: str = "sif",
        niche_embed_model: str = None,
        niche_embed_device: str = "cpu",
        niche_embed_batch_size: int = 64,
        niche_embed_num_threads: int = 8,
        niche_only_success: bool = True,
        niche_encoder=None,
        require_trainer_step: bool = False,
        niche_weights=(1.0, 1.0, 1.0),
        niche_summary_scope: str = "summary",
    ):
        """device 仅用于 BxB 邻居矩阵乘, 默认 cpu: reward 在 verl driver
        进程执行, 默认用 cuda 会在 colocated GPU 上建 context 挤占显存。

        success_mode: 条件塑形指示 I 的口径("full" 三级全匹配 /
            "prefix" 首层匹配 / "none" 不设正确性约束)。
        reference_mode: 邻居 Reference 的准入档位("full" 仅三级全匹配 /
            "prefix" 首层 code 匹配即可 / "none" 退回任一可解析 CoT,
            优先级 full > prefix > any)。低成功率阶段(如 Stage 2 起点)
            默认口径会让 intrinsic 恒 0, 可逐级放宽。
        bleu_smoothing: "none"(DIVER 官方) / "method1"(add-1 平滑,
            5-gram 不再几乎恒为 0, TD 有真实区分度)。
        td_norm: "none" / "group_rank" / "batch_rank" / "group_minmax" / "batch_minmax"。
            按 GRPO 组或按整个 batch 对 success 且 cot_ok 的 rollout 的原始 TD
            做秩或 min-max 归一化，再进行奖励塑形。"rank" 是 "group_rank" 的旧别名。
        similarity: 多样性度量。"bleu" = SymBLEU(DIVER 官方口径, 含
            bleu_smoothing 选项); "ngram_jaccard" = 1 - n-gram 集合
            Jaccard(|G_n(a)∩G_n(b)| / |G_n(a)∪G_n(b)|); "llmjudge" =
            LLM-as-a-Judge 语义相似度(见 llmjudge.py, 每条 CoT 用自己的
            用户历史分类); "hash" = 1 减跨 query 全量 rollout
            的哈希词频向量平均余弦相似度。
        ngram_n: ngram_jaccard 的 n(默认 1)。
        judge_base_url / judge_model / judge_concurrency: llmjudge 的
            OpenAI 兼容服务地址 / served model 名 / 并发上限。
        niche_*: similarity="niche" 的参数。三个路径缺省时按 user embedding
            缓存 meta 里的 data_dir 推导(<root>/niche/<Category>/);
            niche_summary_method: "sif"(默认) | "tfidf"; niche_encoder 供
            测试/探针注入句向量编码器(生产懒加载 BGE)。
            niche_embed_num_threads: CPU 句向量的 torch 线程数(Ray 会给
            driver 设 OMP_NUM_THREADS=1, 不覆盖会慢 ~10 倍; 0 = 不覆盖)。
            niche_only_success: 只对能拿到 intrinsic 的成功 rollout 计算
            c1/c2/c3(失败行的 intrinsic 本就为 0, 训练数学不变; 低成功率
            阶段可省 ~90% 的 BGE 计算)。
        combine: 正确性 x 多样性合并方式("add" 加法塑形 / "mul" 乘法:
            R' = R * (1 + intrinsic))。
        """
        self.similarity = str(similarity)
        if self.similarity != "hash" and not user_embedding_path:
            raise ValueError(
                "enable_inter_query_diversity=True 需要 user_embedding_path"
                "(先运行 make <dataset>-sidreasoner-user-embed 生成离线缓存)。"
            )
        self.store = (
            None if self.similarity == "hash" else UserEmbeddingStore(user_embedding_path)
        )
        self.top_k = int(top_k_neighbors)
        self.same_user_jaccard = float(same_user_jaccard)
        if self.similarity == "hash":
            self.scorer = None
        elif self.similarity == "bleu":
            self.scorer = DiverBleu(
                div_len=int(bleu_div_len), smoothing=bleu_smoothing
            )
        elif self.similarity == "ngram_jaccard":
            self.scorer = NgramJaccard(n=int(ngram_n), div_len=int(bleu_div_len))
        elif self.similarity == "llmjudge":
            self.scorer = LLMJudge(
                base_url=judge_base_url,
                model=judge_model,
                concurrency=int(judge_concurrency),
            )
            data_dir = self.store.meta.get("data_dir", "")
            data_root = os.path.dirname(os.path.dirname(data_dir))
            self.history = HistoryLookup(data_root, self.store.meta["category"])
        elif self.similarity == "niche":
            self.scorer = NicheDiversityScorer(
                niche_dict_path=niche_dict_path or self._default_niche_path(
                    "popularity.json"
                ),
                lexstats_path=niche_lexstats_path or self._default_niche_path(
                    "cot_lexstats.json"
                ),
                summary_method=niche_summary_method,
                niche_weights=niche_weights,
                niche_summary_scope=niche_summary_scope,
                sif_path=niche_sif_path or (
                    self._default_niche_path("sif_words.npz")
                    if str(niche_summary_method) == "sif"
                    else None
                ),
                encoder=niche_encoder,
                embed_model=niche_embed_model,
                embed_device=niche_embed_device,
                embed_batch_size=niche_embed_batch_size,
                embed_num_threads=niche_embed_num_threads,
            )
        else:
            raise ValueError(
                f"未知 similarity: {similarity!r}"
                "(bleu | ngram_jaccard | llmjudge | niche | hash)"
            )
        self.success_mode = str(success_mode)
        if self.success_mode not in ("full", "prefix", "none"):
            raise ValueError(
                f"未知 success_mode: {success_mode!r}(full | prefix | none)"
            )
        # 三档: full=邻居三级全匹配 / prefix=邻居首层匹配 / none=退回任一
        # 可解析 CoT(优先级 full > prefix > any); 兼容旧别名 success/any
        ref_alias = {"success": "full", "any": "none"}
        self.reference_mode = ref_alias.get(str(reference_mode), str(reference_mode))
        if self.reference_mode not in ("full", "prefix", "none"):
            raise ValueError(
                f"未知 reference_mode: {reference_mode!r}"
                "(full | prefix | none; 旧别名 success/any 亦兼容)"
            )
        self.td_norm = resolve_td_norm(td_norm)
        # niche: 只对能拿到 intrinsic 的成功 rollout 算 d(失败行 intrinsic
        # 恒 0, 训练数学不变; 低成功率阶段可省 ~90% 的 BGE 计算)
        self.niche_only_success = bool(niche_only_success)
        self.combine = str(combine)
        if self.combine not in ("add", "mul"):
            raise ValueError(f"未知 combine: {combine!r}(add | mul)")
        self.lambda_init = float(lambda_init)
        self.lambda_final = float(lambda_final)
        self.decay_steps = int(decay_steps)
        self.gamma = float(gamma)
        self.sigma = float(sigma)
        self.model_path = model_path
        self.device = device
        self.log_every = max(int(log_every), 1)
        self.rng = random.Random(seed)

        if metrics_path is None:
            if self.similarity == "hash":
                metrics_path = os.path.join("logs", "hash_interdiv_metrics.jsonl")
            else:
                metrics_path = os.path.join(
                    os.path.dirname(os.path.abspath(user_embedding_path)),
                    "interdiv_metrics.jsonl",
                )
        self.metrics_path = metrics_path
        self.require_trainer_step = require_trainer_step
        self._train_steps = 0
        self._tokenizer = None

    # ------------------------------------------------------------------ #

    def _tokenizer_token_count(self, text: str) -> int:
        """gamma < 1 时才需要; 从 Stage-2 checkpoint 懒加载 tokenizer。"""
        if self.gamma == 1.0:
            return 1
        if self._tokenizer is None:
            if not self.model_path:
                raise ValueError(
                    "gamma < 1 需要逐 rollout token 数, 请在 reward_kwargs 里"
                    "传 model_path(Stage-2 checkpoint)或保持 gamma=1.0。"
                )
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        return len(self._tokenizer(text, add_special_tokens=False)["input_ids"])

    @staticmethod
    def _query_key(extra_info: dict):
        if not isinstance(extra_info, dict):
            return None
        if "index" not in extra_info or "split" not in extra_info:
            return None
        return (str(extra_info["split"]), int(extra_info["index"]))

    def _default_niche_path(self, filename: str) -> str:
        """niche 离线产物默认路径: <data_root>/niche/<Category>/<filename>。

        依赖 user embedding 缓存 meta 的 data_dir/category; 旧缓存无 meta
        时报错, 要求显式传 niche_*_path。
        """
        data_dir = self.store.meta.get("data_dir", "")
        category = self.store.meta.get("category", "")
        if not data_dir or not category:
            raise ValueError(
                "niche_*_path 未显式给出且 user embedding 缓存 meta 缺 "
                "data_dir/category, 无法推导默认路径。请显式传 "
                "niche_dict_path / niche_lexstats_path / niche_sif_path, "
                "或重跑 make <dataset>-sidreasoner-user-embed 生成带 meta 的缓存。"
            )
        data_root = os.path.dirname(os.path.dirname(data_dir))
        return os.path.join(data_root, "niche", category, filename)

    # ------------------------------------------------------------------ #

    def compute_batch(
        self, rows: list, base_rewards: list, *, trainer_step: int | None = None,
        probe: bool = False,
    ) -> list:
        """对整个 batch 计算增广 reward。

        Args:
            rows: 每条 rollout 的 {data_source, solution_str, ground_truth,
                extra_info}(来自 verl BatchRewardManager)。
            base_rewards: 逐行原始推荐 reward(保持不变)。
            trainer_step: verl 当前训练步，用于日志横轴。
            probe: 允许评测 split，返回参考和逐对距离，用 trainer_step
                （默认 0）固定塑形权重，并跳过训练日志。

        Returns:
            长度 == len(rows) 的 list[dict]: {"score": 增广 reward,
            "base_reward", "success", "td", "intrinsic", ...}
        """
        n = len(rows)
        results = [
            {
                "score": float(base_rewards[i]),
                "base_reward": float(base_rewards[i]),
                "success": 0,
                "td": 0.0,
                "intrinsic": 0.0,
                "n_refs": 0,     # 该 query 实际可用的邻居 Reference 数 K_q
                "cot_ok": 0,     # 本 rollout 的 CoT 是否可解析(</think> 且 >=5 token)
            }
            for i in range(n)
        ]
        if n == 0:
            return results

        groups: dict = {}
        for i, row in enumerate(rows):
            key = self._query_key(row.get("extra_info"))
            if key is None:
                raise ValueError(
                    f"第 {i} 条 rollout 的 extra_info 缺少 split/index, 无法对齐"
                    " GRPO query 分组(parquet 需带 extra_info)。"
                )
            groups.setdefault(key, []).append(i)

        keys = list(groups)
        splits = {key[0] for key in keys}
        if probe:
            if len(splits) != 1:
                raise ValueError("离线 probe 的单个 batch 必须来自同一个 split。")
        elif splits != {"train"}:
            return results
        elif len(keys) < 2:
            if self.similarity == "hash":
                for result in results:
                    result["td"] = 1.0  # OneReason 无跨组对照时的原始分，跳过塑形
            return results

        if self.require_trainer_step and not probe and (
            type(trainer_step) is not int or trainer_step < 1
        ):
            raise RuntimeError(
                f"训练 reward 缺少有效的 trainer_step (收到 {trainer_step!r})。"
                "请将 scripts/sidreasoner/verl_reward_trainer_step.patch "
                "应用到当前训练使用的 VERL_HOME 后重启训练。"
            )

        t_start = time.time()
        batch_step = (trainer_step or 0) if probe else self._train_steps
        lam = lambda_at(batch_step, self.lambda_init, self.lambda_final, self.decay_steps)

        # ---- 逐 query: 匹配度 / 成功指示 / CoT ----
        cots: dict = {}
        for key in keys:
            for r in groups[key]:
                row = rows[r]
                parsed, plen = recommendation_match(
                    row["solution_str"], row["ground_truth"]
                )
                if self.success_mode == "none":
                    ok = parsed
                elif self.success_mode == "prefix":
                    ok = parsed and plen >= 1
                else:  # full
                    ok = parsed and plen >= 3
                results[r]["success"] = int(ok)
                results[r]["prefix_len"] = int(plen)
                cots[r] = extract_cot(row["solution_str"])
                results[r]["cot_ok"] = int(is_usable_cot(cots[r]))

        if self.similarity == "hash":
            td_values, reference_counts = compute_hash_diversity(
                [row["solution_str"] for row in rows], groups.values()
            )
            for result, count in zip(results, reference_counts, strict=True):
                result["n_refs"] = int(count)
            # Keep the existing CoT eligibility for shaping while recording
            # the raw hash score for every rollout.
            td_for_shaping = np.where(
                [result["cot_ok"] for result in results], td_values, 0.0
            )
            neighbor_sim_mean = 0.0
            valid_neighbors_mean = float(reference_counts.mean())
        else:
            td_values, neighbor_sim_mean, valid_neighbors_mean = self._neighbor_td(
                rows, results, groups, cots, probe
            )
            td_for_shaping = td_values

        train_rows = [r for key in keys for r in groups[key]]
        # 保留原始 TD 供诊断，塑形使用归一化后的值。
        td_used = normalize_td(
            td_for_shaping, groups.values(),
            [result["success"] and result["cot_ok"] for result in results], self.td_norm,
        )

        # ---- 塑形(只作用于本 batch 的 train 行) ----
        base_arr = np.array([base_rewards[r] for r in train_rows], dtype=np.float64)
        success_arr = np.array([results[r]["success"] for r in train_rows], dtype=bool)
        td_arr = td_used[train_rows]
        if self.gamma == 1.0:
            token_counts = None
        else:
            token_counts = [
                self._tokenizer_token_count(rows[r]["solution_str"]) for r in train_rows
            ]
        intrinsic, augmented = shape_rewards(
            base_arr,
            success_arr,
            td_arr,
            token_counts=token_counts,
            gamma=self.gamma,
            sigma=self.sigma,
            lam=lam,
            combine=self.combine,
        )
        for j, r in enumerate(train_rows):
            results[r]["td"] = float(td_values[r])               # 原始 TD(诊断)
            results[r]["td_used"] = float(td_arr[j])              # 塑形实际用值
            results[r]["intrinsic"] = float(intrinsic[j])
            results[r]["score"] = float(augmented[j])

        if probe:
            return results

        self._train_steps += 1
        self._log_metrics(
            step=trainer_step if trainer_step is not None else batch_step,
            lam=lam,
            n_queries=len(keys),
            n_rollouts=len(train_rows),
            base_rewards=base_arr,
            success_arr=success_arr,
            td_arr=td_values[train_rows],
            intrinsic=intrinsic,
            augmented=augmented,
            neighbor_sim_mean=neighbor_sim_mean,
            valid_neighbors_mean=valid_neighbors_mean,
            elapsed=time.time() - t_start,
        )
        return results

    def _neighbor_td(self, rows, results, groups, cots, probe):
        keys = list(groups)
        n = len(rows)
        # ---- 用户表征与邻居检索(按去重后的 query) ----
        embeddings, histories, user_ids = self.store.lookup(keys)
        import torch

        user_emb = torch.as_tensor(embeddings, dtype=torch.float32)
        history_sets = [frozenset(int(x) for x in h) for h in histories]
        exclude = build_same_user_mask(
            history_sets, self.same_user_jaccard, user_ids=user_ids
        )
        neighbor_idx, neighbor_sim = topk_neighbors(
            user_emb, self.top_k, exclude=exclude, device=self.device
        )

        def _usable(r) -> bool:
            return results[r]["cot_ok"] == 1

        def pick_reference(row_ids: list):
            """从某 query 的 rollouts 里挑一个参考 CoT。

            reference_mode=full:   只挑三级全匹配的 CoT;
            reference_mode=prefix: 首层 code 匹配即可;
            reference_mode=none:   退回任一可解析 CoT(优先级 full > prefix > any)。
            """
            full_pool = [r for r in row_ids if _usable(r) and results[r]["prefix_len"] >= 3]
            prefix_pool = [
                r for r in row_ids if _usable(r) and results[r]["prefix_len"] >= 1
            ]
            any_pool = [r for r in row_ids if _usable(r)]
            if self.reference_mode == "full":
                pool = full_pool
            elif self.reference_mode == "prefix":
                pool = prefix_pool
            else:  # none: 逐级退回
                pool = full_pool or prefix_pool or any_pool
            return self.rng.choice(pool) if pool else None

        references = {
            q_i: pick_reference(groups[key]) for q_i, key in enumerate(keys)
        }

        # ---- 逐 query 逐 rollout 计算跨用户 TD ----
        llm = self.similarity == "llmjudge"
        niche = self.similarity == "niche"
        sim_np = neighbor_sim.numpy()
        sims_finite = sim_np[np.isfinite(sim_np)]
        td_values = np.zeros(n, dtype=np.float64)
        valid_neighbor_counts = []
        refs_by_query = []

        judge_histories = {}
        judge_blocks = {}

        def judge_block(key, row_index):
            if row_index not in judge_blocks:
                if probe and "history" in rows[row_index]:
                    history = [
                        f"{item['sid']} - {item['title']}"
                        for item in rows[row_index]["history"]
                    ]
                else:
                    if key not in judge_histories:
                        judge_histories[key] = self.history.lines(*key)
                    history = judge_histories[key]
                judge_blocks[row_index] = render_block(history, cots[row_index])
            return judge_blocks[row_index]

        for q_i in range(len(keys)):
            valid_refs: list = []
            details = []
            for slot in range(neighbor_idx.shape[1]):
                nb = int(neighbor_idx[q_i, slot])
                if nb < 0:
                    continue
                ref = references.get(nb)
                if ref is not None:
                    valid_refs.append(judge_block(keys[nb], ref) if llm else cots[ref])
                    if probe:
                        details.append({
                            "row_index": ref,
                            "user_similarity": float(sim_np[q_i, slot]),
                        })
            refs_by_query.append(valid_refs)
            valid_neighbor_counts.append(len(valid_refs))
            for r in groups[keys[q_i]]:
                results[r]["n_refs"] = len(valid_refs)
                if probe:
                    results[r]["references"] = [dict(detail) for detail in details]

        if niche:
            # 先给所有 train 行补默认诊断键, 保证同一 batch 内逐行 dict 的
            # 键集完全一致(verl 按 key 聚合为等长数组; 未评分 rollout 若缺
            # 键会导致 batch size 断言失败)
            for key in keys:
                for r in groups[key]:
                    for k, v in _NICHE_DIAG_DEFAULTS.items():
                        results[r].setdefault(k, v)
            # niche 的 c1/c2 不依赖邻居 Reference(即使 K_q=0 也计算,
            # 只有 c3 归 0), 整 batch 一次性提交(句向量批量前向)
            niche_jobs = []
            for q_i, key in enumerate(keys):
                if probe:
                    niche_history = history_sets[q_i] & self.scorer.niche_items
                    for r in groups[key]:
                        cot = cots[r]
                        results[r]["niche_probe"] = {
                            "history_niche_item_count": len(niche_history),
                            "cot_counts": self.scorer.probe_cot_counts(cot, niche_history)
                            if cot else None,
                        }
                for r in groups[key]:
                    # 失败 rollout 的 intrinsic 恒为 0(I=0), d 用不到;
                    # 默认跳过它们的 c1/c2/c3(主要成本是 BGE 句向量)
                    if self.niche_only_success and not results[r]["success"]:
                        continue
                    cot = cots[r]
                    if not _usable(r):
                        continue
                    niche_jobs.append(
                        (
                            r,
                            {
                                "cot": cot,
                                "refs": refs_by_query[q_i],
                                "history_items": histories[q_i],
                            },
                        )
                    )
            if niche_jobs:
                pairs = self.scorer.compute_many([it for _, it in niche_jobs])
                for (r, _), (d, diag) in zip(niche_jobs, pairs):
                    td_values[r] = float(d)
                    results[r].update(diag)
            else:
                # 本 batch 无可评分 rollout: 清空统计, 避免记录上一批的旧值
                self.scorer.last_stats = {}
        elif llm:
            # 同批复用每个 rollout / reference 的分类，再为所有配对查表。
            jobs, pairs = [], []
            for q_i in range(len(keys)):
                if not refs_by_query[q_i]:
                    continue
                for r in groups[keys[q_i]]:
                    if not _usable(r):
                        continue
                    block = judge_block(keys[q_i], r)
                    start = len(pairs)
                    pairs.extend((block, ref) for ref in refs_by_query[q_i])
                    jobs.append((r, len(refs_by_query[q_i]), start))
            sims = self.scorer.similarities(pairs) if pairs else []
            for r, k, start in jobs:
                similarities = sims[start : start + k]
                distances = [1.0 - s for s in similarities]
                td_values[r] = float(np.mean(distances))
                if probe:
                    parsed = self.scorer.last_parsed[start : start + k]
                    scores = self.scorer.last_scores[start : start + k]
                    for detail, distance, sim, ok, dims in zip(
                        results[r]["references"], distances, similarities, parsed, scores, strict=True
                    ):
                        detail["td"] = float(distance)
                        detail["judge_similarity"] = float(sim) if ok else None
                        detail["judge_scores"] = dims if ok else None
        else:
            for q_i in range(len(keys)):
                if not refs_by_query[q_i]:
                    continue
                for r in groups[keys[q_i]]:
                    cot = cots[r]
                    if not _usable(r):
                        continue
                    distances = [self.scorer.diversity(cot, ref) for ref in refs_by_query[q_i]]
                    td_values[r] = float(np.mean(distances))
                    if probe:
                        for detail, distance in zip(results[r]["references"], distances):
                            detail["td"] = float(distance)

        neighbor_sim_mean = float(np.nanmean(sims_finite)) if sims_finite.size else 0.0
        valid_neighbors_mean = (
            float(np.mean(valid_neighbor_counts)) if valid_neighbor_counts else 0.0
        )
        return td_values, neighbor_sim_mean, valid_neighbors_mean

    # ------------------------------------------------------------------ #

    def _log_metrics(self, **m):
        success = m["success_arr"]
        td = m["td_arr"]
        def _mms(arr) -> dict:
            """mean/max/min 三统计(与 verl critic/rewards/* 同口径, 逐 train batch)。"""
            a = np.asarray(arr, dtype=np.float64)
            return {
                "mean": float(a.mean()),
                "max": float(a.max()),
                "min": float(a.min()),
            }

        base_mms = _mms(m["base_rewards"])        # 正确性 reward(StepRule / Rollout-Beam)
        div_mms = _mms(m["intrinsic"])            # 多样性 reward(BLEU / n-gram)
        tot_mms = _mms(m["augmented"])            # 总 reward(= verl critic/rewards)
        record = {
            "step": m["step"],
            "lambda": m["lam"],
            "n_queries": m["n_queries"],
            "n_rollouts": m["n_rollouts"],
            "success_mode": self.success_mode,
            "reference_mode": self.reference_mode,
            "similarity": self.similarity,
            "bleu_smoothing": getattr(self.scorer, "smoothing", None),
            "ngram_n": getattr(self.scorer, "n", None),
            "td_norm": self.td_norm,
            "combine": self.combine,
            # ---- reward 组成三统计(mean/max/min), 命名对齐 verl critic/* ----
            "critic/correctness_rewards/mean": base_mms["mean"],
            "critic/correctness_rewards/max": base_mms["max"],
            "critic/correctness_rewards/min": base_mms["min"],
            "critic/diversity_rewards/mean": div_mms["mean"],
            "critic/diversity_rewards/max": div_mms["max"],
            "critic/diversity_rewards/min": div_mms["min"],
            "critic/total_rewards/mean": tot_mms["mean"],
            "critic/total_rewards/max": tot_mms["max"],
            "critic/total_rewards/min": tot_mms["min"],
            # ---- 兼容旧字段(保留勿删, 旧绘图/脚本可能引用) ----
            "base_reward_mean": base_mms["mean"],
            "augmented_reward_mean": tot_mms["mean"],
            "intrinsic_mean": div_mms["mean"],
            "success_rate": float(np.mean(success)) if len(success) else 0.0,
            "td_mean": float(np.mean(td)) if len(td) else 0.0,
            "td_success_mean": float(np.mean(td[success])) if success.any() else 0.0,
            "neighbor_sim_mean": m["neighbor_sim_mean"],
            "valid_neighbors_mean": m["valid_neighbors_mean"],
            "judge_calls": getattr(self.scorer, "n_calls", None),
            "judge_fallback": getattr(self.scorer, "n_fallback", None),
            "elapsed_s": round(m["elapsed"], 3),
        }
        # niche: 三个分量的均值与可计算率(结构性 0 与真实低分的诊断)
        niche_stats = getattr(self.scorer, "last_stats", None)
        if niche_stats:
            for k, v in niche_stats.items():
                record[f"niche/{k}"] = v
        os.makedirs(os.path.dirname(os.path.abspath(self.metrics_path)) or ".", exist_ok=True)
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        if record["step"] % self.log_every == 0:
            print(
                "[interdiv] "
                f"step={record['step']} lam={record['lambda']:.4f} "
                f"base={record['base_reward_mean']:.4f} "
                f"aug={record['augmented_reward_mean']:.4f} "
                f"success={record['success_rate']:.3f} "
                f"td={record['td_mean']:.4f} "
                f"td_ok={record['td_success_mean']:.4f} "
                f"intr={record['intrinsic_mean']:.4f} "
                f"nbrs={record['valid_neighbors_mean']:.2f} "
                f"sim={record['neighbor_sim_mean']:.4f} "
                f"({record['elapsed_s']:.1f}s)",
                flush=True,
            )
