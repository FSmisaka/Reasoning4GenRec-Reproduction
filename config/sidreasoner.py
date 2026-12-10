"""
SIDReasoner 模型配置

Reasoning over Semantic IDs Enhances Generative Recommendation
(He et al., KDD 2026, arXiv 2603.23183)
原始实现: https://github.com/HappyPointer/SIDReasoner

三阶段管线(数据集通过 DATASET 环境变量选择):
- Stage 1 SID-语言对齐 SFT:  src/train/sidreasoner_sft.py,
  超参对应原始 sft_Qwen3.py + sft_Qwen3_enrich.sh 默认值
- Stage 2 推理激活 SFT:      src/train/sidreasoner_activation.py,
  对应 sft_reasoning_activation.py + .sh 默认值
- Stage 3 GRPO 强化学习:      scripts/sidreasoner/rl.sh,
  需要 SIDReasoner 官方 verl fork(见 README), 超参对应
  RL_training_script.sh 默认值

前置准备(见 README 的 SIDReasoner 小节):
- 下载 Qwen/Qwen3-1.7B 模型, 将 model.base_model 指向其路径
- 安装 peft/datasets/wandb; 思考模式评估与 Stage 3 另需
  vllm 与 verl fork
- 训练/评估数据全部位于 data/raw/Amazon/(与官方数据集目录一致,
  无需再从 Google Drive 下载)

修改超参数直接编辑本文件,训练脚本不接受任何命令行超参。
"""

from typing import Any, Dict

CONFIG: Dict[str, Any] = {
    "data": {
        "root": "data/raw/Amazon",
        "teacher": "official",
        "categories": {
            "games": "Video_Games",
            "office": "Office_Products",
            "industrial": "Industrial_and_Scientific",
        },
    },
    "model": {
        # "base_model": "/thuir/wangyiyao/Qwen3-1.7B",
        "base_model": "/data/jiangchumeng/wangyiyao/Qwen3-1.7B",
    },
    "training": {
        "sft": {
            "batch_size": 1024,
            "micro_batch_size": 1,
            "epochs": 10,
            "lr": 3e-4,
            "cutoff_len": 1024,
            "warmup_steps": 20,
            "patience": 3,
            "save_total_limit": 10,
            "seed": 42,
            "sample": -1,
            "general_max_len": 3072,
            "general_sample": 60000,
            "mask_assistant": True,
            "train_new_token_embeddings_only": False,
            "gradient_checkpointing": True,
            "wandb_project": "SIDReasoner",  # 仅 report_to="wandb" 时生效
            "report_to": "none",  # 关闭 wandb 上报(CE/GEM 的 Stage 1/2 均生效, 同 rl.use_wandb=False); 恢复改回 "wandb"
            "out": None,
            # ---- GEM 变体(Stage 1: src.train.sidreasoner_sft_gem) ----
            # 把 SFT 的 CE 损失换成 GEM(ICLR 2025, arXiv:2408.16673,
            # 官方实现 github.com/liziniu/GEM): 带熵正则的逆 KL 分布
            # 匹配损失, 训练精度接近 CE 的同时保留输出多样性。
            # beta: 目标分布温度, 官方论文/脚本默认 0.7, 越小越保多样性,
            #   beta->1 退化为接近 CE 的行为;
            # h: 官方 Qwen 训练脚本用 "logsigmoid"(自适应权重), "linear"
            #   为等权重, 官方注明两者差异通常可忽略;
            # print_entropy: 训练日志附带 token 熵(监测多样性, 官方可选项,
            #   每步对全词表计算, 有百分之几的额外开销, 追求极限速度可关)。
            # 评估/早停仍用 CE eval_loss(官方 GEM 行为), 与基线可比。
            # ---- 以下 3 个覆盖键仅 GEM 运行生效(CE 基线仍用上方默认值),
            #   按 2x A800-80G 调优, 提升吞吐且不改变训练数学 ----
            # micro_batch_size: 1 -> 4。Qwen3-1.7B 全参 bf16 的静态显存
            #   (权重+梯度+AdamW)约 14GB, micro=1 时每卡仅用约 18GB/80GB,
            #   GPU 严重欠载; 提到 4 后梯度累积 512->128(2 卡)自动补偿,
            #   全局 batch 仍为 1024, 训练结果等价(num_items_in_batch
            #   归一化保证跨累积精确)。需整除: batch_size/micro/卡数。
            #   注意勿盲目加大: accelerate 的 bf16 混合精度会把 forward
            #   输出 logits 统一转成 fp32(gem_loss 内部已转回 bf16 计算,
            #   但这份 fp32 logits 拷贝无法避免, 4x3072 批次约 7.5GB),
            #   官方实现还保留模型 CE 前向作 ce_loss 诊断(内部另有
            #   logits.float() 拷贝, 已在 gem 分支提前释放)。综合下来
            #   micro=4 的全 3072 批次峰值约 55-60GB; micro=8 同场景
            #   约 87GB 必 OOM。显存仍吃紧可降 2。
            # gradient_checkpointing: 保持 True。关闭重计算省约 1/3 时间
            #   但上述全词表张量叠加激活, 在 3072 长序列批次上必 OOM。
            # save_total_limit: 10 -> 3。每份 checkpoint 含优化器状态约
            #   14GB, 只减少保留份数(best/last 均保留, 不影响早停与续训),
            #   不减少保存频率, 主要省磁盘。
            "gem": {
                "beta": 0.7,
                "h": "logsigmoid",
                "print_entropy": True,
                "micro_batch_size": 4,
                "gradient_checkpointing": True,
                "save_total_limit": 3,
            },
        },
        "activation": {
            "batch_size": 1024,
            "micro_batch_size": 2,
            "epochs": 5,
            "lr": 1e-5,
            "cutoff_len": 1024,
            "warmup_steps": 10,
            "patience": 5,
            "save_total_limit": 10,
            "seed": 42,
            "sample": -1,
            "mask_assistant": True,
            "train_new_token_embeddings_only": False,
            "gradient_checkpointing": True,
            "wandb_project": "SIDReasoner",  # 仅 report_to="wandb" 时生效
            "report_to": "none",  # 关闭 wandb 上报(CE/GEM 的 Stage 1/2 均生效, 同 rl.use_wandb=False); 恢复改回 "wandb"
            "base_model": None,
            "out": None,
            # ---- GEM 变体(Stage 2: src.train.sidreasoner_activation_gem) ----
            # 含义同 training.sft.gem; Stage 2 GEM 默认从 GEM Stage 1 的
            # final_checkpoint 继续训练(显式配置过 training.sft.out 时需
            # 手动把 base_model 指向对应 GEM checkpoint)。
            # 吞吐覆盖键含义与取值理由同 sft.gem(Stage 2 全部数据
            # cutoff 1024, micro=8 显存更宽裕)
            "gem": {
                "beta": 0.7,
                "h": "logsigmoid",
                "print_entropy": True,
                "micro_batch_size": 8,
                "gradient_checkpointing": True,
                "save_total_limit": 3,
            },
        },
    },
    "rl": {
        "verl_home": "../SIDReasoner",
        "use_wandb": False,
        # 为每个 Stage 3 实验设置不同的 experiment，例如 rolloutbeam_ngram_n1_batch_minmax。
        # None 保留旧路径。路径可填绝对路径，也可用 {experiment}、{dataset}、
        # {dataset_dir}（如 Games）、{category}（如 Video_Games）。相对路径以仓库根为基准。
        "artifacts": {
            "experiment": None,
            "checkpoint_dir": "checkpoints/RecRL_Reasoning/{category}_{experiment}",
            "merged_dir": "checkpoints/RecRL_Reasoning/{category}_{experiment}/merged",
            "train_log": "logs/{category}/{experiment}/train.log",
            "tmux_log_dir": "logs/{category}/{experiment}/tmux",
            "hydra_dir": "logs/{category}/{experiment}/hydra",
            "wandb_dir": "logs/{category}/{experiment}/wandb",
            "snapshot_dir": "logs/{category}/{experiment}/config_snapshots",
            "evaluation_dir": "results/sidreasoner/{dataset_dir}/think_{experiment}",
            "diversity_dir": "results/diversity/{dataset_dir}/think_{experiment}",
            "figures_dir": "results/sidreasoner/{dataset_dir}/figures/{experiment}",
        },
        "n_gpus_per_node": 4,  # 实际卡数由 rl.sh 按所选 GPU 自动判定, 此项不生效
        "nnodes": 1,
        # ---- 算法超参(默认值 = 官方 RL_training_script.sh) ----
        "train_batch_size": 256,
        "max_prompt_length": 1024,
        "max_response_length": 1024,
        "lr": 5e-7,
        "rollout_n": 16,
        "kl_loss_coef": 0.001,
        "kl_loss_type": "low_var_kl",
        "use_kl_loss": True,
        "use_kl_in_reward": False,
        "entropy_coeff": 0,
        "critic_warmup": 0,
        "filter_overlong_prompts": True,
        "total_epochs": 10,
        "save_freq": 100,
        "test_freq": 50,
        # ---- 工程参数(显存/并行, 可按硬件调整; 默认值 = 官方脚本) ----
        "actor_micro_batch_size_per_gpu": 32,
        "log_prob_micro_batch_size_per_gpu": 64,  # 同时作用于 rollout 与 ref 两处(纯前向, 不影响反向峰值)
        "actor_param_offload": False,
        "actor_optimizer_offload": False,
        "ref_param_offload": True,
        "gpu_memory_utilization": 0.50,
        "tensor_model_parallel_size": 1,
        "enable_gradient_checkpointing": True,
        "use_remove_padding": True,
        "project_name": "RecRL_Reasoning",
        "data_dir": None,
        # ---- Stage 3 奖励(rl.sh 据此选择 reward 文件与是否开 beam search) ----
        # steprule: 论文原版(采样 SID 0.25/0.5/1.0 步进 + 0.1 格式分), 默认;
        # rollout_beam: OneRec-Think Rollout-Beam(arXiv:2510.11639 Eq.6-7),
        #   每条 rollout 的 CoT 之后做宽度 K 的 beam search 取 K 个候选 SID,
        #   奖励 = 候选中与 ground truth 匹配 code 数(共 L 层)的最大值。
        # rollout_beam_div: 在 rollout_beam 基础上乘 OneReason 多样性因子
        #   R_div = max(0, m^(1)-1)/(K-1)(arXiv:2606.06260 Eq.9), m^(1) 为
        #   K 个候选第 1 层 code 去重个数; 实验名自动加 _rolloutbeam_div。
        #   steprule/rollout_beam/rollout_beam_div 均需修改过的 SIDReasoner
        #   verl fork(rollout 侧 beam search 基建; steprule 不需要)。
        "reward": "rollout_beam",
        "sid_beam_size": 4,  # rollout_beam*: beam 宽度 K, 必须 >1 才会在 rollout 后做 beam search
        "sid_length": 3,     # rollout_beam*: SID 层数 L(<a_*><b_*><c_*> 为 3)
        # rollout_beam*: 转发给 src/reward/sid_rewards/ 的构造参数。
        # 注意: reward_type 默认由 rl.sh 按 rl.reward 自动下发
        # (steprule 不发 / rollout_beam -> onerec_rollout_beam /
        #  rollout_beam_div -> onereason_div_rollout_beam);
        # 只有接入自定义 reward 变体时才在 reward_kwargs 里显式写
        # "reward_type": "my_reward"(显式值优先于分支默认), 见 README。
        "reward_kwargs": {
            "match_mode": "position",   # position=论文式逐层比对; prefix=前缀连续匹配(StepRule 式对照)
            "normalize": False,         # 匹配数除以 L, 奖励归一到 [0,1]
            "format_reward_weight": 0.0,  # 采样 SID 合法性的附加格式分(论文无此项, >0 时按 DATASET 自动找 info 文件)
            "div_level": 1,             # rollout_beam_div: 计算去重的 SID 层(1=首层 <a_*>, OneReason 论文设定)
        },
        # ---- 跨 Query CoT 多样性奖励(DIVER 改造版, 默认关闭) ----
        # 开启时 rl.sh 自动: reward 入口切到
        # src/reward/direct_recommendation_interdiv.py + verl 自带
        # reward_manager=batch(整个逻辑 batch 一次传入), 原 reward 逐行
        # 复用不变; 关闭时 Stage 3 行为与改造前完全一致(本块可整块删掉)。
        # 离线 User Embedding: make <dataset>-sidreasoner-user-embed
        # (src/data/sidreasoner_user_embed.py, 以 Stage 3 parquet 的
        # prompt 为源, 按 (split, extra_info.index) 对齐, 无目标物品泄漏)。
        "inter_query_diversity": {
            "enable": False,
            "user_encoder_type": "sasrec",  # sasrec | bge_mean(src/reward/user_represent/)
            "user_embedding_path": None,    # 默认 runs/sidreasoner/user_embed/<Category>_<encoder>.npz
            "top_k_neighbors": 8,           # in-batch 相似用户数 K
            "same_user_jaccard": 0.8,       # 历史物品集合 Jaccard >= 该值视为同一用户(排除)
            "lambda_init": 0.8,             # 多样性奖励初始权重
            "lambda_final": 0.8,            # 最终权重(线性衰减)
            "decay_steps": 300,             # 权重衰减步数(train batch 数)
            "gamma": 1.0,                   # 折扣因子(默认 1.0 = 不折扣; <1 需 model_path tokenizer)
            "sigma": 1,                   # intrinsic 裁剪上界
            "bleu_div_len": 1000,           # DIVER BLEU 参与比较的 CoT 前缀字符数
            "seed": 0,                      # reference CoT 随机选择的 RNG 种子
            # ---- 低成功率阶段的 reward 设计开关(默认 = DIVER 严格口径) ----
            # success_mode: 条件塑形指示 I 的口径。Stage 2 起点三级全匹配
            #   成功率 ~1%, "full" 会让 intrinsic 几乎恒 0; 可选:
            #   full(三级全匹配)| prefix(首层 code 匹配)| none(不做正确性约束)
            "success_mode": "prefix",
            # reference_mode: 邻居 Reference 准入档位。full=邻居三级全匹配;
            #   prefix=邻居首层 code 匹配即可; none=退回任一可解析 CoT
            #   (优先级 full > prefix > any; 旧值 success/any 仍兼容)
            "reference_mode": "prefix",
            # bleu_smoothing: none(DIVER 官方无平滑, 自然语言 CoT 上 BLEU
            #   常为 0 -> TD 饱和到 1)| method1(nltk add-1 平滑, 有真实区分度)
            "bleu_smoothing": "method1",
            # td_norm（也可写 norm）: none | group_rank | batch_rank |
            #   group_minmax | batch_minmax。对 success 且 cot_ok 的 rollout
            #   按 GRPO 组或整个 batch 归一化 TD。旧值 rank 等同 group_rank。
            "td_norm": "none",
            # similarity: 多样性度量。bleu = SymBLEU(DIVER 官方口径, 受
            #   bleu_smoothing 影响); ngram_jaccard = 1 - |G_n(a)∩G_n(b)| /
            #   |G_n(a)∪G_n(b)|(n-gram 集合 Jaccard); llmjudge = LLM-as-a-Judge
            #   语义相似度(逐条 CoT 分类后逐维查表取 0-4 分); hash = 1 减跨 query
            #   全量 rollout 的哈希词频向量平均余弦相似度。INTER_DIV_METRIC 可覆盖。
            "similarity": "bleu",
            "ngram_n": 1,                   # ngram_jaccard 的 n 阶数
            # ---- 以下仅 llmjudge 使用（默认地址在 Make 入口启用单卡托管，见 README） ----
            "judge_base_url": "http://localhost:8000/v1",
            "judge_model": "Qwen3-8B",      # vLLM 服务模型名
            "judge_model_path": "../Qwen3-8B",  # 托管 Judge 权重目录，相对于仓库根目录
            "judge_concurrency": 32,        # 外部 Judge 默认并发上限
            # ---- 以下仅 similarity="niche" 使用(离线产物:
            # make <dataset>-sidreasoner-niche-data,
            # 产物 data/raw/Amazon/niche/<Category>/) ----
            "niche_dict_path": None,        # 默认 <root>/niche/<Category>/popularity.json
            "niche_lexstats_path": None,    # 默认 .../cot_lexstats.json
            "niche_sif_path": None,         # 默认 .../sif_words.npz
            "niche_summary_method": "sif",  # 第 3 项文本向量: sif(Arora 2017, 默认) | tfidf(BM25 加权)
            "niche_weights": [1.0, 1.0, 1.0],  # niche1/2/3 相对权重，按权重总和归一化
            "niche_summary_scope": "summary",  # summary=最后一个 SID 所在句之后 | full=整条 CoT
            "niche_embed_model": "/data/jiangchumeng/wangyiyao/bge-base-en-v1.5",      # 第 2 项句子 embedding 模型: 可填本地目录(离线); None = NICHE_BGE_MODEL 环境变量 > BAAI/bge-base-en-v1.5
            "niche_embed_device": "cpu",    # reward 在 driver 端执行, 默认 CPU(可 cuda)
            "niche_embed_batch_size": 64,   # 句子 embedding 批大小
            "niche_embed_num_threads": 8,   # CPU 句向量的 torch 线程数(Ray 默认 OMP_NUM_THREADS=1 会慢 ~10 倍; 0=不覆盖, 建议≈物理核数)
            "niche_only_success": True,     # 只对能拿到 intrinsic 的成功 rollout 算 c1/c2/c3(失败行 intrinsic 恒 0, 训练数学不变; 低成功率阶段省 ~90% BGE 计算)
            # combine: 正确性 x 多样性合并方式。add = R + intrinsic(DIVER
            #   塑形); mul = R * (1 + intrinsic)(多样性按比例放大正确性
            #   reward, R=0 不获得加成)。CORR/DIV/COMBINE 环境变量可覆盖。
            "combine": "add",
            # 也支持 artifacts 的路径占位符。启用 artifacts 时，None 写入 train.log 同目录。
            "metrics_path": None,
            "log_every": 1,                 # 摘要打印间隔(batch)
            # ---- 以下仅离线提取脚本使用 ----
            "embed_batch_size": 256,
            "sasrec_checkpoint": None,      # 默认 runs/<Category>_sasrec_bce1/best.pt
            "bge_item_embeddings": None,    # 默认 runs/rqvae/<Category>/embeddings.npy
        },
    },
    "evaluation": {
        "num_beams": 10,
        "batch_size": 8,
        "max_new_tokens": 256,
        "think_max_new_tokens": 256,
        "length_penalty": 0.0,
        "padding_side": "left",
        "seed": 42,
        "eval_model": "stage1",
        "think_eval_model": None,
        "think_batch_size": 4,
        "k_list": [1, 5, 10],
        # ---- 思考模式(CoT)解码设置(参考 OneRec-Think 官方 Stage 评测脚本
        # test/eval_parallel_8gpu_cot.sh: --think_temperature 1.5 --think_top_p 0.95) ----
        # think_temperature > 0 时 CoT 用采样解码(vLLM per-request seed 可复现),
        # 并按 eval_seeds 逐 seed 评测后报告均值/标准差/95% 置信区间;
        # 0.0 保持原贪心解码行为(单 seed, 输出文件名不带 _seed 后缀)。
        "think_temperature": 0.0,
        "think_top_p": 0.95,
        "eval_seeds": [42, 43, 44, 45, 46],
        "ci_level": 0.95,
        # 多 seed 评测默认只写 *_summary.json(已含逐 seed 指标);
        # 需要单 seed 明细文件(含 predict/cot 字段, 供多样性分析等
        # 导入)时置 True, 会额外写 <前缀>_seed<seed>.json
        "save_per_seed_results": True,
    },
}
