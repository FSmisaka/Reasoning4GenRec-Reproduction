# GainReason 论文与实现依据

GainReason 用目标物品 Semantic ID（SID）的预测概率变化来训练推荐推理。论文包含 Itemic Alignment、Reasoning Activation 和 Reasoning Optimization 三个阶段。官方仓库公开了前两阶段的 SFT 源码和脚本。作者在 2026 年 11 月 19 日说明，RL 与评测代码计划一同发布，论文实验使用的 checkpoint 和 tokenizer 仍待审批。 [论文](https://arxiv.org/abs/2611.21441) · [官方仓库](https://github.com/easonzyli/GainReason) · [作者说明](https://github.com/easonzyli/GainReason/issues/1)

## 模型准备

- **Itemic Alignment** 从 Qwen3-1.7B 开始，扩展词表以容纳 SID token 和 `<|sid_begin|>`、`<|sid_end|>`。训练任务涵盖 SID 到 SID、标题到标题、两种跨表示序列预测，以及标题和 SID 的双向翻译。训练沿用 Qwen 聊天格式，损失作用在 assistant 回复上。官方脚本用验证集的 SID 预测损失选择 checkpoint。 [论文 §3.2、附录 B.1、C.1](https://arxiv.org/html/2611.21441v1) · [上游训练器](https://raw.githubusercontent.com/easonzyli/GainReason/main/model_preparation/itemic_align.py) · [上游任务实现](https://raw.githubusercontent.com/easonzyli/GainReason/main/model_preparation/data_Qwen3.py)
- **Reasoning Activation** 从 Stage 1 checkpoint 继续 SFT。上游读入含 `history_item_sid`、`item_sid`、`reasoning` 的离线 JSONL，以历史 SID 为输入，监督模型在 `<think>…</think>` 内输出推理，再输出由边界 token 包围的目标 SID。论文教师模型为 Qwen3-8B，以物品元数据构造一至三个 `<Step>` 块。教师可以在离线构造时看到目标元数据，但生成的推理应基于历史证据，并避免泄露目标商品。 [论文附录 B.1、C.2–C.3](https://arxiv.org/html/2611.21441v1) · [上游任务实现](https://raw.githubusercontent.com/easonzyli/GainReason/main/model_preparation/data_Qwen3.py)

| 官方 SFT 启动参数 | Itemic Alignment | Reasoning Activation |
| --- | ---: | ---: |
| 全局批量 | 128 | 128 |
| 单卡 micro-batch | 8 | 16 |
| Epoch | 10 | 5 |
| 学习率 | `1e-4` | `2e-5` |
| 序列上限 | 1024 | 1024 |
| Warmup 步数 | 20 | 10 |
| 随机种子 | 42 | 42 |

[Itemic Alignment 启动脚本](https://raw.githubusercontent.com/easonzyli/GainReason/main/script/itemic.sh) · [Reasoning Activation 启动脚本](https://raw.githubusercontent.com/easonzyli/GainReason/main/script/reasoning_activation.sh)

本地 Itemic Alignment 使用附录 C.3.1 的代表性提示词和同任务的改写版本。Teacher 入口按附录 C.3.3 构造 Amazon 训练样本，默认让教师直接输出要求的 `<Step>` 块。也可以直接使用符合上游格式的离线 JSONL。 [提示词与训练入口](../src/train/gainreason.py) · [Teacher 入口](../src/data/gainreason_teacher.py)

## 推理优化

1. 对每个序列从旧策略采样一组推理轨迹。按句末标点切分推理，超过 20 段时反复把最短段与相邻段合并。`<Step>` 块是激活阶段的输出格式，RL 奖励粒度为句子。 [论文 §3.3、附录 B.1](https://arxiv.org/html/2611.21441v1)
2. 用 teacher forcing 计算每个前缀下真实目标 SID 的平均 token 对数概率。空推理前缀给出基准分数。添加第 `j` 句前后的分数差即 `PG_j = ℓ_j − ℓ_(j−1)`。图 4 把各前缀共用的历史和推理保留为一个序列，为每处前缀附上独立的目标分支。每条分支只能关注该前缀和自身已知的 SID token，并使用与逐前缀单独评分相同的位置编号。 [论文 §3.3、公式 7–8、图 4](https://arxiv.org/html/2611.21441v1)
3. **PGRO** 对同一输入的整组轨迹中所有句子增益做 z-score 标准化，让每个推理 token 继承其所在句子的优势。用新旧策略 token 概率比计算 clipped surrogate，先按该轨迹的推理 token 数取平均，再按轨迹取平均。PG 奖励停止梯度。 [论文 §3.4、公式 10–11](https://arxiv.org/html/2611.21441v1)
4. **PGRU** 用每条轨迹的净增益 `R = ℓ_final − ℓ_0` 计算权重。令 `u = 2R/W`，当 `abs(u) < 1` 时权重为 `exp(−u²/(1−u²))`，其余为零。以停止梯度的权重乘上真实 SID 序列的负对数似然。联合损失为 `L_PGRO + λ L_PGRU`。 [论文 §3.4、公式 12–14](https://arxiv.org/html/2611.21441v1)

论文采用 `λ=0.5`、`W=0.2`、2 个 epoch、训练批量 480、micro-batch 48 和学习率 `5e-7`。原实验基于 verl 和 vLLM，在 8 张 A100 80 GB 上运行。每条输入采样 8 条轨迹，温度为 1，最长响应为 512 token。公式 11 给出了裁剪系数 `η` 的作用，附录 B.1 未给出具体取值。 [论文 §3.4、附录 B.1](https://arxiv.org/html/2611.21441v1)

本仓库用 Transformers 和 PyTorch 实现这一阶段。基线默认与 SIDReasoner 对齐，每批采样 256 个 query，每个 query 生成 16 条轨迹。全局 `micro_batch_size=256` 对应每批更新一次。默认训练 10 个 epoch，最长响应为 1024 token。复现论文的采样和训练预算时，可在配置中分别将 `batch_size`、`micro_batch_size`、`group_size`、`epochs`、`max_reasoning_tokens` 设为 480、48、8、2、512。裁剪系数默认 `0.2`。计算 PG 时，分支的 `</think>` 与 SID 起始标记作为条件输入，分数只计入目标 SID 的内容 token。 [训练实现](../src/train/gainreason_rl.py) · [参数](../config/gainreason.py)

共用 SIDReasoner Stage 2 时，打分分支在 `</think>` 后直接接 SID。训练采样会在相同长度预算内保留模型实际输出的答案，供现有 SIDReasoner 解析器统计。StepRule 正确性和组内 n-gram 多样性写入逐步指标，模型优化使用 PGRO 和 PGRU。 [运行与指标说明](../README.md#复用-sidreasoner-stage-2)

## 数据与评测协议

论文使用 Amazon Industrial & Scientific、Amazon Movies & TV 和 Yelp。数据经过 5-core 过滤，再按全局时间顺序划分为 80% 训练、10% 验证和 10% 测试，历史最多 10 件。Industrial 复用 SIDReasoner 发布的 SID，Movies 和 Yelp 用 Sentence-T5 和三层 RQ-KMeans，每层 256 个中心。论文在全物品目录上报告 HR@5、HR@10、NDCG@5 和 NDCG@10，公开材料未给出正式评测的解码参数。 [论文 §4.1、附录 B.1](https://arxiv.org/html/2611.21441v1)

本仓库的横向比较使用既有 Industrial & Scientific、Office Products 和 Video Games 的划分与 SID 索引。只有 Industrial & Scientific 与论文数据集重叠。分数需要结合本次使用的数据划分、SID 映射、离线推理语料、训练实现和解码参数解读。 [本仓库用法](../README.md)

本仓库的评测先对已冻结的模型贪心生成一条推理轨迹，再以全目录 SID 前缀约束进行 beam search。默认 beam 宽度为 20。共享一个 SID 的多个物品按物品 ID 的稳定顺序展开，最终以物品 ID 的排名计算指标。 [评测实现](../src/eval/gainreason.py) · [参数](../config/gainreason.py)
