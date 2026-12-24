# Reasoning4GenRec 复现

调参直接改 `config/` 下与模型同名的配置文件, 命令行不接受超参;
数据集通过目标名选择(`games` / `office` / `industrial`)。
模型同名文件在 `src/models/`(模型)、`src/train/`(训练入口)、`scripts/`(启动脚本)中一一对应。

# 1. 环境

```bash
# faster
source /thuir/wangyiyao/miniconda3/etc/profile.d/conda.sh
conda create -p /thuir/wangyiyao/conda_envs/r4gr python=3.11
conda activate /thuir/wangyiyao/conda_envs/r4gr

# 112.111.7.80
source /data/jiangchumeng/miniconda3/etc/profile.d/conda.sh
conda create -p /data/jiangchumeng/conda_envs/r4gr
conda activate /data/jiangchumeng/conda_envs/r4gr

python3 -m venv .venv && source .venv/bin/activate
make setup
```

# 2. 基线模型

```bash
make games-sasrec          # SASRec
make games-sasrec-mini     # SASRec(MiniOneRec 实现)
make games-tiger           # TIGER
make games-caser           # Caser(WSDM'18)
make games-gru4rec         # GRU4Rec(RecSys'18)
make smoke                 # 冒烟测试
```

office / industrial 把 `games` 换掉即可。

## 5 seed 批量实验

所有模型默认使用原始测试集（`TEST_SET=full`）。命令前加 `TEST_SET=no116` 仅从 Games 测试集排除历史与目标均为 1747 的 116 条记录（6,142 → 6,026），训练和验证不变。过滤版批次目录带 `_no116` 后缀。

```bash
TEST_SET=no116 DATASET=games .venv/bin/python -m src.train.multi_seed tiger
TEST_SET=no116 DATASET=games .venv/bin/python -m src.train.multi_seed rearec --method prl
TEST_SET=no116 DATASET=games .venv/bin/python -m src.train.multi_seed rpg
```

每条命令依次用 seed 42–46 独立训练，每次按相同协议测试一次。`runs/multi_seed/<模型>/<Category>/` 下按批次保存结果，`summary.json` 汇总各 seed 的指标及均值 ± 样本标准差。

```bash
DATASET=games .venv/bin/python -m src.train.multi_seed tiger
DATASET=games .venv/bin/python -m src.train.multi_seed rpg       # 先按下节构建一次 SID，固定测试 seed
DATASET=games .venv/bin/python -m src.train.multi_seed lc_rec    # 多卡可加 --nproc-per-node 8 --deepspeed
DATASET=games .venv/bin/python -m src.train.multi_seed rearec --method prl  # 或 erl
```

## RPG

沿用本项目的数据切分。超参数见 [`config/rpg.py`](config/rpg.py)，SID 使用[官方 OPQ 流程](https://github.com/facebookresearch/RPG_KDD2025)。使用 `text-embedding-3-large` 时设置 `OPENAI_API_KEY`。

```bash
.venv/bin/pip install faiss-cpu==1.12.0 scikit-learn==1.7.1 openai tiktoken
DATASET=games .venv/bin/python -m src.data.rpg_sid
DATASET=games .venv/bin/python -m src.train.rpg
DATASET=games .venv/bin/python -m src.eval.rpg
```

OPQ 结果写入 `runs/rpg/<Category>/`。

离线使用 Sentence-T5 时，安装 `sentence-transformers==5.1.0`，将 `sid.encoder` 指向完整的模型目录，并设置 `sid.pca_dim = 128`。

复用三层 RQ-VAE SID，无需构建 OPQ。结果写入 `runs/rpg_<RPG_SID>/<Category>/`，同分候选按物品 ID 升序排列。

| RPG_SID | 索引 |
|---|---|
| `rqvae` | 当前 `data/raw/Amazon/index/<Category>.index.json` |
| `rqvae_own` | 自训 `runs/rqvae/<Category>/index.own.json` |
| `rqvae_official` | 上游备份 `data/raw_official_backup/<Category>/<Category>.index.json` |

```bash
DATASET=industrial RPG_SID=rqvae .venv/bin/python -m src.train.rpg
DATASET=industrial RPG_SID=rqvae .venv/bin/python -m src.eval.rpg
DATASET=industrial RPG_SID=rqvae .venv/bin/python -m src.train.multi_seed rpg
```

## LC-Rec

复用当前 Amazon 切分和三层 RQ-VAE SID。评测时，共用 SID 的物品按 item ID 升序排列。超参数见 [`config/lc_rec.py`](config/lc_rec.py)。

在能访问 Hugging Face 的机器上，从仓库根目录下载 LLaMA-7B（约 13.5 GB）。若服务器能访问 [HF-Mirror](https://hf-mirror.com/)，也可在下载命令前加 `HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1` 直接下载。

```bash
.venv/bin/python -c \
  'from huggingface_hub import snapshot_download; snapshot_download("huggyllama/llama-7b", local_dir="../llama-7b", ignore_patterns="pytorch_model*", token=False)'
```

若在其他机器下载，将模型同步到训练服务器的仓库同级目录（替换 SSH 地址和路径）。

```bash
rsync -avP --exclude='.cache/' ../llama-7b/ user@server:/path/to/llama-7b/
```

在训练服务器的仓库根目录运行。已安装 `sentencepiece` 时跳过第一条。

```bash
.venv/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple sentencepiece
HF_HUB_OFFLINE=1 DATASET=games .venv/bin/python -m src.train.lc_rec
HF_HUB_OFFLINE=1 DATASET=games .venv/bin/python -m src.eval.lc_rec
```

可选预处理根据训练集的物品元数据生成意图和偏好，用于增加 itemsearch 和 preferenceobtain 两项任务。
默认从 `../Qwen3-8B` 加载教师模型。

```bash
HF_HUB_OFFLINE=1 DATASET=games .venv/bin/python -m src.data.lc_rec_preprocess
HF_HUB_OFFLINE=1 DATASET=games .venv/bin/python -m src.train.lc_rec --annotations runs/lc_rec/Video_Games/annotations.jsonl
```

多卡全量训练可先安装 `deepspeed`，再用 `HF_HUB_OFFLINE=1 DATASET=games .venv/bin/torchrun --nproc-per-node=8 -m src.train.lc_rec --deepspeed`。最佳模型和测试指标写入 `runs/lc_rec/<Category>/` 下的 `model/` 和 `metrics.json`。

## ReaRec

沿用本项目的 Amazon 切分，使用 SASRec 骨干和普通 item ID，无需构建 SID。超参数见 [`config/rearec.py`](config/rearec.py)。默认运行 PRL，可将 `prl` 改为 `erl`。ERL 训练采用论文的逐步交叉熵和 KL 正则。

```bash
DATASET=games .venv/bin/python -m src.train.rearec --method prl
DATASET=games .venv/bin/python -m src.eval.rearec --method prl
```

最佳 checkpoint 和测试指标写入 `runs/rearec/<Category>/<method>/`。

## GainReason

GainReason 沿用本仓库 `games`、`office`、`industrial` 的 Amazon
训练、验证、测试切分及当前 SID 目录。超参数和路径集中在
[`config/gainreason.py`](config/gainreason.py)。

```bash
make download-model                   # Qwen3-1.7B，默认路径 ../Qwen3-1.7B
make industrial-gainreason-teacher     # 有对应的离线推理 JSONL 时跳过
make industrial-gainreason             # 依次训练三个阶段并评测
```

Teacher 使用 `teacher.model` 指向的 Qwen3-8B，仅根据训练切分生成激活样本。
默认从 `../Qwen3-8B` 加载。可用 `hf download Qwen/Qwen3-8B --local-dir ../Qwen3-8B`
下载权重，或将配置指向已有的模型目录。
已有离线样本可通过 `data.reasoning_file` 指定，默认路径为
`data/raw/Amazon/rec_reasoning_verl/<Category>/train_reasoning_4step.jsonl`。
JSONL 需要 `history_item_sid`、`item_sid` 和含 `<Step>...</Step>` 的 `reasoning`，
历史和目标 SID 要与当前训练数据对应。

也可分别运行各阶段。用 `CUDA_VISIBLE_DEVICES=0,1,...` 指定训练卡，
各阶段的 batch 配置须满足卡数和梯度累积的整除条件。

```bash
make industrial-gainreason-itemic
make industrial-gainreason-activation
make industrial-gainreason-rl
make industrial-gainreason-eval
# 指定已有 checkpoint 单独评测
make industrial-gainreason-eval MODEL=runs/gainreason/Industrial_and_Scientific/activation/final_checkpoint
```

各阶段的最终 checkpoint 保存在 `runs/gainreason/<Category>/<stage>/final_checkpoint/`。
第三阶段每完成一个 epoch 保存一次，前几轮写入同级的 `global_step_N/`，
最后一轮写入 `final_checkpoint/`。每份 checkpoint 包含模型和 tokenizer，可直接评测。
评测从测试集历史贪心生成一条推理，再用全目录 SID 约束束搜索，
结果写入 `results/gainreason/<Category>/<stage>.json`，中途 checkpoint 的文件名加上
`_global_step_N`。结果包含 HR/Recall 和 NDCG@5/10
及逐样本结果。第三阶段依据论文实现 PGRO、PGRU 和打包前缀的注意力掩码，
使用 PyTorch 和 Transformers 进行训练与采样。默认每批采样 480 个 query，每个 query 生成
8 条 rollout，每 48 个 query 更新一次，共训练 2 个 epoch，单条响应最多 512 token。
公开实现范围、实验设置和复现口径见
[GainReason 论文与实现依据](docs/gainreason.md)。

### 复用 SIDReasoner Stage 2

```bash
make games-gainreason-rl MODEL=runs/sidreasoner/Video_Games_stage2_activation/final_checkpoint
make games-gainreason-eval MODEL=runs/gainreason/Video_Games/rl_sidreasoner/global_step_1024
make games-gainreason-eval MODEL=runs/gainreason/Video_Games/rl_sidreasoner/final_checkpoint
```

训练和评测根据 checkpoint 词表选择格式。共用 SIDReasoner Stage 2 时，沿用其
RL 提示词，在 `</think>` 后直接预测 SID，使用与该 checkpoint 一致的 SID 目录。
这一分支写入 `rl_sidreasoner/`，原 GainReason 三阶段分支写入 `rl/`。

两个分支都在各自目录下写 `metrics.jsonl`，每次优化器更新记录一行，多卡全局汇总。
`sid_unparsed_rate = n_sid_unparsed / n_rollouts` 使用 SIDReasoner 的解析器检查实际采样的响应。
其余字段涵盖 PGRO/PGRU 损失、句子与轨迹的预测增益、PGRU 权重、推理长度和更新耗时。
采样的推理和答案共用 `training.rl.max_reasoning_tokens` 的长度预算。

# 3. SIDReasoner(KDD'26)

论文 Table 2 = 3 阶段后, 以 Stage 3 模型做思考模式评估:

```bash
# 0) 一次性准备
make download-model        # Qwen3-1.7B; 下载后修改 config.sidreasoner 中的 model 为模型的路径
make install-vllm          # 思考模式评估需要

# 1) Stage 1 & 2
make games-sidreasoner-sft               # Stage 1: 增强式 SID-语言对齐 SFT
make games-sidreasoner-activation        # Stage 2: 推理激活 SFT
make games-sidreasoner-sft-gem
make games-sidreasoner-activation-gem    # 默认接 Stage 1 GEM 的 final_checkpoint

# 2) Stage 3
make games-sidreasoner-rl                # Stage 3: GRPO 强化学习(前置见下)
make games-sidreasoner-rl-beam           # Stage 3 变体: OneRec-Think Rollout-Beam reward(见下)
make games-sidreasoner-rl-beam-div       # Stage 3 变体: Rollout-Beam x OneReason R_div(见下)
make games-sidreasoner-user-embed        # 跨 Query 多样性奖励的离线 User Embedding(一次性)

make games-sidreasoner-rl-bleu           # StepRule + BLEU 多样性(加法合并)
make games-sidreasoner-rl-ngram          # StepRule + n-gram 多样性(加法合并)
make games-sidreasoner-rl-beam-bleu      # Rollout-Beam + BLEU 多样性(加法合并)
make games-sidreasoner-rl-beam-ngram     # Rollout-Beam + n-gram 多样性(加法合并)

make games-sidreasoner-rl-beam-llmjudge  # Rollout-Beam + LLM-AS-A-JUDGE(加法合并)

make games-sidreasoner-niche-data        # Niche 多样性的离线预处理(一次性; 见 docs 第 8 节)
make games-sidreasoner-rl-beam-niche     # Rollout-Beam + Niche 小众物品多样性(默认 SIF 总结句)
make games-sidreasoner-rl-beam-hash      # Rollout-Beam + Hash CoT 多样性(无需 User Embedding)

# 通用入口(CORR=steprule|beam|beam-div, DIV=bleu|ngram|llmjudge|hash|none, COMBINE=add|mul):
#   make games-sidreasoner-rl-div CORR=beam DIV=ngram COMBINE=mul

# 挂 tmux 跑:
make tmux TARGET=games-sidreasoner-sft SESSION=sft-games

CUDA_VISIBLE_DEVICES=0 make tmux TARGET=games-sidreasoner-rl-beam-llmjudge SESSION=rl-beam-llmjudge-games

tmux ls                                # 1. 列出服务器上仍在跑的会话
tmux attach -t sft                     # 2. 接回对应会话(Ctrl-b d 只退出查看, 不停任务)
tmux kill-session -t sft               # 3. 清理会话

# 3) 合并 Stage 3 的 FSDP 分片 checkpoint
make games-sidreasoner-merge
make games-sidreasoner-merge RL_SUFFIX=_rolloutbeam
make games-sidreasoner-merge RL_SUFFIX=_rolloutbeam_div
make games-sidreasoner-merge RL_SUFFIX=_steprule_bleu
make games-sidreasoner-merge RL_SUFFIX=_steprule_ngram
make games-sidreasoner-merge RL_SUFFIX=_rolloutbeam_bleu
make games-sidreasoner-merge RL_SUFFIX=_rolloutbeam_ngram
make games-sidreasoner-merge RL_SUFFIX=_rolloutbeam_llmjudge
make games-sidreasoner-merge RL_SUFFIX=_rolloutbeam_niche
make games-sidreasoner-merge RL_SUFFIX=_rolloutbeam_hash

# 4) 思考模式评估 & 计算指标 & 画图
DATASET=games MODEL=checkpoints/RecRL_Reasoning/xxxx/actor_merged python3 -m src.eval.sidreasoner_eval_think --output xxxxx

# 配置 rl.artifacts 后，批量评测该实验的合并 checkpoint（见下节）
CUDA_VISIBLE_DEVICES=1 make tmux TARGET=games-sidreasoner-think-sweep SESSION=think-beam FROM=100 TO=1900

make games-sidreasoner-metrics         # 自动取最新 think 结果, 可用 RESULT=xxx.json 指定
make games-sidreasoner-curves          # 默认画全部: NDCG@5/10, HR@5/10
make games-sidreasoner-reward-curves   # 按 DEFAULT_SERIES 中填写的日志路径绘图
.venv/bin/python -m src.analysis.sidreasoner_cot_lengths \
  results/sidreasoner/Games/think_rolloutbeam_ngram

# 非思考模式: MODEL 取 stage1 / stage2 / 任意 checkpoint 路径
make games-sidreasoner-eval MODEL=stage2
```

合并旧实验时，显式 `CKPT_ROOT` 优先，其次是 `RL_SUFFIX`。这两种用法都把合并模型写回所选
checkpoint 的 `global_step_N/actor_merged`。两项均省略时才使用当前实验配置。
不需要清空当前的 `rl.artifacts.experiment`。单步评测可用 `MODEL` 选择历史模型，批量评测可向 `think_sweep.sh` 传入目录，
或执行 `make games-sidreasoner-think-sweep CKPT_ROOT=<合并模型根目录>`。

### Hash reward 的训练和评估

Hash 用 MD5 词频桶将 CoT 编成 1024 维向量，再对跨 query 的全部 rollout
取 `1 - 平均余弦相似度`。训练入口沿用 Stage 2 的 `final_checkpoint`、
每个 prompt 采样 16 条 rollout、`0.8` 多样性权重和每 100 step 存盘。
Hash 的原始分记录在 `td`，有效 CoT 按现有 SID 成功门槛和塑形逻辑获得加分。

默认路径下，以 Games、官方 SID 和默认贪心 think 评估为例：

```bash
make games-sidreasoner-rl-beam-hash
make games-sidreasoner-merge RL_SUFFIX=_rolloutbeam_hash
make games-sidreasoner-think-sweep CKPT_ROOT=checkpoints/RecRL_Reasoning/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_hash
make games-sidreasoner-metrics RESULT=results/sidreasoner/Games/think_rolloutbeam_hash/step_100.json
make games-sidreasoner-curves

for result in results/sidreasoner/Games/think_rolloutbeam_hash/step_*.json; do
  make games-diversity-analyze INPUT="$result"
done
.venv/bin/python -m src.analysis.diversity_curves results/diversity/Games/think_rolloutbeam_hash
```

训练日志在 `logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_hash.log`。
同目录的 `*_interdiv_metrics.jsonl` 记录每步的正确性、多样性和总 reward，
可以用 `make games-sidreasoner-reward-curves ARGS="--components --metrics logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_hash_interdiv_metrics.jsonl --out results/sidreasoner/Games/figures/hash_rewards.png"` 绘图。
配置了 `rl.artifacts` 时，合并和 think sweep 可直接使用配置中的路径。

## Stage 1/2 教师语料（gpt-6-luna）

论文使用 GPT-4o-mini。生成脚本从官方的
[`cases of data and prompts.md`](https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/cases%20of%20data%20and%20prompts.md#part-2--prompts-for-corpus-enrichment)
读取四段生成提示词。默认读取相邻 `../SIDReasoner` 仓库中的文件，也可用 `--prompts-file` 指定本地路径。

先将网关签发的模型 API Key 导出为 `SIDREASONER_TEACHER_API_KEY`。默认网关是
`https://svip.xty.app/v1`。如果密钥来自其他网关，把 `SIDREASONER_TEACHER_BASE_URL` 设为签发站点的 API 地址。

```bash
.venv/bin/pip install openai
.venv/bin/python -m src.data.sidreasoner_teacher --check-api
.venv/bin/python -m src.data.sidreasoner_teacher --dataset games
make games-sidreasoner-sft SIDREASONER_TEACHER=gpt-6-luna
make games-sidreasoner-activation SIDREASONER_TEACHER=gpt-6-luna
```

`--check-api` 只发送一次简短的 `gpt-6-luna` 请求。若仍返回 401，请在该网关确认密钥已启用、未过期且有可用额度。
支持 `games`、`office`、`industrial`。可用 `--limit 2` 生成独立的预览文件，
用 `--corpus items` 或 `--corpus sequences` 单独生成其中一类，或用 `--workers` 调整并发数。
中断后重跑同一命令会复用已缓存的回复。

每个通过校验的回复都会写入 `index/.<Category>.gpt-6-luna.sqlite3`。
请保留缓存，并使用原来的网关地址、提示词和输入数据续跑。个别样本重试后仍无法通过校验时，
生成器会报告其行号和阶段，继续处理其他样本。该语料全部完成后才会写出正式文件。

```bash
.venv/bin/python -m src.data.sidreasoner_teacher --dataset games --status
.venv/bin/python -m src.data.sidreasoner_teacher --dataset games --list-pending > games-pending.csv
set -o pipefail
.venv/bin/python -m src.data.sidreasoner_teacher --dataset games 2>&1 | tee -a games-teacher.log
```

两个查询命令无需 API Key。待补清单中的 `row` 从 1 开始，`missing_step` 表示该行的第一个未完成阶段。

生成文件位于 `data/raw/Amazon/index/`，与官方语料并列，文件名包含 `.gpt-6-luna.<SID 映射指纹>`。
Stage 1 读取物品增强 JSON 和用户叙事 CSV，Stage 2 读取同一 CSV 的 `reasoning_path`。
训练默认选择 `official`，也可在 `config/sidreasoner.py` 中设置 `data.teacher`。
Luna 的默认训练目录带 `_gpt-6-luna` 后缀，Stage 2 默认接对应的 Stage 1 checkpoint。
只替换 Stage 2 语料时，可用 `training.activation.base_model` 指定已有的 Stage 1 checkpoint。

## SFT 变体: GEM 损失(Stage 1/2, 可选)

Stage 1/2 的 CE 损失换成 [GEM](https://arxiv.org/abs/2408.16673) 熵正则逆 KL
(更多样的冷启动对 Stage 3 RL 探索有利); 评估/早停仍用 CE eval_loss,
产物目录自动加 `_gem` 后缀, 超参在 `config/sidreasoner.py` 的
`training.sft.gem` / `training.activation.gem`:

```bash
make games-sidreasoner-sft-gem           # Stage 1 GEM -> runs/sidreasoner/Video_Games_stage1_sft_gem
make games-sidreasoner-activation-gem    # Stage 2 GEM(默认接 Stage 1 GEM 的 final_checkpoint)
make games-sidreasoner-think MODEL=runs/sidreasoner/Video_Games_stage1_sft_gem/final_checkpoint
#      -> 结果路由到 Games/sft_gem/stage1.json
```

## 评测结果目录结构(两级路由)

结果按 数据集 x 训练变体 自动路由到 `results/sidreasoner/<Dataset>/<variant>/`,
变体从 MODEL 路径后缀推断(`_gem` / `_rolloutbeam` / `_rolloutbeam_div` /
`_bleu` / 无=steprule; 温度>0 加 `_temp`; 自建 SID 加 `_own` 文件后缀):

```bash
make sidreasoner-organize        # 旧版平铺结果一键归档(DRY_RUN=1 预览)
make games-sidreasoner-curves    # 训练曲线: 默认 5 条线, _temp 为 95% CI 带, 金色水平线=论文值
```

## 思考模式评估: 采样解码 + 多 seed 指标(默认)

CoT 采样解码(top_p/温度/seeds 在 `config/sidreasoner.py` 的 `evaluation`
段, `think_temperature=0.0` 恢复贪心), 默认 5 seed 输出
`step_N_summary.json`(均值/标准差/95% CI):

```bash
make games-sidreasoner-metrics                                        # summary 自动打印聚合表
DATASET=games .venv/bin/python -m src.eval.sidreasoner_metrics aggregate \
    --path <单seed文件1>.json,<单seed文件2>.json                       # 手动聚合
# 需要 predict/cot 明细做多样性分析时: evaluation.save_per_seed_results=true
```

## 把玩 (终端对话)

```bash
make games-sidreasoner-chat MODEL=runs/sidreasoner/Video_Games_stage1_sft/final_checkpoint   # /help 查看命令
```

不想从头训练: 下载[官方 checkpoint](https://huggingface.co/SIDReasoner-Models)
后跳过 Stage 1-3, 直接跑 think + metrics。

## Stage 3 前置

```bash
git clone --depth 1 https://github.com/HappyPointer/SIDReasoner ../SIDReasoner   # verl fork
make tmux TARGET=install-rl-env USE_MEGATRON=0 USE_SGLANG=0   # 跳过用不到的 Megatron/sglang
```

启用跨 Query 多样性 reward 时，训练使用的 verl fork 需要转发全局训练步。
若该 fork 尚未包含此改动，从本仓库根目录运行一次：

```bash
git -C "${VERL_HOME:-../SIDReasoner}" apply "$PWD/scripts/sidreasoner/verl_reward_trainer_step.patch"
```

如果 Rollout-Beam 在拼接提示词和推理 token 时遇到 `list` 与 `tuple` 的类型错误，
从本仓库根目录给训练使用的 verl fork 应用兼容补丁。

```bash
git -C "${VERL_HOME:-../SIDReasoner}" apply "$PWD/scripts/sidreasoner/verl_rollout_token_ids.patch"
```

如果通过 `config/sidreasoner.py` 改过 `rl.verl_home`，请使用该路径。
例如从 `global_step_900` 续跑时，第一条新训练 reward 记录的 `step` 是 `901`。

```bash
make games-sidreasoner-rl-beam-niche ARGS="trainer.resume_mode=resume_path trainer.resume_from_path=/path/to/global_step_900"
```

## Stage 3 实验路径与启动确认

在 `config/sidreasoner.py` 中设置 `rl.artifacts.experiment`。其余 `rl.artifacts` 项配置 checkpoint、
FSDP 合并输出、训练与 tmux 日志、Hydra/W&B 数据、配置快照、评测、多样性分析和图表的位置。
路径可以逐项填写，也可以保留含 `{experiment}` 的模板。Reward JSONL 使用已有的
`rl.inter_query_diversity.metrics_path`，留空时保存为训练日志同目录下的 `interdiv_metrics.jsonl`。

例如先把 `rl.inter_query_diversity.ngram_n` 设为 `1`，再为每组设置不同的实验名。

| `td_norm` | `rl.artifacts.experiment` 示例 |
| --- | --- |
| `batch_minmax` | `rolloutbeam_ngram_n1_batch_minmax` |
| `batch_rank` | `rolloutbeam_ngram_n1_batch_rank` |
| `group_minmax` | `rolloutbeam_ngram_n1_group_minmax` |

保留 `{experiment}` 的路径模板会为这三组设置生成不同的目录。在同一份实验配置下依次运行：

```bash
make tmux TARGET=games-sidreasoner-rl-beam-ngram SESSION=train-n1-batch-minmax
make tmux TARGET=games-sidreasoner-merge SESSION=merge-n1-batch-minmax
make tmux TARGET=games-sidreasoner-think-sweep SESSION=eval-n1-batch-minmax
```

每次启动都先在当前终端显示完整路径，输入 `y` 才保存本次配置快照并创建 tmux 会话。
合并模型按 `merged_dir/global_step_N/actor_merged` 保存，评测 sweep 从该目录读取。
`make games-sidreasoner-metrics` 和 RL 指标曲线命令会读取当前实验的评测结果。对其评测 JSON 运行
多样性分析时，输出写入 `diversity_dir`。各次任务使用独立快照，可通过已有的
`CONFIG_SNAPSHOT_SIDREASONER=/path/to/snapshot.py` 选择之前的实验配置。
在同一张多样性图中比较这些实验时，把绘图脚本中的 `subdir` 填为各自的多样性结果目录名。
`experiment=None` 时，直接运行旧命令仍可使用原有路径。

## Stage 3 Reward 曲线

在 [`DEFAULT_SERIES`](src/eval/sidreasoner_reward_curves.py) 中为每条曲线填写 `metrics`（JSONL 相对于仓库根目录的路径）和 `key`（要画的字段）。多份日志可以画在同一张图上。

```bash
make games-sidreasoner-reward-curves
make games-sidreasoner-reward-curves ARGS="--metrics logs/Video_Games/rolloutbeam_niche/interdiv_metrics.jsonl"
```

`--metrics` 临时让所有曲线读取同一份日志，字段仍取各自的 `key`。用 `--out` 指定图片路径。

## Stage 3 奖励变体

三个变体从同一 Stage 2 checkpoint 出发, 产物按实验名后缀完全隔离
(无 / `_rolloutbeam` / `_rolloutbeam_div` / `_bleu`), 可并存 A/B:

```bash
make games-sidreasoner-rl              # StepRule(论文原版): 采样 SID 0.25/0.5/1.0 步进分 + 0.1 格式分
make games-sidreasoner-rl-beam         # Rollout-Beam: CoT 后 beam K 个候选的匹配 code 数最大值
make games-sidreasoner-rl-beam-div     # 再乘 OneReason R_div(候选首层 code 去重度)
make games-sidreasoner-user-embed      # (bleu 前置)SASRec 用户向量离线缓存 -> runs/sidreasoner/user_embed/
make games-sidreasoner-rl-bleu         # 跨 Query CoT 多样性: R + lambda*I*clip(gamma^T*TD, 0, sigma)
make games-sidreasoner-rl-beam-llmjudge  # 同上, TD = 1 - LLM-Judge 语义相似度(见下)

# 探针
make games-sidreasoner-rollout-cache   # Stage 2 测试集每个 query 保存 16 条 rollout 和 beam
make games-sidreasoner-reward-probe ARGS="--diversity ngram --correctness rollout-beam"
make games-sidreasoner-reward-probe-mini ARGS="--diversity llmjudge --correctness rollout-beam"

# 评估(目录名对应 think_rolloutbeam / think_rolloutbeam_div / think_bleu)
make games-sidreasoner-think MODEL=checkpoints/RecRL_Reasoning/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam/global_step_100/actor_merged
```

- Mini probe 固定随机抽取缓存中约 1/10 的 query，保留各自的全部 rollout，按原批大小重组后重新找邻居。默认报告文件名带 `_mini`。
- Rollout-Beam 系需要修改版 verl fork(rollout 侧 beam search 基建), 校验:
  `grep -n sid_beam_size ../SIDReasoner/verl/trainer/config/rollout/rollout.yaml`
  等三条 grep 有输出即就绪, 普通 Stage 3 不受影响。
- beam 参数: `rl.sid_beam_size`(K, >1)/ `sid_length`(L); beam-div 另有
  `reward_kwargs.div_level`(默认 1 = 首层); beam 集中导致 R_div 全零时增大 K。
- 多样性变体: 正确性 reward(StepRule / Rollout-Beam)与多样性 reward(BLEU /
  n-gram / LLM-Judge)解耦, 通过 `COMBINE=add|mul` 合并; 参数在
  `rl.inter_query_diversity`, 详见 `docs/sidreasoner_inter_query_diversity.md`;
  默认关闭, 不影响其他 target。
- 自定义奖励: 继承 `BaseSidReward` 注册到 `src/reward/sid_rewards/`(见
  `tests/test_sid_rewards.py`), `reward_kwargs.reward_type` 显式指定即可,
  无需改 trainer。单测: `.venv/bin/python -m pytest tests/ -v`。

## LLM-Judge 多样性 reward

Python 通过匹配完整 SID 判定引用位置（`position`）。同一个 vLLM 服务通过两个英文 few-shot
prompt 分别判断物品关系（`relation`）和偏好推断结构（`profile`）。同一批次中相同的历史和 CoT
共享三个分类结果，每条 CoT 向 Judge 发两次请求。
Python 在内存中查表得到每个配对的 0–4 分，`sim = mean/4`，`TD = 1 - sim`。

```bash
# 1) 离线用户向量(若已生成可跳过)
make games-sidreasoner-user-embed

# 2) 生成 Stage 2 rollout 缓存（已有缓存可跳过），再运行探针
CUDA_VISIBLE_DEVICES=0 make games-sidreasoner-rollout-cache
CUDA_VISIBLE_DEVICES=0 make games-sidreasoner-reward-probe ARGS="--diversity llmjudge --correctness rollout-beam"

# 用同一模型对测试集的十分之一跑 mini-probe
CUDA_VISIBLE_DEVICES=0 make games-sidreasoner-reward-probe-mini \
  ARGS="--diversity llmjudge --correctness rollout-beam"

# 3) 探针结束后运行 Stage 3 RL（Rollout-Beam x LLM-Judge 多样性）
CUDA_VISIBLE_DEVICES=0 make games-sidreasoner-rl-beam-llmjudge

# 让 Stage 3 使用 Stage 1 SFT checkpoint 作为 Judge
CUDA_VISIBLE_DEVICES=0 JUDGE_MODEL=SIDReasoner-Stage1 make games-sidreasoner-rl-beam-llmjudge
```

- 上述 Make 入口为探针或训练各托管一个同卡 Judge，默认加载 `../Qwen3-8B`。运行任一入口时可设置
  `JUDGE_MODEL=Qwen3-1.7B`，使用 `model.base_model` 配置的基础模型。
  可用 `JUDGE_MODEL_PATH` 指定权重目录。探针用 CPU 计算 beam 正确性分和邻居。
- vLLM 请求使用 `enable_thinking=false` 和 temperature=0。两个 prompt 共用一个并发上限。
- `JUDGE_URL` 指定外部 Judge，`JUDGE_AUTOSTART=0` 使用配置中的地址。`JUDGE_MODEL`
  是服务模型名。托管模式可用 `JUDGE_MEMORY_GIB`、`JUDGE_MAX_MODEL_LEN` 和
  `JUDGE_CONCURRENCY` 覆盖 Judge 的预算、上下文上限和并发。
- 托管训练中，`JUDGE_MODEL=SIDReasoner-Stage1` 按当前数据集及 SID 集选择 Stage 1 SFT
  checkpoint。默认实验名以 `_rolloutbeam_llmjudge_stage1` 结尾，显式配置了
  `rl.artifacts.experiment` 时使用该配置。
- `--judge-model-path` 适用于全量与 mini probe，覆盖默认目录时用目录名作为默认服务模型名，
  报告在 `meta.settings.diversity.judge_model_path` 记录权重路径。
- `--judge-stage1` 使用当前数据集及 SID 集对应的 Stage 1 SFT checkpoint。Games 对照实验可另存报告。
  ```bash
  CUDA_VISIBLE_DEVICES=0 make games-sidreasoner-reward-probe-mini \
    ARGS="--diversity llmjudge --correctness rollout-beam --judge-stage1 --out results/reward_probe/Video_Games_stage2_test_rollout-beam_llmjudge_stage1_mini.json"
  ```
- 任一端的 Judge 回复解析失败时，该配对全维回退到 2 分。训练日志 `judge_calls` 和
  `judge_fallback` 按批次内去重的 CoT 计数。探针另报逐维请求和解析统计、逐对分数
  分布，以及至少有两个成功评分邻居的 rollout 的相似度统计。`position` 的请求数为 0。探针参数与 JSON 指标见
  [离线 reward 探针](docs/sidreasoner_inter_query_diversity.md#7-离线-reward-探针)。

### A800 80 GiB 的单卡起步预算

| 阶段 | Judge 预算 | Judge 上下文 / 并发上限 | Stage 3 显存参数 |
| --- | ---: | --- | --- |
| 已有缓存的离线探针 | 40 GiB | 4,096 / 64 | — |
| Stage 3，Qwen3-8B Judge | 22 GiB | 4,096 / 16 | rollout 预算 0.25（20 GiB） |
| Stage 3，Qwen3-1.7B 或 Stage 1 Judge | 14 GiB | 16,384 / 16 | rollout 预算 0.35（28 GiB） |

Stage 3 每批 256 个 query、每个 query 16 条 rollout。rollout 最多 96 条活动序列，actor、old log-prob
和 ref 的 micro-batch 各最多 8,192 tokens。Qwen3-8B 的 BF16 权重约 15.26 GiB。Judge 的实际并发
取决于请求长度与可用 KV cache。

训练的 FP32 actor 权重、梯度和 AdamW 两份状态约 25.65 GiB。将其与 22 GiB Judge
和 20 GiB rollout 预算相加，按 79.25 GiB 空闲量计算留出约 11.60 GiB。这个差额用于
训练激活、权重同步和运行时工作区等开销。训练 rollout 结束后会休眠并释放显存，实际高水位
需在目标节点跑完一次真实 optimizer update 后确认。

```bash
# 用原批量跑一个完整训练步，覆盖 AdamW 首次分配优化器状态
CUDA_VISIBLE_DEVICES=0 make games-sidreasoner-rl-beam-llmjudge \
  ARGS="trainer.total_training_steps=1 trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1"
```

提高吞吐时，可按 `nvidia-smi` 记录的整卡显存高水位，逐次增大 rollout 活动序列数或
训练 micro-batch 的 token 上限。分别调节这两项，便于确认峰值来自 rollout 还是更新。

# 4. 自建 SID(独立训练 RQ-VAE)

```bash
make games-rqvae            # embed(BGE) -> train(RQ-VAE) -> apply(替换官方 SID) 三步连跑
make games-rqvae-embed      # ① item 文本 -> BGE 向量, 缓存 runs/rqvae/<C>/embeddings.npy
make games-rqvae-train      # ② 3 层残差 VQ(各 256 code), 产物 index.own.json
make games-rqvae-apply      # ③ 备份官方原件并替换 data/raw/Amazon 下 4 处 SID 文件
```

- 超参与质量报告: `config/rqvae.py`、`runs/rqvae/<C>/report.json`
  (码本利用率/碰撞率/与官方重叠)。
- 已知差异: 自建碰撞多于官方(BGE 对近重复 title 聚类紧, 消费端原生支持
  一 SID 多 item); 重建 RL parquet 历史更短(基于截断 10 的 CSV)。

# 5. SID 数据流与切换(官方 vs 自建)

SID 经 4 处文件进入下游(代码零耦合): `index/<C>.index.json`(item->SID 表,
SidTable/词表扩展/评估)、`{train,valid,test}/<C>_5_*.csv`(SFT/RL parquet/
评估)、`info/<C>_5_*.txt`(前缀 trie、Stage 3 reward 合法 SID 表)、
`rec_reasoning_verl/<C>/*.parquet`(Stage 3 GRPO)。SASRec/Caser/GRU4Rec
只用 item_id, 不受影响。

```bash
DATASET=games SID=official make games-sid-switch   # 切到官方 SID
DATASET=games SID=own     make games-sid-switch   # 切回自建 SID
```

- 两套快照: `data/raw_official_backup/` / `data/raw_own_backup/`, 往返无损,
  切完自动 `load_bundle` 验证; 快照不齐时 `SID_SET=own|official` 显式声明。
- 输出自动隔离: own 时训练目录/结果文件名加 `_own` 后缀, 与 official 互不覆盖。
- 旧 SID 的 checkpoint 不可跨 SID 集评估, 需按当前 SID 重训。

# 6. 思维链多样性分析(SIDReasoner)

输入一份思考模式评测 JSON(逐条记录含 `cot` 字段; `_summary.json` 不可用,
需 `save_per_seed_results=true`), 输出镜像路由的分析 JSON:
`results/sidreasoner/Games/think_steprule/step_100.json`
-> `results/diversity/Games/think_steprule/step_100.json`:

```bash
.venv/bin/python -m src.analysis.diversity_analysis results/sidreasoner/Games/think_steprule/step_1900.json
INPUT=<同上路径> PAIR_CAP=2000 DEVICE=cuda make games-diversity-analyze   # 等价
```

统计: TF-IDF/bigram 频率、TTR/熵(含/去停用词)、完全重复率、成对余弦与
Jaccard、首句模板集中度、gzip 压缩率、最相似样本对 Top-3(text=剔除 SID /
raw=保留 SID 双视角)。早期结论: 多样性坍缩发生在 Stage 2 SFT 并延续到 RL。

传入数据集目录，即可在同一张图上比较不同 reward 的多样性指标随 step 的变化。

```bash
.venv/bin/python -m src.analysis.diversity_curves results/diversity/Games
```

[`DEFAULT_SERIES`](src/analysis/diversity_curves.py) 中每条曲线用 `subdir` 指定实验目录，
用 `key` 指定指标。默认比较 `think_rolloutbeam`、`think_rolloutbeam_ngram` 和 `think_rolloutbeam_hash` 的文本成对余弦相似度
和 3-gram Jaccard 相似度均值。直接传入单个实验目录时，每个已配置指标只绘制一次。
配置了 `rl.artifacts` 的实验使用 `figures_dir`，旧结果目录默认输出 `diversity_curves.png`。
可用 `--out` 指定图片路径。
