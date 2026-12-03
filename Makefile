PY ?= .venv/bin/python
PIP := .venv/bin/pip
HF := .venv/bin/huggingface-cli

# pip 统一走清华镜像; 换源用 PIP_INDEX_URL=..., 置空恢复官方源
PIP_INDEX_URL ?= https://pypi.tuna.tsinghua.edu.cn/simple
PIP_FLAGS := $(if $(PIP_INDEX_URL),--index-url "$(PIP_INDEX_URL)",)

# 用户手动指定的 GPU(为空表示未指定)。SIDReasoner 的多卡脚本
# 据此区分: 非空则严格使用指定卡, 为空则自动挑选空闲卡。
SIDR_GPUS := $(CUDA_VISIBLE_DEVICES)
# 仅当 CUDA_VISIBLE_DEVICES 由用户显式设置时才向 tmux 内层转发
# (shell 前缀 CUDA_VISIBLE_DEVICES=0 make ... 的 origin 是 environment,
#  make 参数 make ... CUDA_VISIBLE_DEVICES=0 的 origin 是 command line;
#  两者都算显式指定。本 Makefile 自动选卡后 export 的值 origin 为 file,
#  不会被误判为显式指定)
CVD_CMDLINE := $(if $(filter environment command line,$(origin CUDA_VISIBLE_DEVICES)),$(CUDA_VISIBLE_DEVICES),)

ifdef CUDA_VISIBLE_DEVICES
GPU := $(CUDA_VISIBLE_DEVICES)
else
GPU := $(shell nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
	| awk -F', *' '$$2 < 1000 && $$3 < 10 {print $$2, $$1}' \
	| sort -n | head -n 1 | awk '{print $$2}')
endif

ifneq ($(strip $(GPU)),)
$(info >>> 使用 GPU $(GPU))
export CUDA_DEVICE_ORDER = PCI_BUS_ID
export CUDA_VISIBLE_DEVICES = $(GPU)
else
MPS_OK := $(shell $(PY) -c "import sys, torch; sys.exit(0 if torch.backends.mps.is_available() else 1)" 2>/dev/null && echo yes)
ifneq ($(strip $(MPS_OK)),)
$(info >>> 未找到空闲 GPU，使用 Apple MPS)
else
$(warning 未找到 GPU/MPS，回退到 CPU 运行（训练速度会明显变慢）；GPU 服务器上可手动指定：make <target> CUDA_VISIBLE_DEVICES=N)
endif
endif

.PHONY: setup download-model install-vllm install-rl-env smoke tmux \
	games-sasrec office-sasrec industrial-sasrec \
	games-sasrec-mini office-sasrec-mini industrial-sasrec-mini \
	games-tiger office-tiger industrial-tiger \
	games-caser office-caser industrial-caser \
	games-gru4rec office-gru4rec industrial-gru4rec \
	$(foreach dataset,games office industrial,$(addprefix $(dataset)-gainreason,-teacher -itemic -activation -rl -eval) $(dataset)-gainreason) \
	games-sidreasoner-sft office-sidreasoner-sft industrial-sidreasoner-sft \
	games-sidreasoner-activation office-sidreasoner-activation industrial-sidreasoner-activation \
	games-sidreasoner-sft-gem office-sidreasoner-sft-gem industrial-sidreasoner-sft-gem \
	games-sidreasoner-activation-gem office-sidreasoner-activation-gem industrial-sidreasoner-activation-gem \
	games-sidreasoner-rl office-sidreasoner-rl industrial-sidreasoner-rl \
	games-sidreasoner-rl-beam office-sidreasoner-rl-beam industrial-sidreasoner-rl-beam \
	games-sidreasoner-rl-beam-div office-sidreasoner-rl-beam-div industrial-sidreasoner-rl-beam-div \
	games-sidreasoner-eval office-sidreasoner-eval industrial-sidreasoner-eval \
	games-sidreasoner-think office-sidreasoner-think industrial-sidreasoner-think \
	games-sidreasoner-think-sweep office-sidreasoner-think-sweep industrial-sidreasoner-think-sweep \
	games-sidreasoner-metrics office-sidreasoner-metrics industrial-sidreasoner-metrics \
	games-sidreasoner-merge office-sidreasoner-merge industrial-sidreasoner-merge \
	games-sidreasoner-rl-data office-sidreasoner-rl-data industrial-sidreasoner-rl-data \
	games-sidreasoner-chat office-sidreasoner-chat industrial-sidreasoner-chat \
	games-sidreasoner-curves office-sidreasoner-curves industrial-sidreasoner-curves \
	games-sidreasoner-rl-bleu office-sidreasoner-rl-bleu industrial-sidreasoner-rl-bleu \
	games-sidreasoner-rl-ngram office-sidreasoner-rl-ngram industrial-sidreasoner-rl-ngram \
	games-sidreasoner-rl-beam-bleu office-sidreasoner-rl-beam-bleu industrial-sidreasoner-rl-beam-bleu \
	games-sidreasoner-rl-beam-ngram office-sidreasoner-rl-beam-ngram industrial-sidreasoner-rl-beam-ngram \
	games-sidreasoner-rl-beam-llmjudge office-sidreasoner-rl-beam-llmjudge industrial-sidreasoner-rl-beam-llmjudge \
	games-sidreasoner-rl-beam-niche office-sidreasoner-rl-beam-niche industrial-sidreasoner-rl-beam-niche \
	games-sidreasoner-rl-beam-hash office-sidreasoner-rl-beam-hash industrial-sidreasoner-rl-beam-hash \
	games-sidreasoner-niche-data office-sidreasoner-niche-data industrial-sidreasoner-niche-data \
	games-sidreasoner-rl-div office-sidreasoner-rl-div industrial-sidreasoner-rl-div \
	games-sidreasoner-user-embed office-sidreasoner-user-embed industrial-sidreasoner-user-embed \
	games-sidreasoner-rollout-cache office-sidreasoner-rollout-cache industrial-sidreasoner-rollout-cache \
	games-sidreasoner-reward-probe office-sidreasoner-reward-probe industrial-sidreasoner-reward-probe \
	games-sidreasoner-reward-probe-mini office-sidreasoner-reward-probe-mini industrial-sidreasoner-reward-probe-mini \
	games-sidreasoner-reward-curves office-sidreasoner-reward-curves industrial-sidreasoner-reward-curves \
	sidreasoner-organize \
	games-rqvae office-rqvae industrial-rqvae \
	games-rqvae-embed office-rqvae-embed industrial-rqvae-embed \
	games-rqvae-train office-rqvae-train industrial-rqvae-train \
	games-rqvae-apply office-rqvae-apply industrial-rqvae-apply \
	games-sid-switch office-sid-switch industrial-sid-switch \
	games-diversity-analyze office-diversity-analyze industrial-diversity-analyze

# HF 家族按官方 install_vllm_sglang_mcore.sh 时代(2025-04, 与 vllm 0.8.5
# 配套)整族钉死: 5.x 移除了 AutoModelForVision2Seq 等, 单独放宽会连锁报错
setup:
	$(PIP) install $(PIP_FLAGS) torch
	$(PIP) install $(PIP_FLAGS) "transformers==4.51.3" "tokenizers==0.21.1" "huggingface-hub==0.30.2" \
	    "datasets==3.5.1" "accelerate==1.6.0" "peft==0.15.0" \
	    pandas numpy pyyaml tqdm wandb matplotlib

download-model:
	env HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 hf download Qwen/Qwen3-1.7B --local-dir ../Qwen3-1.7B

install-vllm:
	$(PIP) install $(PIP_FLAGS) vllm

install-rl-env:
	bash scripts/sidreasoner/install_rl_env.sh

# 在 tmux 会话中后台运行其他目标(断开 SSH 后服务器上继续执行):
#   make tmux TARGET=games-sidreasoner-sft [SESSION=sft]
# GPU 与直接运行相同: 未显式指定时由各脚本自动挑选空闲卡
# (外层 make 的自动选卡不转发, 避免内层误判为单卡指定)。
tmux:
	@test -n "$(TARGET)" || { echo "用法: make tmux TARGET=<目标> [SESSION=<会话名>]"; exit 1; }
	PY="$(PY)" CUDA_VISIBLE_DEVICES="$(CVD_CMDLINE)" bash scripts/run_in_tmux.sh "$(TARGET)" "$(SESSION)"

games-sasrec:
	DATASET=games $(PY) -m src.train.sasrec

office-sasrec:
	DATASET=office $(PY) -m src.train.sasrec

games-sasrec-mini:
	DATASET=games $(PY) -m src.train.sasrec_mini

office-sasrec-mini:
	DATASET=office $(PY) -m src.train.sasrec_mini

games-tiger:
	DATASET=games $(PY) -m src.train.tiger

office-tiger:
	DATASET=office $(PY) -m src.train.tiger

games-caser:
	DATASET=games $(PY) -m src.train.caser

office-caser:
	DATASET=office $(PY) -m src.train.caser

industrial-sasrec:
	DATASET=industrial $(PY) -m src.train.sasrec

industrial-sasrec-mini:
	DATASET=industrial $(PY) -m src.train.sasrec_mini

industrial-tiger:
	DATASET=industrial $(PY) -m src.train.tiger

industrial-caser:
	DATASET=industrial $(PY) -m src.train.caser

games-gru4rec:
	DATASET=games $(PY) -m src.train.gru4rec

office-gru4rec:
	DATASET=office $(PY) -m src.train.gru4rec

industrial-gru4rec:
	DATASET=industrial $(PY) -m src.train.gru4rec

define GAINREASON_TARGET
$(1)-gainreason:
	DATASET=$(1) PY="$(PY)" bash scripts/gainreason/run.sh all

$(foreach step,teacher itemic activation rl eval,$(1)-gainreason-$(step)):
	DATASET=$(1) PY="$(PY)" bash scripts/gainreason/run.sh $$(patsubst $(1)-gainreason-%,%,$$@)
endef

$(foreach dataset,games office industrial,$(eval $(call GAINREASON_TARGET,$(dataset))))

# SIDReasoner: 目标名 <dataset>-sidreasoner-<step>
#   sft / activation / rl / eval  -> scripts/sidreasoner/<step>.sh
#   sft-gem / activation-gem      -> Stage 1/2 的 GEM 损失变体
#                                    (sft_gem.sh / activation_gem.sh,
#                                    产物目录自动加 _gem 后缀)
#   rl-beam                       -> rl.sh 的 Rollout-Beam reward 变体(rl_beam.sh)
#   rl-beam-div                   -> 再乘 OneReason R_div 的变体(rl_beam_div.sh)
#   think / rl-data               -> 直接调 python 模块(MODEL= 可覆盖待评模型)
#   metrics                       -> 对最新 think 结果计算 HR@K / NDCG@K
#   merge                         -> 合并 Stage 3 的 FSDP 分片 checkpoint
#                                    (rl-beam 产物用 RL_SUFFIX=_rolloutbeam,
#                                     rl-beam-div 用 RL_SUFFIX=_rolloutbeam_div)
define SIDREASONER_TARGET
$(1)-sidreasoner-$(3):
	DATASET=$(1) CUDA_VISIBLE_DEVICES="$(SIDR_GPUS)" bash scripts/sidreasoner/$(2).sh
endef

define SIDREASONER_PY_TARGET
$(1)-sidreasoner-$(3):
	DATASET=$(1) MODEL=$$$${MODEL:-} $(PY) -m $(2)
endef

define SIDREASONER_METRICS_TARGET
$(1)-sidreasoner-metrics:
	@R="$$$${RESULT:-}"; \
	if [ -z "$$$${R}" ]; then \
		D=$$$$($(PY) -m src.train.sidreasoner_artifacts $(1) path evaluation_dir) || exit 1; \
		if [ -n "$$$${D}" ]; then \
			R=$$$$(ls -t "$$$${D}"/*.json 2>/dev/null | grep -v '_seed[0-9]*\.json$$$$' | head -n 1); \
		fi; \
		if [ -z "$$$${R}" ]; then \
			R=$$$$(ls -t results/sidreasoner/$(3)/think_*/*.json results/sidreasoner/$(3)/sft*/*.json 2>/dev/null | grep -v '_seed' | head -n 1); \
		fi; \
	fi; \
	if [ -z "$$$${R}" ]; then \
		echo "未找到评测结果，先运行 make $(1)-sidreasoner-think"; \
		exit 1; \
	fi; \
	echo "metrics: $$$${R}"; \
	DATASET=$(1) $(PY) -m src.eval.sidreasoner_metrics calc --path "$$$${R}"
endef

# 一次性整理: 把旧版平铺在 results/sidreasoner/ 下的结果按新两级目录归档
# (数据集从文件名推断; 加 DRY_RUN=1 只看不搬)
sidreasoner-organize:
	DRY_RUN="$$$${DRY_RUN:-0}" $(PY) scripts/sidreasoner/organize_results.py

define SIDREASONER_MERGE_TARGET
$(1)-sidreasoner-merge:
	DATASET=$(1) PY="$(PY)" EVAL_INTERVAL="$$$${EVAL_INTERVAL:-100}" bash scripts/sidreasoner/merge_ckpt_all.sh

$(1)-sidreasoner-think-sweep:
	DATASET=$(1) PY="$(PY)" CUDA_VISIBLE_DEVICES="$(SIDR_GPUS)" bash scripts/sidreasoner/think_sweep.sh
endef

$(eval $(call SIDREASONER_TARGET,games,sft,sft))
$(eval $(call SIDREASONER_TARGET,office,sft,sft))
$(eval $(call SIDREASONER_TARGET,industrial,sft,sft))
$(eval $(call SIDREASONER_TARGET,games,activation,activation))
$(eval $(call SIDREASONER_TARGET,office,activation,activation))
$(eval $(call SIDREASONER_TARGET,industrial,activation,activation))
$(eval $(call SIDREASONER_TARGET,games,sft_gem,sft-gem))
$(eval $(call SIDREASONER_TARGET,office,sft_gem,sft-gem))
$(eval $(call SIDREASONER_TARGET,industrial,sft_gem,sft-gem))
$(eval $(call SIDREASONER_TARGET,games,activation_gem,activation-gem))
$(eval $(call SIDREASONER_TARGET,office,activation_gem,activation-gem))
$(eval $(call SIDREASONER_TARGET,industrial,activation_gem,activation-gem))
$(eval $(call SIDREASONER_TARGET,games,rl,rl))
$(eval $(call SIDREASONER_TARGET,office,rl,rl))
$(eval $(call SIDREASONER_TARGET,industrial,rl,rl))
$(eval $(call SIDREASONER_TARGET,games,rl_beam,rl-beam))
$(eval $(call SIDREASONER_TARGET,office,rl_beam,rl-beam))
$(eval $(call SIDREASONER_TARGET,industrial,rl_beam,rl-beam))
$(eval $(call SIDREASONER_TARGET,games,rl_beam_div,rl-beam-div))
$(eval $(call SIDREASONER_TARGET,office,rl_beam_div,rl-beam-div))
$(eval $(call SIDREASONER_TARGET,industrial,rl_beam_div,rl-beam-div))
$(eval $(call SIDREASONER_TARGET,games,eval,eval))
$(eval $(call SIDREASONER_TARGET,office,eval,eval))
$(eval $(call SIDREASONER_TARGET,industrial,eval,eval))

$(eval $(call SIDREASONER_PY_TARGET,games,src.eval.sidreasoner_eval_think,think))
$(eval $(call SIDREASONER_PY_TARGET,office,src.eval.sidreasoner_eval_think,think))
$(eval $(call SIDREASONER_PY_TARGET,industrial,src.eval.sidreasoner_eval_think,think))
$(eval $(call SIDREASONER_PY_TARGET,games,src.data.sidreasoner_rl_data,rl-data))
$(eval $(call SIDREASONER_PY_TARGET,office,src.data.sidreasoner_rl_data,rl-data))
$(eval $(call SIDREASONER_PY_TARGET,industrial,src.data.sidreasoner_rl_data,rl-data))

# 跨 Query 多样性奖励的离线 User Embedding 提取(ENCODER= 可覆盖
# config 的 user_encoder_type; 产物 runs/sidreasoner/user_embed/*.npz)
define SIDREASONER_USER_EMBED_TARGET
$(1)-sidreasoner-user-embed:
	DATASET=$(1) bash scripts/sidreasoner/user_embed.sh
endef
$(eval $(call SIDREASONER_USER_EMBED_TARGET,games))
$(eval $(call SIDREASONER_USER_EMBED_TARGET,office))
$(eval $(call SIDREASONER_USER_EMBED_TARGET,industrial))

# Stage 3 RL + 跨 Query CoT 多样性奖励(rl_bleu.sh = INTER_DIV=1 的 rl.sh;
# 需先 make <dataset>-sidreasoner-user-embed)
define SIDREASONER_TARGET_BLEU
$(1)-sidreasoner-rl-bleu:
	DATASET=$(1) CUDA_VISIBLE_DEVICES="$(SIDR_GPUS)" bash scripts/sidreasoner/rl_bleu.sh
endef
$(eval $(call SIDREASONER_TARGET_BLEU,games))
$(eval $(call SIDREASONER_TARGET_BLEU,office))
$(eval $(call SIDREASONER_TARGET_BLEU,industrial))

# Stage 3 RL + 跨 Query CoT 多样性(n-gram Jaccard 版; 前置同 rl-bleu)
define SIDREASONER_TARGET_NGRAM
$(1)-sidreasoner-rl-ngram:
	DATASET=$(1) CUDA_VISIBLE_DEVICES="$(SIDR_GPUS)" bash scripts/sidreasoner/rl_ngram.sh
endef
$(eval $(call SIDREASONER_TARGET_NGRAM,games))
$(eval $(call SIDREASONER_TARGET_NGRAM,office))
$(eval $(call SIDREASONER_TARGET_NGRAM,industrial))

# Stage 3 RL: Rollout-Beam 正确性 reward + 多样性(Hash 无需 User Embedding)
define SIDREASONER_TARGET_BEAM_DIV
$(1)-sidreasoner-$(3):
	DATASET=$(1) CUDA_VISIBLE_DEVICES="$(SIDR_GPUS)" bash scripts/sidreasoner/rl_beam_$(2).sh $$$${ARGS:-}
endef
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,games,bleu,rl-beam-bleu))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,office,bleu,rl-beam-bleu))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,industrial,bleu,rl-beam-bleu))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,games,ngram,rl-beam-ngram))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,office,ngram,rl-beam-ngram))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,industrial,ngram,rl-beam-ngram))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,games,llmjudge,rl-beam-llmjudge))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,office,llmjudge,rl-beam-llmjudge))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,industrial,llmjudge,rl-beam-llmjudge))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,games,niche,rl-beam-niche))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,office,niche,rl-beam-niche))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,industrial,niche,rl-beam-niche))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,games,hash,rl-beam-hash))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,office,hash,rl-beam-hash))
$(eval $(call SIDREASONER_TARGET_BEAM_DIV,industrial,hash,rl-beam-hash))

# Niche(小众物品)多样性奖励的离线预处理: 物品流行度/niche 字典 +
# CoT 语料词频(df/BM25 idf/SIF 词向量/自动域内停用词)。
# 产物 data/raw/Amazon/niche/<Category>/(similarity="niche" 前置)
define SIDREASONER_NICHE_DATA_TARGET
$(1)-sidreasoner-niche-data:
	DATASET=$(1) HF_ENDPOINT=$$$${HF_ENDPOINT:-https://hf-mirror.com} HF_HUB_DISABLE_XET=1 $(PY) -m src.data.sidreasoner_niche_preprocess
endef
$(eval $(call SIDREASONER_NICHE_DATA_TARGET,games))
$(eval $(call SIDREASONER_NICHE_DATA_TARGET,office))
$(eval $(call SIDREASONER_NICHE_DATA_TARGET,industrial))

# Stage 3 RL 通用入口: CORR=steprule|beam|beam-div, DIV=bleu|ngram|llmjudge|hash|none,
# COMBINE=add|mul(默认取 config); 例:
#   make games-sidreasoner-rl-div CORR=beam DIV=ngram COMBINE=mul
define SIDREASONER_TARGET_DIV
$(1)-sidreasoner-rl-div:
	DATASET=$(1) CUDA_VISIBLE_DEVICES="$(SIDR_GPUS)" CORR=$$$${CORR:-steprule} DIV=$$$${DIV:-bleu} COMBINE=$$$${COMBINE:-} bash scripts/sidreasoner/rl_div.sh
endef
$(eval $(call SIDREASONER_TARGET_DIV,games))
$(eval $(call SIDREASONER_TARGET_DIV,office))
$(eval $(call SIDREASONER_TARGET_DIV,industrial))

# Stage 3 RL 训练曲线(需 .venv 内安装 matplotlib: .venv/bin/pip install matplotlib)
define SIDREASONER_CURVES_TARGET
$(1)-sidreasoner-curves:
	DATASET=$(1) $(PY) -m src.eval.sidreasoner_rl_curves $$$${ARGS:---all}
endef

$(eval $(call SIDREASONER_CURVES_TARGET,games))
$(eval $(call SIDREASONER_CURVES_TARGET,office))
$(eval $(call SIDREASONER_CURVES_TARGET,industrial))

# Stage 2 测试 rollout 缓存与离线 reward 探针
define SIDREASONER_REWARD_PROBE_TARGET
$(1)-sidreasoner-rollout-cache:
	DATASET=$(1) $(PY) -m src.eval.sidreasoner_rollout_cache $$$${ARGS:-}

$(1)-sidreasoner-reward-probe:
	DATASET=$(1) JUDGE_AUTOSTART="$$$${JUDGE_AUTOSTART:-1}" $(PY) -m src.eval.sidreasoner_reward_probe $$$${ARGS:-}

$(1)-sidreasoner-reward-probe-mini:
	DATASET=$(1) JUDGE_AUTOSTART="$$$${JUDGE_AUTOSTART:-1}" $(PY) -m src.eval.sidreasoner_reward_mini_probe $$$${ARGS:-}
endef
$(eval $(call SIDREASONER_REWARD_PROBE_TARGET,games))
$(eval $(call SIDREASONER_REWARD_PROBE_TARGET,office))
$(eval $(call SIDREASONER_REWARD_PROBE_TARGET,industrial))

# Stage 3 reward 曲线。为 DEFAULT_SERIES 中每条曲线填写 JSONL 的仓库相对路径。
# 可用 ARGS="--metrics logs/xxx_interdiv_metrics.jsonl" 临时指定同一个 JSONL。
define SIDREASONER_REWARD_CURVES_TARGET
$(1)-sidreasoner-reward-curves:
	DATASET=$(1) $(PY) -m src.eval.sidreasoner_reward_curves $$$${ARGS:-}
endef
$(eval $(call SIDREASONER_REWARD_CURVES_TARGET,games))
$(eval $(call SIDREASONER_REWARD_CURVES_TARGET,office))
$(eval $(call SIDREASONER_REWARD_CURVES_TARGET,industrial))

$(eval $(call SIDREASONER_METRICS_TARGET,games,Video_Games,Games))
$(eval $(call SIDREASONER_METRICS_TARGET,office,Office_Products,Office))
$(eval $(call SIDREASONER_METRICS_TARGET,industrial,Industrial_and_Scientific,Industrial))

$(eval $(call SIDREASONER_MERGE_TARGET,games,Video_Games))
$(eval $(call SIDREASONER_MERGE_TARGET,office,Office_Products))
$(eval $(call SIDREASONER_MERGE_TARGET,industrial,Industrial_and_Scientific))

# 终端把玩三阶段 checkpoint(Mac/服务器均可, checkpoint 拷贝见 README)
define SIDREASONER_CHAT_TARGET
$(1)-sidreasoner-chat:
	DATASET=$(1) MODEL=$$$${MODEL:?需要 MODEL=<checkpoint路径>} $(PY) -m src.eval.sidreasoner_chat $$$${ARGS:-}
endef

$(eval $(call SIDREASONER_CHAT_TARGET,games))
$(eval $(call SIDREASONER_CHAT_TARGET,office))
$(eval $(call SIDREASONER_CHAT_TARGET,industrial))

# RQ-VAE 自建 SID: 目标名 <dataset>-rqvae-<step>
#   embed: item.json 文本 -> BGE 向量(runs/rqvae/<Category>/embeddings.npy)
#   train: 训练 RQ-VAE -> 自建 SID 表(runs/rqvae/<Category>/index.own.json)
#   apply: 备份官方文件后级联替换 data/raw/Amazon 下的 4 处 SID 文件
# <dataset>-rqvae 为三步连跑。
define RQVAE_TARGET
$(1)-rqvae-$(3):
	DATASET=$(1) HF_ENDPOINT=$$$${HF_ENDPOINT:-https://hf-mirror.com} $(PY) -m $(2)
endef

$(eval $(call RQVAE_TARGET,games,src.data.rqvae_embed,embed))
$(eval $(call RQVAE_TARGET,office,src.data.rqvae_embed,embed))
$(eval $(call RQVAE_TARGET,industrial,src.data.rqvae_embed,embed))
$(eval $(call RQVAE_TARGET,games,src.train.rqvae,train))
$(eval $(call RQVAE_TARGET,office,src.train.rqvae,train))
$(eval $(call RQVAE_TARGET,industrial,src.train.rqvae,train))
$(eval $(call RQVAE_TARGET,games,src.data.rqvae_apply,apply))
$(eval $(call RQVAE_TARGET,office,src.data.rqvae_apply,apply))
$(eval $(call RQVAE_TARGET,industrial,src.data.rqvae_apply,apply))

games-rqvae: games-rqvae-embed games-rqvae-train games-rqvae-apply
office-rqvae: office-rqvae-embed office-rqvae-train office-rqvae-apply
industrial-rqvae: industrial-rqvae-embed industrial-rqvae-train industrial-rqvae-apply

# SID 集切换(官方 <-> 自建), SID=official|own 必选
games-sid-switch office-sid-switch industrial-sid-switch:
	DATASET=$(@:-sid-switch=) SID=$${SID:?需要 SID=official|own} $(PY) -m src.data.sid_switch

# 思维链多样性分析(单文件输入): 对一份思考模式评测结果 JSON 做多样性统计,
# 结果镜像路由到 results/diversity/<D>/<variant>/<同名>.json(无中间文件)。
#   INPUT=results/sidreasoner/Games/think_steprule/step_1900.json \
#       make games-diversity-analyze [PAIR_CAP=2000 DEVICE=cuda]
define DIVERSITY_TARGET
$(1)-diversity-analyze:
	DATASET=$(1) $(PY) -m src.analysis.diversity_analysis "$$$${INPUT:?需要 INPUT=results/sidreasoner/<D>/<variant>/<step>.json}"
endef

$(eval $(call DIVERSITY_TARGET,games))
$(eval $(call DIVERSITY_TARGET,office))
$(eval $(call DIVERSITY_TARGET,industrial))

smoke:
	$(PY) tests/test_smoke.py
