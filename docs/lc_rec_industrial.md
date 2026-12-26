# Industrial 上的 LC-Rec 复现差异

两组作者发布的 Industrial 训练、验证、测试 CSV 和 SID 索引逐字节一致。论文分差主要集中在榜首。两文都说明了 LC-Rec 的训练输入，但公开材料不足以确定两组最终跑分的配置。以下以用户提供的 GainReason v1、SIDReasoner v2 为准。

## 结果先对齐列序

[GainReason 表 2](https://arxiv.org/pdf/2611.21441v1#page=7) 把 NDCG 两列放在 HR 前面，[SIDReasoner 表 2](https://arxiv.org/pdf/2603.23183v2#page=7) 按 K 交替展示 Recall 和 NDCG。两文均称使用全目录评测。每条样本只有一个目标时，若命中判定、样本和平均方式相同，HR@K 与 Recall@K 等价。

| Industrial 的 LC-Rec | HR / Recall@5 | NDCG@5 | HR / Recall@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| SIDReasoner | 0.0805 | 0.0520 | 0.1330 | 0.0687 |
| GainReason | 0.1085 | 0.0871 | 0.1426 | 0.0974 |
| 绝对差 | +0.0280 | +0.0351 | +0.0096 | +0.0287 |
| 相对 SIDReasoner | +34.8% | +67.5% | +7.2% | +41.8% |

GainReason 排在第 6–10 名的命中率为 0.0341，SIDReasoner 为 0.0525。前五名差距比前十名更大。按单目标、同权重的标准 NDCG 还能推断，GainReason 的第一名命中率至少约 5.03%，SIDReasoner 至多约 3.41%。这是由表中数值推出的界限，两文未直接公布这两个 HR@1。

令 H 为 HR@5，N 为 NDCG@5，p 为 HR@1，wᵣ = 1/log₂(r+1)。排第 2–5 名的折扣在 w₅ 和 w₂ 之间，故 (N−w₂H)/(1−w₂) ≤ p ≤ (N−w₅H)/(1−w₅)。上述界限已向宽松方向计入各指标四位小数的舍入误差。

同表其他模型也有助于判断。TIGER 的 NDCG@5 从 SIDReasoner 的 0.0823 到 GainReason 的 0.0762，GRU4Rec 从 0.0578 到 0.0541，SASRec 从 0.0647 到 0.0727。没有所有模型都在 GainReason 中大幅提高的趋势。论文未给出这两行 LC-Rec 的逐种子方差，无法做显著性检验。

## 论文明确交代了什么

- [SIDReasoner 附录 A、B](https://arxiv.org/pdf/2603.23183v2#page=12) 明确说 LCRec 使用与其 Multi-task Alignment 完全一致的训练输入。[§3.2.2](https://arxiv.org/pdf/2603.23183v2#page=4) 和 [§4.3.1](https://arxiv.org/pdf/2603.23183v2#page=7) 把基础多任务对齐与加入增强语料、通用推理的后续设置分开。不能把后两者自动计入 LCRec。
- [GainReason 附录 B.2.2](https://arxiv.org/pdf/2611.21441v1#page=14) 说明 LC-Rec 通过序列推荐及 SID–语言对齐训练，使用相同的模型准备训练输入。[§3.2](https://arxiv.org/pdf/2611.21441v1#page=3) 的模型准备包括 Itemic Alignment 和 Reasoning Activation。基线条目未明确说明 LC-Rec 是否也使用 CoT 数据。[§4.1.2](https://arxiv.org/pdf/2611.21441v1#page=6) 的共享初始 checkpoint 限于显式推理方法，LC-Rec 列在生成式方法一组。
- 两篇的基础对齐都涵盖四个下一物品预测方向（历史 SID 或标题，目标 SID 或标题）和标题↔SID 两个翻译方向。[GainReason 附录 C.1](https://arxiv.org/pdf/2611.21441v1#page=15) 与 [SIDReasoner 附录 B](https://arxiv.org/pdf/2603.23183v2#page=12) 可相互对照。这六个方向与 [LC-Rec 原版六项任务](https://github.com/RUCAIBox/LC-Rec/blob/main/run.sh) 不同。没有证据表明差距来自某一方多用了 itemsearch 和 preferenceobtain。

## 发布数据实测

按 [GainReason README](https://github.com/easonzyli/GainReason/blob/136b7734f369d8769ce75eb5f9835e9c552e771c/README.md#L17-L27) 下载 [Amazon_data.tar.gz](https://drive.google.com/drive/folders/1mkV_cr9Df90yogoX2bEo9bRYraB3exDM)，按 [SIDReasoner README](https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/README.md#L37-L39) 读取 [Amazon.zip](https://drive.google.com/file/d/1etg1e8oStGOjsg1Vr15vFnjlTMUx4Htz/view) 内的 Industrial 文件。两包以下文件完整 SHA-256 一致，表中仅列前 16 位。可在各自数据根目录执行 `shasum -a 256 {train,valid,test}/Industrial*.csv index/Industrial*.index.json info/Industrial*.txt` 复核。

| 文件 | 数量 | SHA-256 前缀 |
|---|---:|---|
| train | 36,259 | da5f2af4f5047e18 |
| valid | 4,532 | 12bbb02bced0bd75 |
| test | 4,533 | 973dd1db4fd549f3 |
| index.json | 3,686 件物品 | 53f1aefbe8b8aa77 |
| info.txt | 物品映射 | bdc51fd9636e361d |

另查两份 item.json，3,686 件物品的 title、description、brand、categories 逐项一致，GainReason 多了 features 和 details 字段。没有证据表明 LC-Rec 使用了这两个额外字段。

[GainReason §4.1.1、表 1](https://arxiv.org/pdf/2611.21441v1#page=6) 写全局时间切分，列出 49,371 次交互。[SIDReasoner §4.1.1、表 1](https://arxiv.org/pdf/2603.23183v2#page=6) 描述按用户时间切分，列出 45,325 次交互。两者都写 5-core、8∶1∶1、最长历史 10。核查结果如下。

- 发布的 CSV 合计 45,324 条历史→目标样本，比 SIDReasoner 表 1 少 1 条，差在验证集。实际有 7,694 名用户，平均历史长度 3.9759。把每行历史和目标都展开，按 (user_id, item_id) 去重，恰好得到 49,371 对；对应稀疏度 99.8259%，也与 GainReason 表 1 一致。统计单位不同足以解释主要差异，作者未直接交代这一计算过程。
- 测试集有 1,987 名不同用户，其中 456 人没有训练行，267 人在训练和验证都没有行。不能把发布文件简单理解为每个用户都有 80% 的样本进入训练。CSV 无绝对时间戳，无法仅靠这些文件还原原始切分算法。
- [GainReason 附录 B.1](https://arxiv.org/pdf/2611.21441v1#page=14) 明确 Industrial 复用 SIDReasoner 的 SID，Sentence-T5 + RQ-KMeans 用于 Movies 和 Yelp。发布文件一致不能证明论文实验运行时的本地版本也一致。
- 还有一个可验证的评测疑点。如果 4,533 个测试样本各计一次且等权，646 和 647 次命中的 HR@10 四舍五入分别为 0.1425 和 0.1427。GainReason 报告的 0.1426 无法由这个分母下的一次整数计数得到。可能涉及跨种子或提示取平均、其他权重或不同分母，单凭此点无法判断原因。

## 官方仓库能确认的差异

检查 [GainReason 136b773](https://github.com/easonzyli/GainReason/tree/136b7734f369d8769ce75eb5f9835e9c552e771c)、[SIDReasoner 2575927](https://github.com/HappyPointer/SIDReasoner/tree/2575927501d3412100c02cd8921867ec1f60a4d4)、公开提交记录以及两库的 [GainReason Issues](https://github.com/easonzyli/GainReason/issues?q=is%3Aissue) 和 [SIDReasoner Issues](https://github.com/HappyPointer/SIDReasoner/issues?q=is%3Aissue)，未找到复现表 2 中 LC-Rec 的独立启动命令、完整配置、对应权重或逐样本排名。下表对比的是各自公开的对齐流程，不能直接当作 LC-Rec 的实参。

| 线索 | SIDReasoner | GainReason |
|---|---|---|
| 训练集组装 | [五个基础数据集类](https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/sft_Qwen3.py#L299-L321)，另可加增强和通用推理语料 | [同类五个数据集](https://github.com/easonzyli/GainReason/blob/136b7734f369d8769ce75eb5f9835e9c552e771c/model_preparation/itemic_align.py#L578-L603)，双向翻译共用一个类 |
| SID 历史预测 SID | [固定训练问法，直接输出 SID](https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/data_Qwen3.py#L296-L335)，[评测问法有变化](https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/data_Qwen3.py#L400-L452) | [复用 LC-Rec 的 17 条提示](https://github.com/easonzyli/GainReason/blob/136b7734f369d8769ce75eb5f9835e9c552e771c/model_preparation/prompts.py#L544-L592)，[训练时选取提示并为目标 SID 添加首尾标记](https://github.com/easonzyli/GainReason/blob/136b7734f369d8769ce75eb5f9835e9c552e771c/model_preparation/data_Qwen3.py#L462-L490) |
| 模型与优化 | [增强训练示例默认 Office](https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/sft_Qwen3_enrich.sh#L12-L46)，Qwen3-1.7B、batch 1024，[默认学习率 3e-4](https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/sft_Qwen3.py#L182-L202) | [Itemic 脚本默认 Industrial](https://github.com/easonzyli/GainReason/blob/136b7734f369d8769ce75eb5f9835e9c552e771c/script/itemic.sh#L5-L24)，Qwen3-1.7B、batch 128、学习率 1e-4 |
| 评测 | 普通评测示例用 [10 束搜索](https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/evaluate_Qwen3.sh#L39-L51)、[合法前缀](https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/evaluate_Qwen3.py#L69-L147)和 [SID 字符串命中](https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/calc.py#L47-L80) | 未见完整正式评测入口，[作者说明](https://github.com/easonzyli/GainReason/issues/1#issuecomment-7001933416)计划与 RL 代码一起发布 |

## 如何解释分差和安排实验

1. **先检查前几名如何形成。** 基础任务大类相近，但训练与测试的提示是否一致、SID 边界、任务采样比例、每轮更新数、验证选模都会改变头部排序。若沿用公开配置，等量样本下 batch 128 每轮更新次数约为 batch 1024 的 8 倍。无法确认表 2 的两组 LC-Rec 实际沿用了这些参数，也无法由表中结果确定单个因素的方向。
2. **固定同一份预测，比较计分。** 官方 3,686 个物品只有 3,670 个唯一 SID。4,533 条测试中有 317 条目标共享 SID，其中物品 181 和 182 共用 `<a_107><b_93><c_0>`，分别出现 132 和 68 次。[本项目评测](../src/eval/lc_rec.py)按 ID 升序展开同 SID 物品。若该 SID 排第一且目标为 182，按 SID 算第一，展开后算第二。SIDReasoner 的公开脚本按 SID 计分，GainReason 的 LC-Rec 口径未知，无法据此断言哪一方获益。
3. **再比较训练。** 固定发布版样本和索引、骨干、种子及评测，先对比固定问法与多模板，然后分别改变边界标记、任务配比、全局批量和学习率。用验证集选配置，保留相同样本顺序的预测，报告第一名、2–5 名、6–10 名及共享 SID 子集。避免从论文自有模型的 RL 超参数直接推断 LC-Rec 设置。

### 计分敏感性示例

用发布数据做了一个简易对照，未训练 LC-Rec。统计训练行最后一个历史物品到目标的频次，按频次降序、同频按 ID 升序排列，追加训练目标全局热门前 60 项补位。映射至官方 SID，保序去重后取前 20 个，对同一列表采用两种计分方式。

| 计分方式 | HR@1 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| 直接匹配目标 SID | 0.07876 | 0.10810 | 0.09459 | 0.12332 | 0.09948 |
| 按 ID 展开后匹配物品 | 0.06155 | 0.10765 | 0.08786 | 0.12155 | 0.09236 |

同样的 SID 排序，第一名命中数相差 78 条。这个例子说明计分会影响头部指标，不能把这组差值当作两篇论文的差距归因。

### 本项目单独核查

核查时本地工作区的 Industrial 当前索引为 `own`。与官方备份相比，三份 CSV 的用户、历史物品 ID 和目标 ID 顺序一致，但当前只有 3,291 个唯一 SID，测试目标中 1,174 条共享 SID（25.90%），官方为 317 条（6.99%）。这只能解释本项目可能面临的额外偏差。远程训练机和已跑完的 seed 要按各自保存的 `model/sid_index.json` 确认。不要用新索引直接解码旧权重。

在仓库根目录对照当前索引、官方备份与五个 seed 的快照，以下命令仅做读取。

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
c = "Industrial_and_Scientific"
ref = Path(f"data/raw_official_backup/{c}/{c}.index.json")
official = json.loads(ref.read_text())
current = Path(f"data/raw/Amazon/index/{c}.index.json")
for path in [current, *Path(f"runs/multi_seed/lc_rec/{c}").glob(f"*/seed_*/{c}/model/sid_index.json")]:
    index = json.loads(path.read_text())
    print(path, "official =", index == official, "unique =", len(set(map(tuple, index.values()))))
PY
```
