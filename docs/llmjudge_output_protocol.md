# LLM Judge 输出格式调研与试验方案

最新的 Video Games mini-probe 共提交 18,412 对，4,539 对解析成功，解析率为 24.65%。100 条随机样本中有 78 条失败。66 条在完整评分对象生成前用完 320 个输出 token，12 条已经出现对象结构或数值类型错误。另有 4 条触及上限的回复先生成了完整评分对象，之后的解释被截断，仍然解析成功。数据来自本次报告的 `reward_specific.score_distribution` 和 `reward_specific.judge_response_samples`。

## 输出设计

G-Eval 把评估步骤放进 prompt，通过固定表单读取分数。其论文图 1 的摘要连贯性示例只要求填分。MT-Bench 的模板也明确规定可提取的判决形式，并把判决放在解释之后。两种做法为输出设计提供了先例，实际效果仍需在当前 Judge 和 CoT 上测量。 [G-Eval 图 1](https://aclanthology.org/2023.emnlp-main.153.pdf#page=3) · [FastChat Judge 模板](https://github.com/lm-sys/FastChat/blob/main/fastchat/llm_judge/data/judge_prompts.jsonl)

第一轮把现有 `## Output` 替换为下文。Judge 按评分表判断 A 和 B，直接输出供现有解析器读取的单个扁平对象。`coverage` 的比例差仅用于查表，A/B 标签仅用于比较。 [当前评分规则](../src/reward/interdiv/judge_prompt.txt) · [当前解析器](../src/reward/interdiv/llmjudge.py)

```text
## Output

Apply the rubric to A and B. Return a single flat JSON object with exactly the four keys below. Each value is the final integer score for the pair.

- `position` allows 0, 2, or 4.
- `coverage` allows 0, 1, 2, 3, or 4. Use the score from the coverage table for the calculated difference.
- `relation` allows 0, 1, 2, or 4.
- `profile` allows 1, 2, or 4.

Begin with `{` and end with `}`. The JSON object is the entire response.
```

## 验证

在已保存的 100 对输入上对比旧版与候选版，使用同一个 Judge、相同的解码设置和 320 token 上限。对比完整整数 JSON 比例、现有解析器成功率、`finish_reason=length` 的比例和输出 token 数。出现新的格式错误时检查对应的 `raw_response`。再跑一次 mini-probe 验证整体解析率，并抽查评分有没有因输出缩短而退化。

## JSON Schema 约束解码

如果 prompt 单独使用时仍有格式失败，可以在请求中通过 `extra_body.guided_json` 传入 JSON Schema，要求四个键齐全、值为各自评分表允许的整数、禁止额外字段。vLLM 0.8.5 文档给出 `guided_json` 用法，仓库锁定的 0.8.5.post1 源码包含 V0 多进程路径的约束解码处理。该方案需要改 API 请求，实际后端与吞吐需实测。Schema 能约束字段和值域，对 rubric 的具体判断仍由 Judge 完成。 [vLLM 0.8.5 结构化输出](https://docs.vllm.ai/en/v0.8.5/features/structured_outputs.html#online-serving-openai-api) · [0.8.5.post1 多进程客户端](https://github.com/vllm-project/vllm/blob/v0.8.5.post1/vllm/engine/multiprocessing/client.py)
