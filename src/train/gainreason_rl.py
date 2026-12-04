"""GainReason Stage 3, reconstructed from paper §3.3–3.4 and Appendix B.1."""

import json
import os
import re
from bisect import bisect_left
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DistributedSampler
from transformers import GenerationConfig

from config import load_config
from src.data.gainreason import SID_BEGIN_TOKEN, SID_END_TOKEN, load_sid_index, load_split
from src.models.gainreason import (
    checkpoint_path,
    load_model,
    resolve_dtype,
    sid_token_ids,
    stage_dir,
)
from src.models.gainreason_protocol import reasoning_protocol
from src.reward.sid_rewards.base import extract_solution
from src.train.common import pick_device, resolve_category, set_seed
from src.train.gainreason_metrics import rollout_metrics

SENTENCE_END = re.compile(r"""[.!?。！？]+["'”’)]*(?:\s*</Step>)?(?=\s|<|$)""")


def sentence_ends(tokenizer, tokens, max_segments):
    """Return cumulative token ends without changing any of the sampled token IDs."""
    if not tokens:
        return []
    text = tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
    boundaries = [match.end() for match in SENTENCE_END.finditer(text) if text[match.end():].strip()]
    if not boundaries:
        return [len(tokens)]
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded.input_ids == tokens:
        offsets = [end for _, end in encoded.offset_mapping]
    else:
        # BPE round trips can change IDs, particularly at the generation cutoff.
        offsets = [
            len(tokenizer.decode(tokens[:end], clean_up_tokenization_spaces=False))
            for end in range(1, len(tokens) + 1)
        ]
    ends = sorted({min(len(tokens), bisect_left(offsets, end) + 1) for end in boundaries} | {len(tokens)})
    while len(ends) > max_segments:
        lengths = [end - start for start, end in zip([0, *ends], ends)]
        shortest = min(range(len(ends)), key=lengths.__getitem__)
        # Merge with the shorter adjacent sentence. Break ties towards the left.
        left = lengths[shortest - 1] if shortest else float("inf")
        right = lengths[shortest + 1] if shortest + 1 < len(ends) else float("inf")
        del ends[shortest - 1 if left <= right else shortest]
    return ends


@dataclass
class Rollout:
    prompt: list[int]
    reasoning: list[int]
    target: list[int]
    ends: list[int]
    newline_ends: frozenset[int] = frozenset()
    response: str = ""


@dataclass
class TrainingRollout:
    rollout: Rollout
    old_logps: torch.Tensor
    advantages: torch.Tensor
    utilization_weight: torch.Tensor
    sentence_gains: torch.Tensor


class GainReasonPolicy(torch.nn.Module):
    def __init__(self, model, pad_id, answer_prefix, temperature, newline=()):
        super().__init__()
        self.model = model
        self.pad_id = pad_id
        self.answer_prefix = answer_prefix
        self.newline = list(newline)
        self.temperature = temperature

    def forward(self, rollouts, *, all_prefixes=False):
        """Compute policy log probabilities and teacher-forced SID scores.

        For PG, each appended probe copies the answer prefix and the SID tokens
        preceding its final prediction. The mask makes that probe causally
        independent of subsequent reasoning and of all other probes.
        """
        device = self.model.device
        sequences, layouts, predictions, labels, temperatures = [], [], [], [], []
        for batch_index, rollout in enumerate(rollouts):
            sequence = rollout.prompt + rollout.reasoning
            context_length = len(sequence)
            prompt_length = len(rollout.prompt)
            target_length = len(rollout.target)
            ends = [0, *rollout.ends] if all_prefixes else [len(rollout.reasoning)]
            positions = list(range(prompt_length - 1, context_length - 1))
            labels.extend(rollout.reasoning)
            temperatures.extend([self.temperature] * len(positions))
            copies = []
            for end in ends:
                start = len(sequence)
                if end and end not in rollout.newline_ends:
                    sequence.extend(self.newline)
                sequence.extend(self.answer_prefix)
                sequence.extend(rollout.target[:-1])
                copies.append((start, len(sequence), prompt_length + end))
                positions.extend(range(len(sequence) - target_length, len(sequence)))
                labels.extend(rollout.target)
                temperatures.extend([1.0] * target_length)
            predictions.extend((batch_index, position) for position in positions)
            sequences.append(sequence)
            layouts.append((copies, len(positions)))

        max_length = max(map(len, sequences))
        input_ids = torch.full((len(sequences), max_length), self.pad_id, dtype=torch.long)
        position_ids = torch.arange(max_length).repeat(len(sequences), 1)
        lengths = torch.tensor(list(map(len, sequences)))
        if all_prefixes:
            causal = torch.ones((max_length, max_length), dtype=torch.bool).tril()
            allowed = causal.repeat(len(sequences), 1, 1)
        for index, (sequence, (copies, _)) in enumerate(zip(sequences, layouts)):
            input_ids[index, :len(sequence)] = torch.tensor(sequence)
            if all_prefixes:
                for start, end, prefix in copies:
                    allowed[index, start:end, prefix:start] = False
                    position_ids[index, start:end] = torch.arange(prefix, prefix + end - start)
        if all_prefixes:
            # Transformers 4.51 Qwen3 expects an additive, inverted 4-D mask.
            attention = torch.zeros_like(allowed, dtype=self.model.dtype)
            attention.masked_fill_(~allowed, torch.finfo(attention.dtype).min)
            attention = attention[:, None]
        else:
            attention = torch.arange(max_length)[None, :] < lengths[:, None]

        hidden = self.model.model(
            input_ids=input_ids.to(device),
            attention_mask=attention.to(device),
            position_ids=position_ids.to(device),
            use_cache=False,
        ).last_hidden_state
        batch_ids, positions = torch.tensor(predictions, device=device).unbind(dim=1)
        selected = hidden[batch_ids, positions]
        labels = torch.tensor(labels, device=device)
        temperatures = torch.tensor(temperatures, device=device)

        def token_logps(states, targets, temperature):
            logits = self.model.get_output_embeddings()(states).float() / temperature[:, None]
            return -F.cross_entropy(logits, targets, reduction="none")

        # Recompute the vocabulary projection on backward instead of retaining
        # all reasoning-token × vocabulary logits.
        scores = []
        for states, targets, temperature in zip(selected.split(128), labels.split(128), temperatures.split(128)):
            if torch.is_grad_enabled():
                scores.append(checkpoint(token_logps, states, targets, temperature, use_reentrant=False))
            else:
                scores.append(token_logps(states, targets, temperature))
        return torch.cat(scores).split([size for _, size in layouts])


def prepare_group(rollouts, scores, width, epsilon):
    old_logps, gains = [], []
    for rollout, logps in zip(rollouts, scores):
        reasoning, probes = logps.split([len(rollout.reasoning), logps.numel() - len(rollout.reasoning)])
        old_logps.append(reasoning.detach())
        gains.append(probes.detach().reshape(-1, len(rollout.target)).mean(dim=1).diff())
    group_gains = torch.cat(gains)
    mean = group_gains.mean() if group_gains.numel() else group_gains.new_zeros(())
    std = group_gains.std(unbiased=False) if group_gains.numel() else group_gains.new_zeros(())
    prepared = []
    for rollout, logps, steps in zip(rollouts, old_logps, gains):
        lengths = [end - start for start, end in zip([0, *rollout.ends], rollout.ends)]
        step_advantages = (steps - mean) / (std + epsilon)
        advantages = torch.repeat_interleave(
            step_advantages, torch.tensor(lengths, device=steps.device, dtype=torch.long),
            output_size=len(rollout.reasoning),
        )
        u_squared = (2 * steps.sum() / width).square()
        weight = torch.where(u_squared < 1, torch.exp(-u_squared / (1 - u_squared).clamp_min(epsilon)), 0.0)
        prepared.append(TrainingRollout(rollout, logps, advantages, weight, steps))
    return prepared


def rollout_loss_terms(trajectory, logps, clip_epsilon):
    length = len(trajectory.rollout.reasoning)
    ratio = (logps[:length] - trajectory.old_logps).exp()
    advantage = trajectory.advantages
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon)
    pgro = -torch.minimum(ratio * advantage, clipped * advantage).sum() / max(length, 1)
    pgru = -trajectory.utilization_weight * logps[length:].sum()
    return torch.stack((pgro, pgru))


def rollout_answer(response, num_sid, *, wrapped):
    # The shared SIDReasoner parser expects an unwrapped answer after </think>.
    if wrapped:
        response = response.replace(SID_BEGIN_TOKEN, "").replace(SID_END_TOKEN, "")
    return extract_solution(response, num_sid=num_sid)


def before_stop(tokens, stop_ids):
    end = next((index for index, token in enumerate(tokens) if token in stop_ids), len(tokens))
    return tokens[:end]


@torch.no_grad()
def collect_rollouts(policy, tokenizer, examples, protocol, cfg):
    prompts = [(prompt, target) for prompt, target in examples for _ in range(cfg["group_size"])]
    generation = GenerationConfig(
        max_new_tokens=cfg["max_reasoning_tokens"],
        do_sample=True,
        temperature=cfg["temperature"],
        top_k=0,
        top_p=1.0,
        # Keep the sampled answer for diagnostics. Only reasoning tokens enter PGRO.
        eos_token_id=list(protocol.response_stop_ids),
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    rollouts = []
    for start in range(0, len(prompts), cfg["rollout_batch_size"]):
        batch = prompts[start:start + cfg["rollout_batch_size"]]
        padded = tokenizer.pad({"input_ids": [prompt for prompt, _ in batch]}, return_tensors="pt")
        padded = padded.to(policy.model.device)
        generated = policy.model.generate(**padded, generation_config=generation)
        completions = generated[:, padded.input_ids.shape[1]:].tolist()
        responses = [before_stop(completion, protocol.eos_ids) for completion in completions]
        texts = tokenizer.batch_decode(responses, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for (prompt, target), response, text in zip(batch, responses, texts):
            reasoning = before_stop(response, protocol.reasoning_stop_ids)
            ends = sentence_ends(tokenizer, reasoning, cfg["max_segments"])
            newline_ends = frozenset(
                end for end in ends if tokenizer.decode([reasoning[end - 1]]).endswith("\n")
            )
            rollouts.append(Rollout(prompt, reasoning, target, ends, newline_ends, text))
    scores = []
    for start in range(0, len(rollouts), cfg["forward_batch_size"]):
        scores.extend(policy(rollouts[start:start + cfg["forward_batch_size"]], all_prefixes=True))
    groups = []
    for start in range(0, len(rollouts), cfg["group_size"]):
        stop = start + cfg["group_size"]
        groups.extend(prepare_group(rollouts[start:stop], scores[start:stop],
                                    cfg["pgru_width"], cfg["advantage_epsilon"]))
    return groups


def training_metrics(trajectories, loss_terms, pgru_weight):
    """Summarize the sampled PG and actual optimizer losses across all ranks."""
    gains = torch.cat([trajectory.sentence_gains for trajectory in trajectories])
    trajectory_gains = torch.stack([trajectory.sentence_gains.sum() for trajectory in trajectories])
    weights = torch.stack([trajectory.utilization_weight for trajectory in trajectories])
    totals = torch.cat((
        loss_terms * len(trajectories),
        torch.stack((
            trajectory_gains.sum(), weights.sum(), (weights > 0).sum(), gains.sum(), (gains > 0).sum(),
            gains.new_tensor(gains.numel()), gains.new_tensor(len(trajectories)),
            gains.new_tensor(sum(len(trajectory.rollout.reasoning) for trajectory in trajectories)),
        )),
    ))
    extremes = torch.stack((trajectory_gains.max(), -trajectory_gains.min()))
    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        dist.all_reduce(extremes, op=dist.ReduceOp.MAX)
    pgro, pgru, net_gain, weight_sum, active, gain_sum, positive, n_sentences, n_rollouts, n_tokens = totals.tolist()
    max_gain, neg_min_gain = extremes.tolist()
    pgro, pgru = pgro / n_rollouts, pgru / n_rollouts
    return {
        "loss": pgro + pgru_weight * pgru,
        "pgro_loss": pgro,
        "pgru_loss": pgru,
        "pgru_weight": pgru_weight,
        "pgru_utilization_mean": weight_sum / n_rollouts,
        "pgru_active_rate": active / n_rollouts,
        "total_reward_type": "trajectory_net_predictive_gain",
        "critic/total_rewards/mean": net_gain / n_rollouts,
        "critic/total_rewards/max": max_gain,
        "critic/total_rewards/min": -neg_min_gain,
        "n_reasoning_sentences": int(n_sentences),
        "reasoning_tokens_mean": n_tokens / n_rollouts,
        "pg_sentence_mean": gain_sum / n_sentences if n_sentences else 0.0,
        "pg_positive_sentence_rate": positive / n_sentences if n_sentences else 0.0,
    }


def _save_checkpoint(model, tokenizer, destination):
    # Publish the model and tokenizer together after both writes succeed.
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as directory:
        staged = Path(directory) / "checkpoint"
        model.save_pretrained(staged)
        tokenizer.save_pretrained(staged)
        previous = Path(directory) / "previous"
        if destination.exists():
            destination.rename(previous)
        try:
            staged.rename(destination)
        except BaseException:
            if previous.exists():
                previous.rename(destination)
            raise
    print(f"GainReason Stage 3 checkpoint: {destination}", flush=True)


def train(category, config=None):
    config = config or load_config("gainreason")
    cfg = config["training"]["rl"]
    data_cfg = config["data"]
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world_size > 1 and not torch.cuda.is_available():
        raise RuntimeError("GainReason 多进程训练需要 CUDA")
    for key in ("batch_size", "micro_batch_size", "epochs", "group_size", "max_reasoning_tokens",
                "max_segments", "rollout_batch_size", "forward_batch_size"):
        if cfg[key] < 1:
            raise ValueError(f"training.rl.{key} 必须大于 0")
    if cfg["batch_size"] % cfg["micro_batch_size"] or cfg["micro_batch_size"] % world_size:
        raise ValueError("Stage 3 batch_size 必须可被 micro_batch_size 整除，后者必须可被进程数整除")
    if cfg["temperature"] <= 0 or cfg["pgru_width"] <= 0 or cfg["advantage_epsilon"] <= 0:
        raise ValueError("Stage 3 temperature、pgru_width 和 advantage_epsilon 必须大于 0")
    if not 0 <= cfg["clip_epsilon"] < 1 or cfg["pgru_weight"] < 0:
        raise ValueError("Stage 3 clip_epsilon 必须在 [0, 1) 内，pgru_weight 必须非负")
    save_freq = cfg.get("save_freq", 100)
    if type(save_freq) is not int or save_freq < 1:
        raise ValueError("training.rl.save_freq 必须为正整数")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else pick_device())
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    try:
        _train(category, config, cfg, data_cfg, device, rank, world_size, save_freq)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


def _train(category, config, cfg, data_cfg, device, rank, world_size, save_freq):
    set_seed(cfg["seed"] + rank)
    output_dir = config["training"]["output_dir"]
    source = os.environ.get("MODEL") or checkpoint_path(category, "activation", output_dir=output_dir)
    model, tokenizer = load_model(source, "float32", attn_implementation="sdpa")
    if model.config.model_type != "qwen3":
        raise ValueError("GainReason Stage 3 需要 Qwen3 checkpoint")
    model.to(device)
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    compute_dtype = resolve_dtype(config["model"]["dtype"])
    protocol = reasoning_protocol(tokenizer, model)
    policy = GainReasonPolicy(
        model, tokenizer.pad_token_id, protocol.answer_prefix, cfg["temperature"], protocol.newline,
    )
    learner = DistributedDataParallel(policy, device_ids=[device.index], gradient_as_bucket_view=True) if world_size > 1 else policy
    optimizer = torch.optim.AdamW(learner.parameters(), lr=cfg["lr"])

    data = load_split(data_cfg["root"], category, "train", max_history=data_cfg["max_history"])
    if cfg["limit"] is not None and cfg["limit"] < 1:
        raise ValueError("training.rl.limit 必须大于 0")
    data = data[:cfg["limit"]]
    if not data:
        raise ValueError(f"GainReason Stage 3 没有训练样本: {category}")
    catalog = load_sid_index(data_cfg["root"], category)
    for row in data:
        if catalog.get(row.target_item_id) != row.target:
            raise ValueError(f"训练目标物品 {row.target_item_id} 的 SID 与当前索引不一致")
    examples = [(protocol.prompt_ids(tokenizer, row.history), sid_token_ids(tokenizer, row.target)) for row in data]
    catalog_sids = set(catalog.values())
    sampler = DistributedSampler(examples, num_replicas=world_size, rank=rank, seed=cfg["seed"])
    batch_size = cfg["batch_size"] // world_size
    update_size = cfg["micro_batch_size"] // world_size * cfg["group_size"]
    stage = "rl_sidreasoner" if protocol.name == "sidreasoner" else "rl"
    run_dir = stage_dir(category, stage, output_dir=output_dir)
    metrics_path = run_dir / "metrics.jsonl"
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"GainReason Stage 3: {category}, {protocol.name} format, {len(data)} prompts, {world_size} workers", flush=True)
        print(f"GainReason metrics: {metrics_path}", flush=True)
    step = 0
    history = []
    for epoch in range(cfg["epochs"]):
        sampler.set_epoch(epoch)
        order = list(sampler)
        for batch_start in range(0, len(order), batch_size):
            batch = [examples[i] for i in order[batch_start:batch_start + batch_size]]
            policy.eval()
            with torch.autocast(device.type, dtype=compute_dtype, enabled=compute_dtype == torch.bfloat16):
                frozen = collect_rollouts(policy, tokenizer, batch, protocol, cfg)
            policy.train()
            for start in range(0, len(frozen), update_size):
                trajectories = frozen[start:start + update_size]
                step_started = perf_counter()
                optimizer.zero_grad(set_to_none=True)
                loss_terms = torch.zeros(2, device=device)
                for offset in range(0, len(trajectories), cfg["forward_batch_size"]):
                    chunk = trajectories[offset:offset + cfg["forward_batch_size"]]
                    sync = offset + len(chunk) >= len(trajectories)
                    context = learner.no_sync() if world_size > 1 and not sync else nullcontext()
                    with context:
                        with torch.autocast(device.type, dtype=compute_dtype, enabled=compute_dtype == torch.bfloat16):
                            scores = learner([trajectory.rollout for trajectory in chunk])
                            terms = torch.stack([
                                rollout_loss_terms(trajectory, logps, cfg["clip_epsilon"])
                                for trajectory, logps in zip(chunk, scores)
                            ]).sum(dim=0) / len(trajectories)
                            loss = terms[0] + cfg["pgru_weight"] * terms[1]
                        loss.backward()
                    loss_terms += terms.detach()
                torch.nn.utils.clip_grad_norm_(learner.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
                optimizer.step()
                step += 1
                current_rollouts = [trajectory.rollout for trajectory in trajectories]
                diagnostics = rollout_metrics(
                    [rollout.response for rollout in current_rollouts],
                    [
                        rollout_answer(rollout.response, len(rollout.target), wrapped=protocol.name == "gainreason")
                        for rollout in current_rollouts
                    ],
                    [tokenizer.convert_ids_to_tokens(rollout.target) for rollout in current_rollouts],
                    cfg["group_size"], catalog_sids, device=device,
                )
                objective = training_metrics(trajectories, loss_terms, cfg["pgru_weight"])
                if rank == 0:
                    record = {
                        "epoch": epoch + 1, "step": step, "prompt_protocol": protocol.name,
                        **diagnostics, **objective, "elapsed_s": round(perf_counter() - step_started, 3),
                    }
                    history.append(record)
                    with metrics_path.open("w" if step == 1 else "a", encoding="utf-8") as output:
                        output.write(json.dumps(record, allow_nan=False) + "\n")
                    print(
                        f"GainReason epoch={epoch + 1} step={step} loss={record['loss']:.6f} "
                        f"sid_unparsed={record['sid_unparsed_rate']:.1%}", flush=True,
                    )
                if step % save_freq == 0:
                    if rank == 0:
                        _save_checkpoint(model, tokenizer, run_dir / f"global_step_{step}")
                    if world_size > 1:
                        dist.barrier()
    if rank == 0:
        destination = checkpoint_path(category, stage, output_dir=output_dir)
        _save_checkpoint(model, tokenizer, destination)
        with (run_dir / "training.json").open("w", encoding="utf-8") as output:
            json.dump({"config": config, "category": category, "source": str(source),
                       "prompt_protocol": protocol.name, "history": history},
                      output, ensure_ascii=False, indent=2)
    if world_size > 1:
        dist.barrier()


if __name__ == "__main__":
    config = load_config("gainreason")
    train(resolve_category(config["data"]), config)
