"""GainReason itemic alignment and offline reasoning activation with HF Trainer."""

import argparse
import json
import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import DataCollatorForSeq2Seq, EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

from config import load_config
from src.data.gainreason import (
    DIRECT_PROMPT,
    REASONING_OPEN,
    SID_BEGIN_TOKEN,
    SID_END_TOKEN,
    chat_prompt_ids,
    load_reasoning,
    load_sid_index,
    load_split,
    reasoning_path,
    reasoning_prompt,
    reasoning_response,
    sample_records,
    sid_index_path,
    wrap_sid,
)
from src.models.gainreason import (
    checkpoint_path,
    extend_sid_tokens,
    load_model,
    sid_token_ids,
    stage_dir,
    token_id,
)
from src.train.common import resolve_category


# Appendix C.3.1 templates first, followed by paraphrases for the same tasks.
_PROMPTS = {
    "sid_sft": (
        DIRECT_PROMPT,
        "Here is the user's chronological interaction history: {history}. Which item comes next?",
        "Which item is the user most likely to interact with after this sequence: {history}?",
        "Recommend one next item ID from this ordered history: {history}.",
    ),
    "sft_data": (
        "Given the user's historical interactive items arranged in chronological order: {history}, "
        "can you recommend a suitable item for the user?",
        "The user previously interacted with these titles: {history}. Suggest a suitable next title.",
        "Which item would you recommend after the user tried these items in order: {history}?",
        "Use the following history to predict the next item title: {history}.",
    ),
    "fusion_seq_rec": (
        "After interacting with items {history}, what is the most probable item for the user to "
        "interact with next? Kindly provide the item's title.",
        "Predict the title of the user's next item after this sequence of semantic IDs: {history}.",
        "Given the ordered item IDs {history}, which title would be a suitable recommendation?",
        "Use the semantic IDs from past interactions, {history}, to recommend an item by title.",
    ),
    "title_history2sid": (
        'Considering the title sequence of user history interaction items: "{history}". '
        "What is the next recommendation for the user?",
        "Predict the next item's semantic ID from the chronological list of titles: {history}.",
        "The user has seen these titles: {history}. Give the ID of the next recommended item.",
        "Recommend one item ID given these past item titles in order: {history}.",
    ),
    "sid2title": (
        "Could you please tell me what item {item} is called?",
        "What is the title of the item with semantic ID {item}?",
        "Identify the item associated with {item} by its title.",
        "Translate the item code {item} into its name.",
    ),
    "title2sid": (
        'An item is called "{item}", can you tell me which item it is?',
        'What is the semantic ID of the item named "{item}"?',
        'Look up the item ID associated with "{item}".',
        'Translate the title "{item}" into its semantic ID.',
    ),
}
_SEQUENCE_TASKS = ("sid_sft", "fusion_seq_rec", "sft_data", "title_history2sid")


class ChatDataset(Dataset):
    def __init__(self, pairs, tokenizer, cutoff_len, *, thinking=False, mask_assistant=True):
        if cutoff_len < 2 or not pairs:
            raise ValueError("SFT requires a cutoff_len >= 2 and a nonempty dataset")
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.cutoff_len = cutoff_len
        self.thinking = thinking
        self.mask_assistant = mask_assistant
        self.think_open_id = token_id(tokenizer, REASONING_OPEN)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        user, answer = self.pairs[index]
        prompt = chat_prompt_ids(self.tokenizer, user, thinking=self.thinking)
        response = self.tokenizer.encode(answer, add_special_tokens=False)
        # Match the upstream assistant-only objective, which masks the turn's EOS.
        ids = prompt + response + [self.tokenizer.eos_token_id]
        labels = list(ids)
        if self.mask_assistant:
            assistant_start = len(prompt) - 1 - prompt[::-1].index(self.think_open_id)
            labels[:assistant_start] = [-100] * assistant_start
            labels[-1] = -100
        return {
            "input_ids": ids[-self.cutoff_len:],
            "attention_mask": [1] * min(len(ids), self.cutoff_len),
            "labels": labels[-self.cutoff_len:],
        }


def itemic_pairs(data_cfg, category, train_cfg):
    data_root = data_cfg["root"]
    seed, sample = train_cfg["seed"], train_cfg.get("sample", -1)
    tasks = tuple(train_cfg.get("train_tasks", (*_SEQUENCE_TASKS, "sid_item_feat")))
    if not tasks or set(tasks).difference((*_SEQUENCE_TASKS, "sid_item_feat")):
        raise ValueError(f"Unknown or empty GainReason itemic train_tasks: {tasks}")
    rows = load_split(data_root, category, "train", max_history=data_cfg.get("max_history"), sample=sample, seed=seed)
    rng = random.Random(seed)
    pairs = []
    for task in tasks:
        if task == "sid_item_feat":
            index = load_sid_index(data_root, category)
            path = Path(data_root) / "index" / f"{category}.item.json"
            with path.open(encoding="utf-8") as handle:
                metadata = json.load(handle)
            sid_titles = {}
            title_sids = {}
            for item, sid in index.items():
                title = metadata.get(str(item), {}).get("title")
                if title:
                    sid_titles[sid] = title
                    title_sids[title] = sid
            translation_pairs = [
                (rng.choice(_PROMPTS["sid2title"]).format(item=sid), title)
                for sid, title in sid_titles.items()
            ] + [
                (rng.choice(_PROMPTS["title2sid"]).format(item=title), wrap_sid(sid))
                for title, sid in title_sids.items()
            ]
            pairs.extend(sample_records(translation_pairs, sample, seed))
            continue
        for row in rows:
            history = row.history if task in ("sid_sft", "fusion_seq_rec") else row.history_titles
            answer = wrap_sid(row.target) if task in ("sid_sft", "title_history2sid") else row.target_title
            if answer:
                user = rng.choice(_PROMPTS[task]).format(history=", ".join(history))
                pairs.append((user, answer))
    val_rows = load_split(
        data_root, category, "valid", max_history=data_cfg.get("max_history"),
        sample=train_cfg.get("eval_sample", 5000), seed=seed,
    )
    valid = [(DIRECT_PROMPT.format(history=", ".join(row.history)), wrap_sid(row.target)) for row in val_rows]
    return pairs, valid


def main(stage, cfg=None):
    cfg = cfg or load_config("gainreason")
    data_cfg, model_cfg, training_cfg = (cfg[key] for key in ("data", "model", "training"))
    train_cfg = training_cfg[stage]
    category = resolve_category(data_cfg)
    output_root = training_cfg["output_dir"]
    output = stage_dir(category, stage, output_dir=output_root)
    seed = train_cfg["seed"]
    itemic = stage == "itemic"
    base_model = os.environ.get("MODEL") or (
        model_cfg["base_model"] if itemic else checkpoint_path(category, "itemic", output_dir=output_root)
    )
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    devices_batch = train_cfg["micro_batch_size"] * world_size
    if devices_batch <= 0 or train_cfg["batch_size"] <= 0 or train_cfg["batch_size"] % devices_batch:
        raise ValueError("batch_size must be positive and divisible by micro_batch_size * WORLD_SIZE")
    set_seed(seed)

    if itemic:
        train_pairs, valid_pairs = itemic_pairs(data_cfg, category, train_cfg)
    else:
        max_history = data_cfg.get("max_history")
        rows = load_split(data_cfg["root"], category, "train", max_history=max_history)
        offline = load_reasoning(
            reasoning_path(data_cfg, category), rows, max_history,
            sample=train_cfg.get("sample", -1), seed=seed,
        )
        train_pairs = [(reasoning_prompt(history), reasoning_response(reasoning, sid)) for history, sid, reasoning in offline]
    model, tokenizer = load_model(base_model, model_cfg["dtype"])
    if itemic:
        extend_sid_tokens(model, tokenizer, sid_index_path(data_cfg["root"], category))
    else:
        token_id(tokenizer, SID_BEGIN_TOKEN)
        token_id(tokenizer, SID_END_TOKEN)
        for sid in set(load_sid_index(data_cfg["root"], category).values()):
            sid_token_ids(tokenizer, sid)

    train_data = ChatDataset(
        train_pairs, tokenizer, train_cfg["cutoff_len"],
        thinking=not itemic, mask_assistant=train_cfg.get("mask_assistant", True),
    )
    valid_data = ChatDataset(valid_pairs, tokenizer, train_cfg["cutoff_len"]) if itemic else None
    model.config.use_cache = False
    args = TrainingArguments(
        output_dir=str(output),
        run_name=f"GainReason_{category}_{stage}",
        per_device_train_batch_size=train_cfg["micro_batch_size"],
        per_device_eval_batch_size=max(1, train_cfg["micro_batch_size"] // 2),
        gradient_accumulation_steps=train_cfg["batch_size"] // devices_batch,
        num_train_epochs=train_cfg["epochs"],
        learning_rate=train_cfg["lr"],
        warmup_steps=train_cfg["warmup_steps"],
        optim="adamw_torch",
        bf16=torch.cuda.is_available() and model.get_input_embeddings().weight.dtype == torch.bfloat16,
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", False),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch" if itemic else "no",
        save_strategy="epoch",
        save_total_limit=train_cfg.get("save_total_limit", 10),
        load_best_model_at_end=itemic,
        metric_for_best_model="eval_loss" if itemic else None,
        ddp_find_unused_parameters=False if world_size > 1 else None,
        report_to=train_cfg.get("report_to", "none"),
        logging_steps=1,
        seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=valid_data,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8, return_tensors="pt"),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=train_cfg.get("patience", 3))] if itemic else [],
    )
    trainer.train(resume_from_checkpoint=train_cfg.get("resume_from_checkpoint"))
    final = checkpoint_path(category, stage, output_dir=output_root)
    model.config.use_cache = True
    trainer.save_model(str(final))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(final)
        print(f"[GainReason {stage}] Saved {final}")
    trainer.accelerator.wait_for_everyone()
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("itemic", "activation"))
    main(parser.parse_args().stage)
