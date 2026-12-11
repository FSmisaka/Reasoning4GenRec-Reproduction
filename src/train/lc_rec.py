import argparse
import json
from pathlib import Path

import torch
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

from config import load_config
from src.data.lc_rec import (
    PROMPTS,
    InstructionDataset,
    output_dir,
    read_catalog,
    read_item_text,
    read_split,
    sequence_rows,
    training_dataset,
    training_rows,
)
from src.models.lc_rec import load_model_and_tokenizer
from src.train.common import resolve_category, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--deepspeed", action="store_true")
    args = parser.parse_args()

    cfg = load_config("lc_rec")
    data = cfg["data"]
    category = resolve_category(data)
    run_dir = output_dir(data, category)
    options = dict(cfg["training"])
    seed = options["seed"]
    set_seed(seed)
    options["bf16"] = options["bf16"] and torch.cuda.is_available()
    if "warmup_ratio" not in TrainingArguments.__dataclass_fields__:
        options["warmup_steps"] = options.pop("warmup_ratio")
    train_args = TrainingArguments(
        output_dir=str(run_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to=[],
        deepspeed=cfg["deepspeed"] if args.deepspeed else None,
        **options,
    )

    sid_index = read_catalog(data, category, "index")
    sids = {int(item): "".join(tokens) for item, tokens in sid_index.items()}
    texts = read_item_text(data, category, sid_index)
    train = read_split(data, category, "train")
    valid = read_split(data, category, "valid")
    tasks = training_rows(train, sids, texts, data, seed, args.annotations)
    if train_args.process_index == 0:
        print({task: len(rows) for task, rows in tasks.items()})

    model, tokenizer = load_model_and_tokenizer(cfg["model"], sid_index)
    max_length = cfg["model"]["max_length"]
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=training_dataset(tasks, tokenizer, max_length),
        eval_dataset=InstructionDataset(
            sequence_rows(valid, sids, data["max_history"]), PROMPTS["seqrec"][:2],
            tokenizer, max_length, sample_prompt=False,
        ),
        data_collator=DataCollatorForSeq2Seq(tokenizer),
        processing_class=tokenizer,
    )
    trainer.train()
    model_dir = run_dir / "model"
    trainer.save_model(str(model_dir))
    if trainer.is_world_process_zero():
        (model_dir / "sid_index.json").write_text(json.dumps(sid_index), encoding="utf-8")


if __name__ == "__main__":
    main()
