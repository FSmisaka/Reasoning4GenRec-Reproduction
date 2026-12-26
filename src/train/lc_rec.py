import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

from config import load_config
from src.data.lc_rec import alignment_datasets, alignment_paths, annotation_datasets, output_dir
from src.models.lc_rec import load_model_and_tokenizer
from src.train.common import resolve_category, set_seed


def training_options(training, world_size):
    options = dict(training)
    batch = options.pop("batch_size")
    micro = options["per_device_train_batch_size"] * world_size
    if batch % micro:
        raise ValueError(f"Global batch size {batch} must be divisible by {micro}")
    options["gradient_accumulation_steps"] = batch // micro
    options["bf16"] = options["bf16"] and torch.cuda.is_available()
    return options


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--deepspeed", action="store_true")
    args = parser.parse_args()

    cfg = load_config("lc_rec")
    data = cfg["data"]
    category = resolve_category(data)
    run_dir = output_dir(data, category)
    world_size = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count() or 1))
    options = training_options(cfg["training"], world_size)
    seed = options["seed"]
    set_seed(seed)
    train_args = TrainingArguments(
        output_dir=str(run_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=[],
        deepspeed=cfg["deepspeed"] if args.deepspeed else None,
        **options,
    )

    paths = alignment_paths(data, category)
    sid_index = json.loads(paths["index_file"].read_text(encoding="utf-8"))
    model, tokenizer = load_model_and_tokenizer(cfg["model"], sid_index, options["bf16"])
    max_length = cfg["model"]["max_length"]
    tasks, valid = alignment_datasets(paths, tokenizer, max_length, category, seed)
    if args.annotations:
        tasks.extend(annotation_datasets(args.annotations, data, category, sid_index, tokenizer, max_length))
    if train_args.process_index == 0:
        print(f"SID index: {paths['index_file']}, seed={seed}, batch={cfg['training']['batch_size']}, "
              f"grad_accum={train_args.gradient_accumulation_steps}, lr={train_args.learning_rate}")
        print([(type(task).__name__, len(task)) for task in tasks], flush=True)

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ConcatDataset(tasks),
        eval_dataset=valid,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        processing_class=tokenizer,
    )
    trainer.train()
    model_dir = run_dir / "model"
    trainer.save_model(str(model_dir))
    if trainer.is_world_process_zero():
        (model_dir / "sid_index.json").write_text(json.dumps(sid_index), encoding="utf-8")


if __name__ == "__main__":
    main()
