"""GainReason on the same Amazon splits and SID catalog as the other baselines."""

CONFIG = {
    "data": {
        "root": "data/raw/Amazon",
        "categories": {
            "games": "Video_Games",
            "office": "Office_Products",
            "industrial": "Industrial_and_Scientific",
        },
        "max_history": 10,
        # None uses rec_reasoning_verl/<category>/train_reasoning_4step.jsonl.
        "reasoning_file": None,
    },
    "model": {
        "base_model": "../Qwen3-1.7B",
        "dtype": "auto",  # BF16 on supported CUDA devices, FP32 otherwise.
    },
    "teacher": {
        "model": "../Qwen3-8B",
        "batch_size": 4,
        "max_new_tokens": 1024,
        "enable_thinking": False,
        "limit": None,
        "seed": 42,
    },
    "training": {
        "output_dir": "runs/gainreason",
        "itemic": {
            "batch_size": 128,
            "micro_batch_size": 8,
            "epochs": 10,
            "lr": 1e-4,
            "cutoff_len": 1024,
            "warmup_steps": 20,
            "seed": 42,
            "sample": -1,
            "eval_sample": 5000,
            "train_tasks": ("sid_sft", "sid_item_feat", "fusion_seq_rec", "sft_data", "title_history2sid"),
            "patience": 3,
            "save_total_limit": 10,
            "resume_from_checkpoint": None,
            "report_to": "none",
            "gradient_checkpointing": True,
        },
        "activation": {
            "batch_size": 128,
            "micro_batch_size": 16,
            "epochs": 5,
            "lr": 2e-5,
            "cutoff_len": 1024,
            "warmup_steps": 10,
            "seed": 42,
            "sample": -1,
            "save_total_limit": 10,
            "resume_from_checkpoint": None,
            "report_to": "none",
            "gradient_checkpointing": True,
        },
        "rl": {
            # Match the SIDReasoner baseline protocol: one optimizer update per sampling batch.
            # Both batch sizes count global queries.
            "batch_size": 256,
            "micro_batch_size": 256,
            "epochs": 10,
            "lr": 5e-7,
            "group_size": 16,
            "temperature": 1.0,
            "max_reasoning_tokens": 1024,
            "max_segments": 20,
            "pgru_weight": 0.5,
            "pgru_width": 0.2,
            "clip_epsilon": 0.2,
            "advantage_epsilon": 1e-8,
            "seed": 42,
            "limit": None,
            # Per worker. Reduce these for lower-memory devices.
            "rollout_batch_size": 8,
            "forward_batch_size": 4,
            "gradient_checkpointing": True,
            "max_grad_norm": 1.0,
        },
    },
    "evaluation": {
        "batch_size": 4,
        "num_beams": 20,
        "max_reasoning_tokens": 512,
        "k_list": (5, 10),
        "limit": None,
        "output_dir": "results/gainreason",
    },
}
