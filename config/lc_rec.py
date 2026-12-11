CONFIG = {
    "data": {
        "root": "data/raw/Amazon",
        "categories": {
            "games": "Video_Games",
            "office": "Office_Products",
            "industrial": "Industrial_and_Scientific",
        },
        "output_root": "runs/lc_rec",
        "max_history": 20,
        "fusion_samples": 100000,
    },
    "model": {
        "name": "huggyllama/llama-7b",
        "max_length": 2048,
    },
    "training": {
        "seed": 42,
        "num_train_epochs": 4,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 2,
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "optim": "adamw_torch",
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.01,
        "bf16": True,
        "gradient_checkpointing": True,
        "logging_steps": 10,
        "save_total_limit": 2,
    },
    "deepspeed": {
        "bf16": {"enabled": "auto"},
        "zero_optimization": {
            "stage": 3,
            "stage3_gather_16bit_weights_on_model_save": True,
        },
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
    },
    "teacher": {
        "name": "Qwen/Qwen2.5-7B-Instruct",
        "batch_size": 8,
        "max_new_tokens": 96,
    },
    "evaluation": {
        "batch_size": 8,
        "num_beams": 20,
        "k_list": [1, 5, 10],
    },
}
