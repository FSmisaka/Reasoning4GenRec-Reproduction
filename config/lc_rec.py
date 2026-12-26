CONFIG = {
    "data": {
        "root": "data/raw/Amazon",
        "categories": {
            "games": "Video_Games",
            "office": "Office_Products",
            "industrial": "Industrial_and_Scientific",
        },
        "output_root": "runs/lc_rec_qwen3",
        "max_history": 20,
    },
    "model": {
        "name": "../Qwen3-1.7B",
        "max_length": 1024,
    },
    "training": {
        "seed": 42,
        "num_train_epochs": 4,
        "batch_size": 1024,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "learning_rate": 3e-4,
        "optim": "adamw_torch",
        "lr_scheduler_type": "linear",
        "warmup_steps": 20,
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
        "name": "../Qwen3-8B",
        "batch_size": 8,
        "max_new_tokens": 96,
    },
    "evaluation": {
        "batch_size": 8,
        "num_beams": 10,
        "k_list": [1, 5, 10],
    },
}
