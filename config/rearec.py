CONFIG = {
    "data": {
        "root": "data/raw/Amazon",
        "categories": {
            "games": "Video_Games",
            "office": "Office_Products",
            "industrial": "Industrial_and_Scientific",
        },
    },
    "model": {
        "max_seq_len": 50,
        "hidden_size": 256,
        "n_layers": 2,
        "n_heads": 2,
        "inner_size": 300,
        "dropout": 0.5,
        "input_dropout": 0.2,
        "layer_norm_eps": 1e-12,
        "init_std": 0.02,
        "reason_steps": 2,
    },
    "erl": {"kl_weight": 0.05},
    "prl": {
        "temperature": 0.07,
        "temperature_decay": 5.0,
        "noise_std": 0.01,
        "warmup_epochs": 2,
    },
    "training": {
        "output_root": "runs/rearec",
        "batch_size": 2048,
        "epochs": 300,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "patience": 10,
        "seed": 0,
    },
    "evaluation": {"batch_size": 1024, "k_list": [5, 10, 20]},
}
