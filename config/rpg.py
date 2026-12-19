import os


CONFIG = {
    "data": {
        "root": "data/raw/Amazon",
        "categories": {
            "games": "Video_Games",
            "office": "Office_Products",
            "industrial": "Industrial_and_Scientific",
        },
        "output_root": "runs/rpg",
    },
    "sid": {
        "type": "opq",
        "encoder": "sentence-transformers/sentence-t5-base",
        "embedding_batch_size": 512,
        "pca_dim": 128,
        "num_codebooks": 32,
        "codebook_size": 256,
        "faiss_threads": 32,
    },
    "model": {
        "n_positions": 50,
        "n_embd": 448,
        "n_layer": 2,
        "n_head": 4,
        "n_inner": 1024,
        "activation_function": "gelu_new",
        "resid_pdrop": 0.0,
        "embd_pdrop": 0.5,
        "attn_pdrop": 0.5,
        "layer_norm_epsilon": 1e-12,
        "initializer_range": 0.02,
        "temperature": 0.07,
    },
    "training": {
        "seed": 2024,
        "batch_size": 256,
        "lr": 0.0003,
        "weight_decay": 0.0,
        "warmup_steps": 10000,
        "epochs": 150,
        "max_grad_norm": 1.0,
        "patience": 20,
    },
    "evaluation": {
        "batch_size": 32,
        "k_list": [5, 10],
        "num_beams": 50,
        "n_edges": 50,
        "propagation_steps": 3,
        "chunk_size": 1024,
    },
}

source = os.environ.get("RPG_SID", "opq")
if source != "opq":
    index = {
        "rqvae": CONFIG["data"]["root"] + "/index/{category}.index.json",
        "rqvae_official": "data/raw_official_backup/{category}/{category}.index.json",
        "rqvae_own": "runs/rqvae/{category}/index.own.json",
    }[source]
    CONFIG["data"]["output_root"] = f"runs/rpg_{source}"
    CONFIG["sid"] = {"type": source, "index": index, "num_codebooks": 3, "codebook_size": 256}
    CONFIG["evaluation"]["stable_ties"] = True
