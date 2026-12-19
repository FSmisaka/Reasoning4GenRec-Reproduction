import ast
import hashlib
import html
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from config import load_config
from src.data.rpg import output_dir, read_split


def clean_text(value):
    text = html.unescape(str(value)).strip()
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"[^\x00-\x7f]", " ", text)


def metadata_sentence(item_id, item):
    parts = []
    for field in ("title", "price", "brand", "feature", "categories", "description"):
        value = item.get(field)
        if value is None or value == "":
            continue
        if field in ("feature", "categories", "description") and isinstance(value, str) and value.lstrip().startswith("["):
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                pass
        if isinstance(value, list):
            if value and isinstance(value[0], list):
                parts.append(", ".join(clean_text(word)[:-1] for group in value for word in group) + ".")
            else:
                parts.append("".join(map(clean_text, value)))
        elif isinstance(value, float):
            parts.append(f"{value}.")
        else:
            parts.append(clean_text(value))
    return " ".join(parts).strip() or f"Amazon item {item_id}"


def encode_sentences(texts, model_name, batch_size):
    model_path = Path(model_name).expanduser()
    is_local = model_path.is_absolute() or model_name.startswith(("./", "../")) or model_path.is_dir()
    if is_local or model_name.startswith("sentence-transformers/"):
        if is_local and not (model_path / "modules.json").is_file():
            raise FileNotFoundError(f"Missing Sentence-Transformers modules.json in {model_path}")
        from sentence_transformers import SentenceTransformer
        from src.train.common import pick_device

        model = SentenceTransformer(
            str(model_path) if is_local else model_name,
            device=pick_device(), local_files_only=is_local,
        )
        return model.encode(texts, batch_size=batch_size, show_progress_bar=True)

    import tiktoken
    from openai import OpenAI
    from tqdm import tqdm

    tokenizer = tiktoken.get_encoding("cl100k_base")
    client = OpenAI()
    batch_size = min(batch_size, 2048)
    vectors, batch, token_count = [], [], 0
    with tqdm(total=len(texts), desc="RPG embeddings") as progress:
        for text in texts:
            tokens = tokenizer.encode_ordinary(text)[:8191]
            if len(batch) == batch_size or token_count + len(tokens) > 300_000:
                vectors.extend(embed_batch(client, model_name, batch))
                progress.update(len(batch))
                batch, token_count = [], 0
            batch.append(tokens)
            token_count += len(tokens)
        vectors.extend(embed_batch(client, model_name, batch))
        progress.update(len(batch))
    return np.asarray(vectors, dtype=np.float32)


def embed_batch(client, model_name, batch):
    response = client.embeddings.create(model=model_name, input=batch)
    return [row.embedding for row in sorted(response.data, key=lambda row: row.index)]


def cached_embeddings(out_dir, texts, cfg):
    key = hashlib.sha256(json.dumps([cfg["encoder"], texts]).encode()).hexdigest()[:16]
    path = out_dir / f"embeddings-{key}.npy"
    if path.exists():
        return np.load(path)
    embeddings = encode_sentences(texts, cfg["encoder"], cfg["embedding_batch_size"])
    with TemporaryDirectory(dir=out_dir) as tmp:
        temporary = Path(tmp) / path.name
        np.save(temporary, embeddings)
        temporary.replace(path)
    return embeddings


def fit_opq(embeddings, train_mask, cfg, seed):
    import faiss
    from sklearn.decomposition import PCA

    levels, size = cfg["num_codebooks"], cfg["codebook_size"]
    bits = size.bit_length() - 1
    if size < 2 or size != 1 << bits:
        raise ValueError("RPG codebook_size must be a power of two greater than one")
    embeddings = PCA(n_components=cfg["pca_dim"], whiten=True, random_state=seed).fit_transform(embeddings)
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    faiss.omp_set_num_threads(cfg["faiss_threads"])
    index = faiss.index_factory(
        embeddings.shape[1], f"OPQ{levels},IVF1,PQ{levels}x{bits}", faiss.METRIC_INNER_PRODUCT,
    )
    index.train(embeddings[train_mask])
    index.add(embeddings)
    lists = faiss.extract_index_ivf(index).invlists
    packed = faiss.rev_swig_ptr(lists.get_codes(0), len(embeddings) * lists.code_size)
    packed = packed.reshape(len(embeddings), lists.code_size)
    unpacked = np.unpackbits(packed, axis=1, bitorder="little")[:, :levels * bits]
    return unpacked.reshape(-1, levels, bits) @ (1 << np.arange(bits))


def build_sids(cfg, category):
    data_cfg, sid_cfg = cfg["data"], cfg["sid"]
    root = Path(data_cfg["root"])
    with (root / "index" / f"{category}.item.json").open(encoding="utf-8") as handle:
        items = json.load(handle)
    item_ids = sorted(items, key=int)
    training_items = set()
    for history, target in read_split(root, category, "train"):
        training_items.update(history)
        training_items.add(target)
    train_mask = np.array([int(item) in training_items for item in item_ids])
    out_dir = output_dir(data_cfg, category)
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = [metadata_sentence(item, items[item]) for item in item_ids]
    embeddings = cached_embeddings(out_dir, texts, sid_cfg)
    codes = fit_opq(embeddings, train_mask, sid_cfg, cfg["training"]["seed"])
    path = out_dir / "sid.json"
    with TemporaryDirectory(dir=out_dir) as tmp:
        temporary = Path(tmp) / path.name
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump({"config": sid_cfg, "codes": dict(zip(item_ids, codes.tolist()))}, handle)
        temporary.replace(path)
    print(f"RPG SID: {codes.shape[0]} items × {codes.shape[1]} tokens -> {path}")


def main():
    from src.train.common import resolve_category

    cfg = load_config("rpg")
    if "index" in cfg["sid"]:
        print("RQ-VAE uses an existing index. Run src.train.rpg directly.")
        return
    build_sids(cfg, resolve_category(cfg["data"]))


if __name__ == "__main__":
    main()
