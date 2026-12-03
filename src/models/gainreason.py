"""Shared Qwen3 model and checkpoint utilities for GainReason."""

import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config.gainreason import CONFIG
from src.data.gainreason import SID_BEGIN_TOKEN, SID_END_TOKEN


def stage_dir(category, stage, *, output_dir=None):
    return Path(output_dir or CONFIG["training"]["output_dir"]) / category / stage


def checkpoint_path(category, stage, *, output_dir=None):
    return stage_dir(category, stage, output_dir=output_dir) / "final_checkpoint"


def resolve_dtype(dtype):
    if dtype == "auto":
        return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    if dtype not in {"float32", "bfloat16"}:
        raise ValueError("GainReason model.dtype 必须是 auto、float32 或 bfloat16")
    return getattr(torch, dtype)


def load_model(path, dtype, *, attn_implementation=None):
    if isinstance(path, Path) or str(path).startswith((".", "/", "~")) or str(path).count("/") > 1:
        path = Path(path).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"GainReason 模型目录不存在: {path}")
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.eos_token is None:
        raise ValueError("GainReason tokenizer 缺少 EOS token")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=resolve_dtype(dtype), **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def extend_sid_tokens(model, tokenizer, sid_index_path):
    with open(sid_index_path, encoding="utf-8") as source:
        index = json.load(source)
    sid_tokens = sorted({token for sid in index.values() for token in sid})
    added = tokenizer.add_tokens([*sid_tokens, SID_BEGIN_TOKEN, SID_END_TOKEN])
    if added:
        model.resize_token_embeddings(len(tokenizer))


def token_id(tokenizer, token):
    token_id = tokenizer.get_vocab().get(token)
    if token_id is None or tokenizer.encode(token, add_special_tokens=False) != [token_id]:
        raise ValueError(f"GainReason tokenizer 缺少独立的 {token!r} token")
    return token_id


def sid_token_ids(tokenizer, sid):
    pieces = re.findall(r"<[a-d]_\d+>", sid)
    encoded = tokenizer.encode(sid, add_special_tokens=False)
    if not pieces or "".join(pieces) != sid or tokenizer.convert_ids_to_tokens(encoded) != pieces:
        raise ValueError(f"SID {sid!r} 与模型词表不匹配，请检查数据集与 Stage 1 checkpoint")
    return encoded
