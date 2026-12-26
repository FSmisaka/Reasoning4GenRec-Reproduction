import json
import string

import pandas as pd
from tokenizers import Tokenizer, models, normalizers
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from config.lc_rec import CONFIG
from src.data.lc_rec import InstructionDataset, PROMPTS, alignment_datasets, alignment_paths, sid_prompt_ids
from src.eval.lc_rec import catalog_tokens, ranked_items
from src.models.lc_rec import load_model_and_tokenizer
from src.train.lc_rec import training_options


def test_sidreasoner_alignment_and_eval_prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("LC_REC_SID_ROOT", str(tmp_path / "official"))
    paths = alignment_paths({"root": tmp_path}, "Video_Games")
    paths["index_file"].parent.mkdir(parents=True)
    paths["item_file"].parent.mkdir()
    index = {str(i): [f"<{letter}_{i}>" for letter in "abc"] for i in (0, 1)}
    paths["index_file"].write_text(json.dumps(index))
    paths["item_file"].write_text(json.dumps({
        "0": {"title": "Alpha", "description": "first"},
        "1": {"title": "Beta", "description": "second"},
    }))
    history, target = ("".join(tokens) for tokens in index.values())
    row = dict(history_item_id=[0], item_id=1, history_item_title=["Alpha"], item_title="Beta",
               history_item_sid=[history], item_sid=target)
    for split in ("train_file", "valid_file"):
        pd.DataFrame([row]).to_csv(paths[split], index=False)

    vocab = {c: i for i, c in enumerate(string.printable)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.BPE(vocab, [])), eos_token="</s>",
        chat_template=(
            "{% for m in messages %}{{ m.role + ':' + m.content + eos_token }}{% endfor %}"
            "{% if add_generation_prompt and not enable_thinking %}assistant:{% endif %}"
        ),
    )
    tokenizer.add_tokens(index["0"] + index["1"])
    tasks, valid = alignment_datasets(paths, tokenizer, 1024, "Video_Games", 42)
    assert [len(t) for t in tasks] == [1, 4, 1, 1, 1]
    answers = [history, target]
    expected = [target, "Alpha", "Beta", *answers, "Beta", '"Beta"\n', target]
    assert [[v for v in row["labels"] if v != -100] for t in tasks for row in t] == [
        tokenizer.encode(answer, add_special_tokens=False) for answer in expected
    ]
    prefix = sid_prompt_ids(tokenizer, history, 1024)
    code = tokenizer.convert_tokens_to_ids(index["1"])
    assert valid[0] == tasks[0][0]
    assert valid[0]["input_ids"] == prefix + code + [tokenizer.eos_token_id]
    assert valid[0]["labels"] == [-100] * len(prefix) + code + [-100]


def test_global_batch_size():
    for world_size in (1, 4):
        opts = training_options(CONFIG["training"], world_size)
        assert opts["per_device_train_batch_size"] * opts["gradient_accumulation_steps"] * world_size == 1024
        assert opts["learning_rate"] == 3e-4


def test_adjacent_sid_tokens_match_generation_after_reload(tmp_path):
    backend = Tokenizer(models.BPE({"<unk>": 0, "<s>": 1, "</s>": 2}, [], unk_token="<unk>"))
    backend.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    ).save_pretrained(tmp_path)
    LlamaForCausalLM(LlamaConfig(
        vocab_size=3, hidden_size=16, intermediate_size=32, num_attention_heads=2, num_hidden_layers=1
    )).save_pretrained(tmp_path)

    index = {"0": ["<a_216>", "<b_53>", "<c_212>"]}
    _, tokenizer = load_model_and_tokenizer({"name": tmp_path, "max_length": 256}, index)
    sid = "".join(index["0"])
    row = {"history": f"{sid}, {sid}", "sid": sid}
    example = InstructionDataset([row], PROMPTS["seqrec"][:1], tokenizer, 256)[0]
    tokenizer.save_pretrained(tmp_path)
    reloaded = AutoTokenizer.from_pretrained(tmp_path, padding_side="left")
    catalog, _ = catalog_tokens(reloaded, index)
    code = reloaded.convert_tokens_to_ids(index["0"])
    assert list(catalog) == [tuple(code)]
    assert [v for v in example["labels"] if v != -100] == code + [reloaded.eos_token_id]
    assert [v for v in example["input_ids"] if v in code] == code * 3
    assert reloaded.encode(sid, add_special_tokens=False) == code


def test_legacy_sid_beams_use_training_encoding_and_stop_at_eos():
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "x": 3, "y": 4}
    backend = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="</s>", pad_token="</s>",
        model_input_names=["input_ids", "attention_mask"],
    )
    index = {"0": ["x", "yy"], "1": ["y", "x"], "2": ["y", "x"]}
    catalog, allowed = catalog_tokens(tokenizer, index)
    assert catalog == {(3, 4, 4): [0], (4, 3): [1, 2]}
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=5, hidden_size=16, intermediate_size=32, num_attention_heads=2, num_hidden_layers=1
    )).eval()
    ranked = list(ranked_items(model, tokenizer, [[1], [1]], catalog, allowed, 2))
    assert len(ranked) == 2
    assert all(items in ([0, 1, 2], [1, 2, 0]) for items in ranked)
