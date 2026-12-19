from tokenizers import Tokenizer, models, normalizers
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from src.data.lc_rec import InstructionDataset, PROMPTS
from src.eval.lc_rec import catalog_tokens, ranked_items
from src.models.lc_rec import load_model_and_tokenizer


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
