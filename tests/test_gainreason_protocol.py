from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from src.data.sidreasoner_rl_data import RECOMMENDATION_SYSTEM_PROMPT, reasoning_recommendation_prompt
from src.models.gainreason_protocol import reasoning_protocol


@pytest.mark.parametrize("wrapped", [False, True])
def test_checkpoint_protocol_preserves_prompt_and_answer_format(wrapped):
    vocab = {piece: index for index, piece in enumerate((
        "[UNK]", "[EOS]", "</think>", "<think>", "\n", "\n\n", "Below", "When", "Directly",
    ))}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token="[EOS]",
        additional_special_tokens=["</think>", "<think>", "\n", "\n\n"],
        chat_template="{{ messages[0].content }}{{ messages[1].content }}<think>{{ '\\n' }}",
    )
    if wrapped:
        tokenizer.add_tokens(["<|sid_begin|>", "<|sid_end|>"])
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[tokenizer.eos_token_id, 20]))
    protocol = reasoning_protocol(tokenizer, model)
    history = ("<a_1><b_2><c_3>", "<a_4><b_5><c_6>")
    prompt = protocol.prompt_ids(tokenizer, history)
    assert prompt[-2:] == [vocab["<think>"], vocab["\n"]]
    close = vocab["</think>"]
    assert protocol.eos_ids == (tokenizer.eos_token_id, 20)
    assert close in protocol.reasoning_stop_ids
    assert close not in protocol.eos_ids

    if wrapped:
        sid_begin = tokenizer.convert_tokens_to_ids("<|sid_begin|>")
        sid_end = tokenizer.convert_tokens_to_ids("<|sid_end|>")
        assert protocol.name == "gainreason"
        assert vocab["When"] in prompt
        assert protocol.answer_prefix == (close, vocab["\n\n"], sid_begin)
        assert sid_begin in protocol.reasoning_stop_ids
        assert sid_end in protocol.response_stop_ids
        assert sid_end not in protocol.eos_ids
    else:
        assert protocol.name == "sidreasoner"
        assert vocab["Below"] in prompt and vocab["Directly"] in prompt
        assert set(protocol.reasoning_stop_ids) == {*protocol.eos_ids, close}
        assert protocol.answer_prefix == (close, vocab["\n\n"])
        assert protocol.response_stop_ids == protocol.eos_ids
        expected = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": RECOMMENDATION_SYSTEM_PROMPT},
                {"role": "user", "content": reasoning_recommendation_prompt(", ".join(history))},
            ],
            add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=True,
        )
        assert prompt == expected
