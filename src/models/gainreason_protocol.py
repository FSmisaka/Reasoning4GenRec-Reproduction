"""Reasoning and answer boundaries for GainReason and SIDReasoner checkpoints."""

from dataclasses import dataclass

from src.data.gainreason import (
    REASONING_CLOSE,
    SID_AFTER_REASONING,
    SID_BEGIN_TOKEN,
    SID_END_TOKEN,
    chat_prompt_ids,
    reasoning_prompt_ids,
)
from src.data.sidreasoner_rl_data import RECOMMENDATION_SYSTEM_PROMPT, reasoning_recommendation_prompt
from src.models.gainreason import token_id


@dataclass(frozen=True)
class ReasoningProtocol:
    name: str
    close_id: int
    eos_ids: tuple[int, ...]
    reasoning_stop_ids: tuple[int, ...]
    response_stop_ids: tuple[int, ...]
    answer_prefix: tuple[int, ...]
    newline: tuple[int, ...]

    def prompt_ids(self, tokenizer, history):
        if self.name == "gainreason":
            return reasoning_prompt_ids(tokenizer, history)
        return chat_prompt_ids(
            tokenizer,
            reasoning_recommendation_prompt(", ".join(history)),
            thinking=True,
            system_prompt=RECOMMENDATION_SYSTEM_PROMPT,
        )


def reasoning_protocol(tokenizer, model):
    """Select the output format from the checkpoint tokenizer's SID boundaries."""
    vocab = tokenizer.get_vocab()
    has_boundary = SID_BEGIN_TOKEN in vocab
    begin_id = token_id(tokenizer, SID_BEGIN_TOKEN) if has_boundary else None
    close_id = token_id(tokenizer, REASONING_CLOSE)
    model_eos = model.generation_config.eos_token_id
    if isinstance(model_eos, int):
        model_eos = [model_eos]
    eos_ids = set(model_eos or ())
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)
    reasoning_stop_ids = eos_ids | {close_id}
    response_stop_ids = eos_ids.copy()
    if begin_id is not None:
        reasoning_stop_ids.add(begin_id)
        if SID_END_TOKEN in vocab:
            response_stop_ids.add(token_id(tokenizer, SID_END_TOKEN))

    suffix = SID_AFTER_REASONING if has_boundary else "\n\n"
    return ReasoningProtocol(
        name="gainreason" if has_boundary else "sidreasoner",
        close_id=close_id,
        eos_ids=tuple(sorted(eos_ids)),
        reasoning_stop_ids=tuple(sorted(reasoning_stop_ids)),
        response_stop_ids=tuple(sorted(response_stop_ids)),
        answer_prefix=(close_id, *tokenizer.encode(suffix, add_special_tokens=False)),
        newline=tuple(tokenizer.encode("\n", add_special_tokens=False)),
    )
