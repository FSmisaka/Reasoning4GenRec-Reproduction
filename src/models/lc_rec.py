import torch
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def load_model_and_tokenizer(settings, sid_index, bf16=False):
    tokenizer = AutoTokenizer.from_pretrained(
        settings["name"], model_max_length=settings["max_length"], padding_side="left"
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokens = sorted({token for sid in sid_index.values() for token in sid})
    tokenizer.add_tokens([AddedToken(token, normalized=False) for token in tokens])
    model = AutoModelForCausalLM.from_pretrained(
        settings["name"], torch_dtype=torch.bfloat16 if bf16 else None
    )
    model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.generation_config = GenerationConfig(
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return model, tokenizer
