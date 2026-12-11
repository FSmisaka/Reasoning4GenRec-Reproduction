import torch
import torch.nn.functional as F
from torch import nn
from transformers import GPT2Config, GPT2Model


class Projection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, width)
        nn.init.zeros_(self.linear.weight)

    def forward(self, states):
        return states + F.silu(self.linear(states))


class RPG(nn.Module):
    def __init__(self, codes, codebook_size, temperature, **backbone):
        super().__init__()
        self.num_codebooks = codes.size(1)
        self.codebook_size = codebook_size
        self.temperature = temperature
        offsets = codebook_size * torch.arange(self.num_codebooks) + 1
        self.register_buffer(
            "item_tokens", F.pad(codes + offsets, (0, 0, 1, 0)), persistent=False,
        )
        eos = self.num_codebooks * codebook_size + 1
        self.gpt2 = GPT2Model(GPT2Config(
            vocab_size=eos + 1, pad_token_id=0, bos_token_id=None, eos_token_id=eos,
            use_cache=False, **backbone,
        ))
        self.projections = nn.ModuleList(Projection(backbone["n_embd"]) for _ in range(self.num_codebooks))

    def codebook_weights(self):
        weights = self.gpt2.wte.weight[1:-1].reshape(self.num_codebooks, self.codebook_size, -1)
        return F.normalize(weights, dim=-1)

    def forward(self, histories):
        mask = histories.ne(0)
        embeddings = self.gpt2.wte(self.item_tokens[histories]).mean(dim=-2)
        hidden = self.gpt2(inputs_embeds=embeddings, attention_mask=mask).last_hidden_state
        last = hidden[torch.arange(len(histories), device=histories.device), mask.sum(dim=1) - 1]
        projected = F.normalize(torch.stack([head(last) for head in self.projections], dim=1), dim=-1)
        return torch.einsum("bld,lcd->blc", projected, self.codebook_weights()) / self.temperature

    def loss(self, histories, targets):
        logits = self(histories)
        codes = (self.item_tokens[targets] - 1) % self.codebook_size
        return F.cross_entropy(logits.flatten(0, 1), codes.flatten())
