import torch
from torch import nn
from torch.nn import functional as F


class EncoderLayer(nn.Module):
    def __init__(self, hidden_size, n_heads, inner_size, dropout, eps):
        super().__init__()
        self.n_heads = n_heads
        self.head_size = hidden_size // n_heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, inner_size), nn.GELU(),
            nn.Linear(inner_size, hidden_size),
        )
        self.dropout = nn.Dropout(dropout)
        self.attn_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.ffn_norm = nn.LayerNorm(hidden_size, eps=eps)

    def forward(self, x, mask, cache):
        batch, length, hidden_size = x.shape
        q, k, v = self.qkv(x).view(
            batch, length, 3, self.n_heads, self.head_size,
        ).permute(2, 0, 3, 1, 4).unbind(0)
        if cache is not None:
            k = torch.cat((cache[0], k), dim=-2)
            v = torch.cat((cache[1], v), dim=-2)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, length, hidden_size)
        x = self.attn_norm(x + self.dropout(self.output(attended)))
        return self.ffn_norm(x + self.dropout(self.ffn(x))), (k, v)


class ReaRec(nn.Module):
    def __init__(
        self, n_items, max_seq_len, hidden_size, n_layers, n_heads, inner_size,
        dropout, input_dropout, layer_norm_eps, init_std, reason_steps,
    ):
        super().__init__()
        self.item_embedding = nn.Embedding(n_items + 1, hidden_size, padding_idx=0)
        self.item_position = nn.Embedding(max_seq_len, hidden_size)
        self.reason_position = nn.Embedding(reason_steps, hidden_size)
        self.input_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.input_dropout = nn.Dropout(input_dropout)
        self.layers = nn.ModuleList(
            EncoderLayer(hidden_size, n_heads, inner_size, dropout, layer_norm_eps)
            for _ in range(n_layers)
        )
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    module.weight.normal_(std=init_std)
                if isinstance(module, nn.Linear):
                    module.bias.zero_()

    def _encode(self, x, mask, cache):
        x = self.input_dropout(self.input_norm(x))
        updated_cache = []
        for layer, past in zip(self.layers, cache):
            x, kv = layer(x, mask, past)
            updated_cache.append(kv)
        return x, updated_cache

    def forward(self, histories, noise_std=0.0):
        batch, width = histories.shape
        positions = torch.arange(width, device=histories.device)
        x = self.item_embedding(histories) + self.item_position(positions)
        valid = histories.ne(0)
        if noise_std:
            x, valid = x.repeat(2, 1, 1), valid.repeat(2, 1)

        keys = valid[:, None, None, :]
        causal = positions[:, None] >= positions[None, :]
        x, cache = self._encode(x, keys & causal, [None] * len(self.layers))
        last = valid.sum(dim=1) - 1
        state = x[torch.arange(len(x), device=x.device), last]
        states = [state]
        for position in self.reason_position.weight:
            token = state[:batch] + position
            if noise_std:
                noisy = token + torch.randn_like(token) * noise_std
                token = torch.cat((token, noisy), dim=0)
            keys = F.pad(keys, (0, 1), value=True)
            x, cache = self._encode(token[:, None, :], keys, cache)
            state = x[:, 0]
            states.append(state)
        return torch.stack(states, dim=1)

    def _item_scores(self, states):
        return F.linear(states, self.item_embedding.weight[1:])

    @staticmethod
    def _next_item_loss(log_probs, targets):
        labels = (targets - 1)[:, None, None].expand(-1, log_probs.size(1), 1)
        return -log_probs.gather(-1, labels).sum(dim=1).mean()

    def erl_loss(self, histories, targets, *, kl_weight):
        log_probs = self._item_scores(self(histories)).log_softmax(dim=-1)
        probs = log_probs.exp()
        pairwise_kl = (probs * log_probs).sum(dim=-1, keepdim=True)
        pairwise_kl = pairwise_kl - probs @ log_probs.transpose(1, 2)
        diversity = pairwise_kl.triu(diagonal=1).sum(dim=(1, 2)).mean()
        return self._next_item_loss(log_probs, targets) - kl_weight * diversity

    def prl_loss(self, histories, targets, *, temperature, temperature_decay, noise_std):
        batch = histories.size(0)
        states = self(histories, noise_std)
        clean = states[:batch]
        steps = torch.arange(clean.size(1) - 1, -1, -1, device=clean.device)
        temperatures = temperature * temperature_decay ** steps
        logits = F.linear(clean, self.item_embedding.weight) / temperatures[:, None]
        step_losses = F.cross_entropy(
            logits.flatten(0, 1), targets.repeat_interleave(clean.size(1)), reduction="none",
        ).view(batch, -1)
        loss = step_losses[:, -1].mean()
        if clean.size(1) == 1:
            return loss
        loss = loss + step_losses[:, :-1].mean()
        if noise_std:
            noisy = states[batch:, 1:]
            similarity = noisy.transpose(0, 1) @ clean[:, 1:].permute(1, 2, 0)
            labels = torch.arange(batch, device=clean.device).expand_as(similarity[..., 0])
            loss = loss + F.cross_entropy(similarity.transpose(1, 2) / temperature, labels)
        return loss

    def full_scores(self, histories, method):
        states = self(histories)
        user = states.mean(dim=1) if method == "erl" else states[:, -1]
        return self._item_scores(user)
