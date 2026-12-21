import einops
import torch
import torch.nn as nn
from torch import Tensor

from gpt2.config import Config


class LayerNorm(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.w = nn.Parameter(torch.ones(self.cfg.d_model))  # shape (768,)
        self.b = nn.Parameter(torch.zeros(self.cfg.d_model))  # shape (768,)

    def forward(self, residual: Tensor) -> Tensor:
        mean = residual.mean(dim=-1, keepdim=True)
        var = residual.var(dim=-1, keepdim=True, unbiased=False)
        norm = (residual - mean) / torch.sqrt(var + self.cfg.layer_norm_eps)
        return norm * self.w + self.b


class Embed(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_E = nn.Parameter(torch.empty(cfg.d_vocab, cfg.d_model))

        nn.init.normal_(self.W_E, std=cfg.init_range)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.W_E[
            tokens
        ]  # Indexes current embeddings (W_E) so only input token embeddings are returned


class PosEmbed(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_pos = nn.Parameter(torch.empty(cfg.n_ctx, cfg.d_model))

        nn.init.normal_(self.W_pos, std=cfg.init_range)

    def forward(self, tokens: Tensor) -> Tensor:
        batch, seq_len = tokens.shape
        pos_rows = self.W_pos[:seq_len]
        out = einops.repeat(pos_rows, "seq d -> batch seq d", batch=batch)

        return out


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_Q = nn.Parameter(torch.empty(cfg.n_heads, cfg.d_model, cfg.d_head))
        self.W_K = nn.Parameter(torch.empty(cfg.n_heads, cfg.d_model, cfg.d_head))
        self.W_V = nn.Parameter(torch.empty(cfg.n_heads, cfg.d_model, cfg.d_head))
        self.W_O = nn.Parameter(torch.empty(cfg.n_heads, cfg.d_head, cfg.d_model))

        nn.init.normal_(self.W_Q, std=cfg.init_range)
        nn.init.normal_(self.W_K, std=cfg.init_range)
        nn.init.normal_(self.W_V, std=cfg.init_range)
        nn.init.normal_(self.W_O, std=cfg.init_range)

        self.b_Q = nn.Parameter(torch.zeros(cfg.n_heads, cfg.d_head))
        self.b_K = nn.Parameter(torch.zeros(cfg.n_heads, cfg.d_head))
        self.b_V = nn.Parameter(torch.zeros(cfg.n_heads, cfg.d_head))
        self.b_O = nn.Parameter(torch.zeros(cfg.d_model))

    def forward(self, x: Tensor) -> Tensor:
        q = (
            einops.einsum(
                x,
                self.W_Q,
                "batch pos d_model, n_heads d_model d_head -> batch pos n_heads d_head",
            )
            + self.b_Q
        )
        k = (
            einops.einsum(
                x,
                self.W_K,
                "batch pos d_model, n_heads d_model d_head -> batch pos n_heads d_head",
            )
            + self.b_K
        )
        v = (
            einops.einsum(
                x,
                self.W_V,
                "batch pos d_model, n_heads d_model d_head -> batch pos n_heads d_head",
            )
            + self.b_V
        )

        scores = einops.einsum(
            q,
            k,
            "batch pos_q n_heads d_head, batch pos_k n_heads d_head ->  batch n_heads pos_q pos_k",
        )
        scores = scores / (self.cfg.d_head**0.5)

        seq_len = scores.shape[-1]
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=scores.device), diagonal=1
        ).bool()
        scores = scores.masked_fill(
            mask, float("-inf")
        )  # scores with the masked positions set to minus infinity

        pattern = scores.softmax(dim=-1)
        z = einops.einsum(
            pattern,
            v,
            "batch n_heads pos_q pos_k, batch pos_k n_heads d_head -> batch pos_q n_heads d_head",
        )

        out = (
            einops.einsum(
                z,
                self.W_O,
                "batch pos_q n_heads d_head, n_heads d_head d_model -> batch pos_q d_model",
            )
            + self.b_O
        )

        return out
