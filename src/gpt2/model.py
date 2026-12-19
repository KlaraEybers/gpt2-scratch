import torch
import torch.nn as nn
from torch import Tensor

from gpt2.config import Config

class LayerNorm(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.w = nn.Parameter(torch.ones(self.cfg.d_model))  # shape (768,)
        self.b = nn.Parameter(torch.zeros(self.cfg.d_model)) # shape (768,)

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
        return self.W_E[tokens]                            # Indexes current embeddings (W_E) so only input token embeddings are returned
