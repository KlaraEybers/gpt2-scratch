import torch

from gpt2.config import Config
from gpt2.model import LayerNorm

def test_layernorm_shape():
    cfg = Config()
    ln = LayerNorm(cfg)
    x = torch.randn(2, 4, cfg.d_model)

    out = ln(x)

    assert out.shape == x.shape

def test_layernorm_matches_pytorch():
    cfg = Config()
    ln = LayerNorm(cfg)
    x = torch.randn(2, 4, cfg.d_model)

    ref = torch.nn.LayerNorm(cfg.d_model, eps = cfg.layer_norm_eps)

    with torch.no_grad():
        ln.w.copy_(torch.randn(cfg.d_model))
        ln.b.copy_(torch.randn(cfg.d_model))
        ref.weight.copy_(ln.w)
        ref.bias.copy_(ln.b)

    ln_out = ln(x)
    ref_out = ref(x)

    torch.testing.assert_close(ln_out, ref_out)