import torch

from gpt2.config import Config
from gpt2.model import Attention,Embed, LayerNorm, PosEmbed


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

    ref = torch.nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)

    with torch.no_grad():
        ln.w.copy_(torch.randn(cfg.d_model))
        ln.b.copy_(torch.randn(cfg.d_model))
        ref.weight.copy_(ln.w)
        ref.bias.copy_(ln.b)

    ln_out = ln(x)
    ref_out = ref(x)

    torch.testing.assert_close(ln_out, ref_out)


def test_embed_shape():
    cfg = Config()
    embed = Embed(cfg)
    tokens = torch.randint(0, cfg.d_vocab, (2, 4))

    out = embed(tokens)

    assert out.shape == (2, 4, cfg.d_model)


def test_embed_picks_correct_row():
    cfg = Config()
    embed = Embed(cfg)
    tokens = torch.randint(0, cfg.d_vocab, (2, 4))

    out = embed(tokens)

    first_token_id = tokens[0, 0]
    torch.testing.assert_close(out[0, 0], embed.W_E[first_token_id])

def test_pos_embed_shape():
    cfg = Config()
    pos_embed = PosEmbed(cfg)
    tokens = torch.randint(0, cfg.d_vocab, (2, 5))

    out = pos_embed(tokens)

    assert out.shape == (2, 5, cfg.d_model)


def test_pos_embed_values():
    cfg = Config()
    pos_embed = PosEmbed(cfg)
    tokens = torch.randint(0, cfg.d_vocab, (2, 5))

    out = pos_embed(tokens)

    for b in range(2):          # every sentence
        for p in range(5):      # every position
            torch.testing.assert_close(out[b, p], pos_embed.W_pos[p])


def test_pos_embed_ignores_token_ids():
    cfg = Config()
    pos_embed = PosEmbed(cfg)
    tokens_a = torch.randint(0, cfg.d_vocab, (2, 5))
    tokens_b = torch.randint(0, cfg.d_vocab, (2, 5))

    torch.testing.assert_close(pos_embed(tokens_a), pos_embed(tokens_b))


def test_attention_param_shapes():
    cfg = Config()
    attn = Attention(cfg)

    assert attn.W_Q.shape == (cfg.n_heads, cfg.d_model, cfg.d_head)
    assert attn.W_K.shape == (cfg.n_heads, cfg.d_model, cfg.d_head)
    assert attn.W_V.shape == (cfg.n_heads, cfg.d_model, cfg.d_head)
    assert attn.W_O.shape == (cfg.n_heads, cfg.d_head, cfg.d_model)
    assert attn.b_Q.shape == (cfg.n_heads, cfg.d_head)
    assert attn.b_K.shape == (cfg.n_heads, cfg.d_head)
    assert attn.b_V.shape == (cfg.n_heads, cfg.d_head)
    assert attn.b_O.shape == (cfg.d_model,)
