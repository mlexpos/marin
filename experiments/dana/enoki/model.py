# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Enoki (the scaling-game PyTorch model, adana repo src/models/enoki.py) in haliax.

d = 64 h, L = floor(3 h / 4), head_dim 64, pre-norm LayerNorm without bias (eps 1e-5), QK-LayerNorm over head_dim shared
across heads before RoPE (interleaved pairs, theta 1e4, fp32), FUSED qkv Linear ([q | k | v] along the output, each head-major),
GELU (erf) MLP of width 4 d, untied lm_head, no biases, ScaledGPT init (Linear N(0, 1/fan_in), every c_proj
N(0, 1 / (2 fan_in L)), embedding N(0, 1/d)), GPT-2 vocabulary padded to 50304.

Numerics follow torch.autocast(bfloat16): parameters fp32; Linear / attention matmuls in bf16; LayerNorm, RoPE, softmax and the
loss in fp32. Attention runs through cuDNN flash for training (`attn="cudnn"`) or the plain XLA softmax (`attn="xla"`), which
is the one forward-mode differentiation (the SLQ Gauss-Newton products) can go through.
"""

import dataclasses
import math

import equinox as eqx
import haliax as hax
import haliax.nn as hnn
import jax
import jax.numpy as jnp
from haliax import Axis, NamedArray

COMPUTE = jnp.bfloat16


@dataclasses.dataclass(frozen=True)
class EnokiConfig:
    heads: int = 8
    seq_len: int = 2048
    vocab: int = 50304
    z_loss: float = 1e-4

    @property
    def d(self):
        return 64 * self.heads

    @property
    def layers(self):
        return 3 * self.heads // 4

    @property
    def head_dim(self):
        return 64

    def axes(self):
        return dict(
            Embed=Axis("embed", self.d),
            Qkv=Axis("qkv", 3 * self.heads * self.head_dim),
            AttnOut=Axis("attn_out", self.heads * self.head_dim),
            Part=Axis("part", 3),
            Heads=Axis("heads", self.heads),
            HeadDim=Axis("head_dim", self.head_dim),
            Mlp=Axis("mlp", 4 * self.d),
            Vocab=Axis("vocab", self.vocab),
        )

    def n_params(self):
        d, L = self.d, self.layers
        return 12 * d * d * L + 2 * d * self.vocab


def _normal(key, axes, std):
    return hax.random.normal(key, axes) * std


def _linear(key, In, Out, std):
    lin = hnn.Linear.init(In=In, Out=Out, key=key, use_bias=False)
    return dataclasses.replace(lin, weight=_normal(key, lin.weight.axes, std))


def layer_norm(x: NamedArray, weight: NamedArray, axis: Axis, eps: float = 1e-5) -> NamedArray:
    x32 = x.astype(jnp.float32)
    mean = hax.mean(x32, axis=axis)
    var = hax.mean(hax.square(x32 - mean), axis=axis)
    return (x32 - mean) * hax.rsqrt(var + eps) * weight.astype(jnp.float32)


def linear(lin: hnn.Linear, x: NamedArray, dt=COMPUTE) -> NamedArray:
    """Matmul of an fp32 weight in dtype dt (bf16 = autocast)."""
    return x.astype(dt).dot(lin.weight.astype(dt), axis=lin.In)


def rope(x: NamedArray, Pos: Axis, HeadDim: Axis, theta: float = 1e4) -> NamedArray:
    """Interleaved-pair rotary embedding in fp32 (torch apply_rotary_emb)."""
    hd = HeadDim.size
    freqs = 1.0 / (theta ** (jnp.arange(0, hd, 2)[: hd // 2].astype(jnp.float32) / hd))
    ang = jnp.outer(jnp.arange(Pos.size, dtype=jnp.float32), freqs)  # (S, hd/2)
    cos, sin = jnp.cos(ang), jnp.sin(ang)
    Pair, Half = Axis("pair", 2), Axis("half", hd // 2)
    xp = x.astype(jnp.float32).unflatten_axis(HeadDim, (Half, Pair))
    x0, x1 = xp[Pair, 0], xp[Pair, 1]
    c = hax.named(cos, (Pos, Half))
    s = hax.named(sin, (Pos, Half))
    out = hax.stack(Pair, [x0 * c - x1 * s, x0 * s + x1 * c])
    return out.flatten_axes((Half, Pair), HeadDim).rearrange(x.axes)


class Block(eqx.Module):
    ln_1: NamedArray
    c_attn: hnn.Linear
    q_ln: NamedArray
    k_ln: NamedArray
    attn_proj: hnn.Linear
    ln_2: NamedArray
    c_fc: hnn.Linear
    mlp_proj: hnn.Linear


class Enoki(eqx.Module):
    wte: hnn.Embedding
    blocks: list
    ln_f: NamedArray
    lm_head: hnn.Linear
    config: EnokiConfig = eqx.field(static=True)

    @staticmethod
    def init(config: EnokiConfig, key) -> "Enoki":
        a = config.axes()
        E, L = a["Embed"], config.layers
        keys = jax.random.split(key, 2 + 4 * L)
        wte = hnn.Embedding.init(a["Vocab"], E, key=keys[0])
        wte = dataclasses.replace(wte, weight=_normal(keys[0], wte.weight.axes, 1.0 / math.sqrt(E.size)))
        blocks = []
        for i in range(L):
            k = keys[2 + 4 * i: 6 + 4 * i]
            blocks.append(Block(
                ln_1=hax.ones(E),
                c_attn=_linear(k[0], E, a["Qkv"], 1.0 / math.sqrt(E.size)),
                q_ln=hax.ones(a["HeadDim"]),
                k_ln=hax.ones(a["HeadDim"]),
                attn_proj=_linear(k[1], a["AttnOut"], E, 1.0 / math.sqrt(2 * a["AttnOut"].size * L)),
                ln_2=hax.ones(E),
                c_fc=_linear(k[2], E, a["Mlp"], 1.0 / math.sqrt(E.size)),
                mlp_proj=_linear(k[3], a["Mlp"], E, 1.0 / math.sqrt(2 * a["Mlp"].size * L)),
            ))
        lm_head = _linear(keys[1], E, a["Vocab"], 1.0 / math.sqrt(E.size))
        return Enoki(wte, blocks, hax.ones(E), lm_head, config)

    @property
    def Vocab(self):
        return self.config.axes()["Vocab"]

    @property
    def Embed(self):
        return self.config.axes()["Embed"]

    def get_lm_head(self):
        return self.lm_head.weight

    def _attention(self, q, k, v, Pos, attn, dt):
        a = self.config.axes()
        Heads, HeadDim = a["Heads"], a["HeadDim"]
        scale = 1.0 / math.sqrt(HeadDim.size)
        if attn == "cudnn":
            batch_axes = [ax for ax in q.axes if ax not in (Pos, Heads, HeadDim)]
            order = (*batch_axes, Pos, Heads, HeadDim)
            qa, ka, va = (t.astype(dt).rearrange(order).array for t in (q, k, v))
            nb = len(batch_axes)
            shp = qa.shape
            flat = lambda t: t.reshape((-1,) + t.shape[nb:])
            out = jax.nn.dot_product_attention(flat(qa), flat(ka), flat(va), scale=scale, is_causal=True,
                                               implementation="cudnn")
            return hax.named(out.reshape(shp), order)
        KPos = Pos.alias("kpos")
        kk = k.rename({Pos: KPos})
        vv = v.rename({Pos: KPos})
        s = hax.dot(q.astype(dt), kk.astype(dt), axis=HeadDim).astype(jnp.float32) * scale
        mask = hax.arange(Pos).broadcast_axis(KPos) >= hax.arange(KPos)
        s = hax.where(mask, s, -jnp.inf)
        p = hax.nn.softmax(s, axis=KPos)
        return hax.dot(p.astype(dt), vv.astype(dt), axis=KPos)

    def activations(self, tokens: NamedArray, attn: str = "cudnn", dt=COMPUTE) -> NamedArray:
        a = self.config.axes()
        E, Pos = a["Embed"], tokens.resolve_axis("position")
        x = self.wte.weight.take(a["Vocab"], tokens).astype(jnp.float32)
        for b in self.blocks:
            h = layer_norm(x, b.ln_1, E)
            qkv = linear(b.c_attn, h, dt).unflatten_axis(a["Qkv"], (a["Part"], a["Heads"], a["HeadDim"]))
            q, k, v = qkv[a["Part"], 0], qkv[a["Part"], 1], qkv[a["Part"], 2]
            q = rope(layer_norm(q, b.q_ln, a["HeadDim"]), Pos, a["HeadDim"])
            k = rope(layer_norm(k, b.k_ln, a["HeadDim"]), Pos, a["HeadDim"])
            y = self._attention(q, k, v, Pos, attn, dt)
            y = y.flatten_axes((a["Heads"], a["HeadDim"]), a["AttnOut"])
            x = x + linear(b.attn_proj, y, dt).astype(jnp.float32)
            h = layer_norm(x, b.ln_2, E)
            m = hax.nn.gelu(linear(b.c_fc, h, dt), approximate=False)
            x = x + linear(b.mlp_proj, m, dt).astype(jnp.float32)
        return layer_norm(x, self.ln_f, E)

    def logits(self, tokens: NamedArray, attn: str = "cudnn", dt=COMPUTE) -> NamedArray:
        return linear(self.lm_head, self.activations(tokens, attn, dt), dt).astype(jnp.float32)


def loss_fn(model: Enoki, tokens: NamedArray, targets: NamedArray, attn: str = "cudnn", dt=COMPUTE):
    """Mean token CE + z_loss * mean logsumexp^2 (the PyTorch training and validation loss), and the pure CE."""
    logits = model.logits(tokens, attn, dt)
    V = model.Vocab
    lse = hax.nn.logsumexp(logits, axis=V)
    tgt = logits.take(V, targets)
    ce = hax.mean(lse - tgt).scalar()
    z = hax.mean(hax.square(lse)).scalar()
    return ce + model.config.z_loss * z, ce
