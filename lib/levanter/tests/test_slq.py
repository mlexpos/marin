# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import haliax as hax

from levanter.layers.attention import AttentionBackend, AttentionMask
from levanter.models.lm_model import LmExample
from levanter.models.qwen import Qwen3Config
from levanter.optim.longmom import AdamHDanaConfig, find_long_state, info_leaves, label_params
from levanter.optim.slq import GaussNewtonSLQ, SLQConfig, dense_gn_reference, default_lm_logits, lanczos_quadrature


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _setup(seed=0, n_seqs=2):
    cfg = Qwen3Config(max_seq_len=8, hidden_dim=16, intermediate_dim=32, num_layers=1, num_heads=2, num_kv_heads=1,
                      attn_backend=AttentionBackend.VANILLA, gradient_checkpointing=False)
    Vocab = hax.Axis("vocab", 32)
    model = cfg.build(Vocab, key=jax.random.PRNGKey(seed))
    model = jax.tree.map(lambda x: x.astype(jnp.float64) if jnp.issubdtype(x.dtype, jnp.floating) else x, model)
    Batch, Pos = hax.Axis("batch", n_seqs), cfg.max_Pos
    tokens = hax.random.randint(jax.random.PRNGKey(seed + 1), (Batch, Pos), 0, Vocab.size)
    lw = hax.ones((Batch, Pos), dtype=jnp.float64) * LmExample.causal_loss_mask(Pos).astype(jnp.float64)
    example = LmExample(tokens=tokens, loss_weight=lw, attn_mask=AttentionMask.causal())
    return cfg, Vocab, model, example


def _long_state(model, seed=3):
    """A long-momentum state with random positive v and gamma, as after some training."""
    opt = AdamHDanaConfig(learning_rate=0.01, adam_lr=1e-3).build(10)
    st = find_long_state(opt.init(model))
    leaves, treedef = jax.tree.flatten(st.v)
    keys = jax.random.split(jax.random.PRNGKey(seed), len(leaves))
    v = jax.tree.unflatten(treedef, [jnp.exp(jax.random.normal(k, x.shape, jnp.float64)) * 1e-3 for k, x in zip(keys, leaves)])
    gam = jax.tree.map(lambda g: g * 0 + 0.37, st.gamma)
    return st._replace(v=v, gamma=gam)


def test_gn_product_matches_dense():
    cfg, Vocab, model, example = _setup()
    info = label_params(model, "adamh")
    st = _long_state(model)
    slq = GaussNewtonSLQ(SLQConfig(slq_batch=2, chunk_seqs=1), info, Vocab=Vocab)
    slq._build()
    sub, rest = slq.split(model)
    R = slq.preconditioner(sub, st, 1e-8)
    chunks, n_tokens, _ = slq.chunk_batch(example, 1)
    leaves, treedef = jax.tree.flatten(sub)
    u = jax.tree.unflatten(treedef, [jax.random.normal(jax.random.PRNGKey(i), x.shape, jnp.float64) for i, x in enumerate(leaves)])
    got = np.concatenate([np.asarray(x).reshape(-1) for x in jax.tree.leaves(slq._gn(sub, rest, R, chunks, n_tokens, u))])
    M, _ = dense_gn_reference(model, info, example, default_lm_logits, Vocab, jax.tree.leaves(R))
    want = np.asarray(M) @ np.concatenate([np.asarray(x).reshape(-1) for x in jax.tree.leaves(u)])
    # Levanter computes parts of attention / rotary in fp32 even for fp64 weights: agreement to ~1e-7, not 1e-12
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7 * np.abs(want).max())
    assert np.allclose(np.asarray(M), np.asarray(M).T, atol=1e-12 * np.abs(np.asarray(M)).max())


def test_slq_brackets_exact_count():
    cfg, Vocab, model, example = _setup()
    info = label_params(model, "adamh")
    st = _long_state(model)
    slq = GaussNewtonSLQ(SLQConfig(slq_batch=2, chunk_seqs=1, m_max=96, eps=1e-4, aitken=False), info, Vocab=Vocab)
    M, _ = dense_gn_reference(model, info, example, default_lm_logits, Vocab,
                              jax.tree.leaves(slq.preconditioner(slq.split(model)[0], st, 1e-8)))
    lam, U = np.linalg.eigh(np.asarray(M))
    lam = np.maximum(lam, 0.0)
    D = float(np.quantile(lam[lam > 0], 0.9))
    res = slq.run(model, st, example, D_check=[D, 2 * D], adana_eps=1e-8, refresh_index=0)
    # the same probe z
    slq._build()
    z, _, _, _ = slq._init(slq.split(model)[0], jax.random.fold_in(jax.random.PRNGKey(1234), 0))
    zf = np.concatenate([np.asarray(x).reshape(-1) for x in jax.tree.leaves(z)])
    exact = float(np.sum((U.T @ zf) ** 2 * lam / (lam + D)))
    N_gauss = float(np.sum(res["weights"] * np.maximum(res["nodes"], 0) / (np.maximum(res["nodes"], 0) + D)))
    # brackets hold up to the stopping tolerance (no reorthogonalization, fp32 internals)
    assert res["N_lo"][0] <= exact * (1 + 2e-4)
    assert N_gauss >= exact * (1 - 2e-4)
    assert N_gauss == pytest.approx(exact, rel=1e-3)
    # every AdamH leaf is long, so the count uses the Gauss weights
    np.testing.assert_allclose(res["w_count"], res["weights"])
    # the block weights split the count (they sum to it up to the loss of orthogonality)
    f = np.maximum(res["nodes"], 0) / (np.maximum(res["nodes"], 0) + D)
    assert float(f @ res["block"].sum(axis=1)) == pytest.approx(N_gauss, rel=1e-2)


def test_lanczos_quadrature_on_diagonal_operator():
    """Host driver alone, on a diagonal operator with a known spectrum (no model)."""
    rng = np.random.default_rng(0)
    lam = np.exp(rng.uniform(-8, 0, size=400))
    z = rng.choice([-1.0, 1.0], size=400)
    state = {}

    def init_fn():
        zn = np.linalg.norm(z)
        state.update(v=z / zn, vp=np.zeros_like(z))
        return zn

    def step_fn(j, bprev):
        v, vp = state["v"], state["vp"]
        C = np.array([z[:200] @ v[:200], z[200:] @ v[200:]])
        w = lam * v - bprev * vp
        a = v @ w
        w = w - a * v
        b = np.linalg.norm(w)
        state.update(vp=v, v=w / b)
        return C, a, b

    D = 1e-3
    res = lanczos_quadrature(step_fn, init_fn, 2, m_max=128, eps=1e-3, D_check=[D])
    exact = float(np.sum(z**2 * lam / (lam + D)))
    assert res["N_lo"][0] <= exact + 1e-9 <= res["N_hi"][0] + 2e-9
    assert res["N_hi"][0] == pytest.approx(exact, rel=2e-3)
    # block weights split the count between the two halves
    f = np.maximum(res["nodes"], 0) / (np.maximum(res["nodes"], 0) + D)
    halves = f @ res["block"]
    np.testing.assert_allclose(halves, [np.sum(z[:200] ** 2 * lam[:200] / (lam[:200] + D)),
                                        np.sum(z[200:] ** 2 * lam[200:] / (lam[200:] + D))], rtol=3e-2)


def test_fp32_floor_switch():
    """TF32 refreshes fall back to full precision once Delta_next / (2^-11 lam_max_prev) < fp32_floor."""
    cfg, Vocab, model, example = _setup()
    info = label_params(model, "adamh")
    st = _long_state(model)
    slq = GaussNewtonSLQ(SLQConfig(slq_batch=2, chunk_seqs=1, m_max=16, precision="default", fp32_floor=2.0),
                         info, Vocab=Vocab)
    first = slq.run(model, st, example, D_check=[1e-3, 1e-3], adana_eps=1e-8, refresh_index=0)
    assert first["precision"] == "default" and np.isnan(first["floor_ratio"])  # no previous lam_max
    lam = slq.lam_prev
    assert lam == pytest.approx(first["lam_max"])
    above = slq.run(model, st, example, D_check=[1.0, 4.1 * 2.0**-11 * lam], adana_eps=1e-8, refresh_index=1)
    assert above["precision"] == "default" and above["floor_ratio"] == pytest.approx(4.1)
    below = slq.run(model, st, example, D_check=[1.0, 1.9 * 2.0**-11 * slq.lam_prev], adana_eps=1e-8, refresh_index=2)
    assert below["precision"] == "highest" and below["floor_ratio"] == pytest.approx(1.9)
