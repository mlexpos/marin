# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import haliax as hax

from levanter.models.qwen import Qwen3Config
from levanter.optim.adamh import AdamHConfig
from levanter.optim.longmom import (
    AdamHDanaConfig,
    MuonHDanaConfig,
    find_long_state,
    gamma_log10,
    gamma_table,
    info_leaves,
    label_params,
    replace_long_state,
)
from levanter.optim.muonh import MuonHConfig


def _tiny_model(seed=0):
    cfg = Qwen3Config(max_seq_len=32, hidden_dim=32, intermediate_dim=64, num_layers=2, num_heads=4, num_kv_heads=2)
    return cfg.build(hax.Axis("vocab", 96), key=jax.random.PRNGKey(seed))


def _grads(model, key):
    leaves, treedef = jax.tree.flatten(model)
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(treedef, [jax.random.normal(k, x.shape, x.dtype) for k, x in zip(keys, leaves)])


def _run(config, model, steps=4, seed=1):
    opt = config.build(num_train_steps=20)
    state = opt.init(model)
    update = jax.jit(opt.update)
    upds = []
    for k in jax.random.split(jax.random.PRNGKey(seed), steps):
        g = _grads(model, k)
        u, state = update(g, state, model)
        model = optax.apply_updates(model, u)
        upds.append(u)
    return model, state, upds


def _assert_trees_close(a, b, rtol=1e-5, atol=1e-7):
    """Equal to float32 rounding: the two optimizers evaluate the same formulas through different programs (one fused
    transform vs optax.multi_transform), which XLA may round differently in the last ulp."""
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb)
    for x, y in zip(la, lb):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=rtol, atol=atol)


COMMON = dict(learning_rate=0.01, adam_lr=1e-3, warmup=0.1, decay=0.2, lr_schedule="linear", min_lr_ratio=0.0)


@pytest.mark.parametrize("clip", [None, 0.1])
def test_adamh_dana_zero_ratio_is_adamh(clip):
    model = _tiny_model()
    ref, _, ref_u = _run(AdamHConfig(beta2=0.98, max_grad_norm=clip, **COMMON), model)
    new, _, new_u = _run(AdamHDanaConfig(beta2=0.98, max_grad_norm=clip, ratio_mode="zero", **COMMON), model)
    _assert_trees_close(ref_u, new_u)
    _assert_trees_close(ref, new)


@pytest.mark.parametrize("clip", [None, 0.1])
def test_muonh_dana_zero_ratio_is_muonh(clip):
    model = _tiny_model()
    ref, _, ref_u = _run(MuonHConfig(beta2=0.98, max_grad_norm=clip, **COMMON), model)
    new, _, new_u = _run(MuonHDanaConfig(beta2=0.98, max_grad_norm=clip, ratio_mode="zero", **COMMON), model)
    _assert_trees_close(ref_u, new_u)
    _assert_trees_close(ref, new)


def test_labels_scope():
    model = _tiny_model()
    a = {i.path: i for i in info_leaves(label_params(model, "adamh"))}
    m = {i.path: i for i in info_leaves(label_params(model, "muonh"))}
    lm = [p for p in a if "lm_head" in p]
    emb = [p for p in a if "embed" in p]
    assert lm and emb
    assert all(a[p].role == "hb_adam" and a[p].long for p in lm)  # Adam class: lm_head carries the long term
    assert all(m[p].role == "hb_adam" and not m[p].long for p in lm)  # muon class: it does not
    assert all(a[p].role == "adam" and not a[p].long for p in emb)
    hidden = [p for p in m if m[p].role == "hb_muon"]
    assert len(hidden) == 7  # q k v o gate up down (stacked)
    assert all(m[p].long and m[p].measure for p in hidden)
    norms = [p for p in a if "norm" in p]
    assert norms and all(a[p].role == "adam" and m[p].role == "adam" for p in norms)


@pytest.mark.parametrize("config_cls", [AdamHDanaConfig, MuonHDanaConfig])
def test_hand_ratio_preserves_norms_and_changes_step(config_cls):
    model = _tiny_model()
    zero, _, _ = _run(config_cls(ratio_mode="zero", **COMMON), model)
    hand, state, _ = _run(config_cls(ratio_mode="hand", tstar=3.0, kappa=0.75, **COMMON), model)
    info = label_params(model, "adamh" if config_cls is AdamHDanaConfig else "muonh")
    for i, p0, p1, pz in zip(info_leaves(info), jax.tree.leaves(model), jax.tree.leaves(hand), jax.tree.leaves(zero)):
        if i.role.startswith("hb_"):
            axes = tuple(range(1, p0.ndim)) if p0.ndim > 2 else None
            n0 = jnp.sqrt(jnp.sum(p0**2, axis=axes))
            n1 = jnp.sqrt(jnp.sum(p1**2, axis=axes))
            np.testing.assert_allclose(np.asarray(n1), np.asarray(n0), rtol=1e-5)
            if i.long:
                assert float(jnp.max(jnp.abs(p1 - pz))) > 1e-5
            else:
                np.testing.assert_allclose(np.asarray(p1), np.asarray(pz), rtol=1e-5, atol=1e-8)
        elif i.role == "adam":
            np.testing.assert_allclose(np.asarray(p1), np.asarray(pz), rtol=1e-5, atol=1e-8)
    st = find_long_state(state)
    assert int(st.count) == 4


def test_hyperball_long_term_formula():
    """One hb_adam leaf, step 1, hand ratio r = 1: dW = lr ||W|| (u + A m')/||u||, projected."""
    model = _tiny_model()
    cfg = AdamHDanaConfig(ratio_mode="hand", tstar=100.0, beta2=0.98, max_grad_norm=None, learning_rate=0.01,
                          adam_lr=1e-3, warmup=0.0, decay=0.0, lr_schedule="constant", min_lr_ratio=1.0)
    opt = cfg.build(num_train_steps=10)
    state = opt.init(model)
    g = _grads(model, jax.random.PRNGKey(7))
    upd, state = opt.update(g, state, model)
    info = info_leaves(label_params(model, "adamh"))
    k = next(j for j, i in enumerate(info) if i.role == "hb_adam" and "lm_head" in i.path)
    W = np.asarray(jax.tree.leaves(model)[k], np.float64)
    G = np.asarray(jax.tree.leaves(g)[k], np.float64)
    D = 8.0 / 9.0
    u = G / (np.abs(G) + 1e-8)  # Adam at step 1: mhat = g, vhat = g^2
    m = D * G
    v = D * G * G
    mp = m / (np.sqrt(v) + 1e-8)
    d = u + (1.0 / D) * mp
    Wn = W - 0.01 * d * np.linalg.norm(W) / np.linalg.norm(u)
    expect = Wn / np.linalg.norm(Wn) * np.linalg.norm(W) - W
    np.testing.assert_allclose(np.asarray(jax.tree.leaves(upd)[k]), expect, rtol=2e-4, atol=1e-7)


def test_adana_base():
    """base = "adana": long-term hb_adam leaves step along g/(sqrt v + eps) + A m/(sqrt v + eps) (ADana's v for both),
    normalized by nbar = (1 - D) ||u_1|| + D ||u_2||, carry no AdamH buffers; embeddings are unchanged."""
    model = _tiny_model()
    kw = dict(ratio_mode="hand", tstar=100.0, beta2=0.98, max_grad_norm=None, learning_rate=0.01, adam_lr=1e-3,
              warmup=0.0, decay=0.0, lr_schedule="constant", min_lr_ratio=1.0)
    g1, g2 = _grads(model, jax.random.PRNGKey(7)), _grads(model, jax.random.PRNGKey(8))
    outs = {}
    for base in ("adamh", "adana"):
        opt = AdamHDanaConfig(base=base, **kw).build(num_train_steps=10)
        state = opt.init(model)
        _, state = opt.update(g1, state, model)
        upd, _ = opt.update(g2, state, model)
        outs[base] = (upd, state)
    info = info_leaves(label_params(model, "adamh"))
    k = next(j for j, i in enumerate(info) if i.role == "hb_adam" and "lm_head" in i.path)
    e = next(j for j, i in enumerate(info) if i.role == "adam")
    W = np.asarray(jax.tree.leaves(model)[k], np.float64)
    G1, G2 = (np.asarray(jax.tree.leaves(x)[k], np.float64) for x in (g1, g2))
    D1, D2 = 8.0 / 9.0, 8.0 / 10.0
    m = (1 - D2) * D1 * G1 + D2 * G2
    v = (1 - D2) * D1 * G1**2 + D2 * G2**2
    u = G2 / (np.sqrt(v) + 1e-8)
    u1 = G1 / (np.sqrt(D1 * G1**2) + 1e-8)
    nbar = (1 - D2) * np.linalg.norm(u1) + D2 * np.linalg.norm(u)
    A = min(1.0, (100.0 / 2.0) ** 0.75) / D2
    d = u + A * m / (np.sqrt(v) + 1e-8)
    Wn = W - 0.01 * d * np.linalg.norm(W) / nbar
    expect = Wn / np.linalg.norm(Wn) * np.linalg.norm(W) - W
    got = lambda b, j: np.asarray(jax.tree.leaves(outs[b][0])[j])
    np.testing.assert_allclose(got("adana", k), expect, rtol=2e-4, atol=1e-7)
    assert not np.allclose(got("adamh", k), expect, rtol=2e-4, atol=1e-7)
    np.testing.assert_array_equal(got("adana", e), got("adamh", e))
    n_adamh = sum(x.size for x in jax.tree.leaves(outs["adamh"][1]))
    n_adana = sum(x.size for x in jax.tree.leaves(outs["adana"][1]))
    assert n_adana < n_adamh  # no AdamH mu, nu on the long-term leaves


def test_adana_proj_base():
    """base = "adana_proj": long-term hb_adam leaves take the Euclidean ADana step at the global rate, then are rescaled
    to ||W||: W <- P(W - lr (g + A m)/(sqrt v + eps)); gamma = peak_lr; embeddings as in base adamh."""
    model = _tiny_model()
    kw = dict(ratio_mode="hand", tstar=100.0, beta2=0.98, max_grad_norm=None, learning_rate=3e-4, adam_lr=1e-3,
              warmup=0.0, decay=0.0, lr_schedule="constant", min_lr_ratio=1.0)
    g1, g2 = _grads(model, jax.random.PRNGKey(7)), _grads(model, jax.random.PRNGKey(8))
    outs = {}
    for base in ("adamh", "adana_proj"):
        opt = AdamHDanaConfig(base=base, **kw).build(num_train_steps=10)
        state = opt.init(model)
        _, state = opt.update(g1, state, model)
        upd, state2 = opt.update(g2, state, model)
        outs[base] = (upd, state2)
    info = info_leaves(label_params(model, "adamh"))
    k = next(j for j, i in enumerate(info) if i.role == "hb_adam" and "lm_head" in i.path)
    e = next(j for j, i in enumerate(info) if i.role == "adam")
    W = np.asarray(jax.tree.leaves(model)[k], np.float64)
    G1, G2 = (np.asarray(jax.tree.leaves(x)[k], np.float64) for x in (g1, g2))
    D1, D2 = 8.0 / 9.0, 8.0 / 10.0
    m = (1 - D2) * D1 * G1 + D2 * G2
    v = (1 - D2) * D1 * G1**2 + D2 * G2**2
    A = min(1.0, (100.0 / 2.0) ** 0.75) / D2
    Wn = W - 3e-4 * (G2 + A * m) / (np.sqrt(v) + 1e-8)
    expect = Wn / np.linalg.norm(Wn) * np.linalg.norm(W) - W
    got = lambda b, j: np.asarray(jax.tree.leaves(outs[b][0])[j])
    np.testing.assert_allclose(got("adana_proj", k), expect, rtol=2e-4, atol=1e-8)
    np.testing.assert_array_equal(got("adana_proj", e), got("adamh", e))
    st = find_long_state(outs["adana_proj"][1])
    for gm in jax.tree.leaves(st.gamma):
        np.testing.assert_allclose(np.asarray(gm), 3e-4, rtol=1e-6)


def test_measured_ratio_reads_quadrature():
    model = _tiny_model()
    cfg = AdamHDanaConfig(ratio_mode="measured", s=0.5, tokens_per_step=64.0, m_max=4, **COMMON)
    opt = cfg.build(num_train_steps=20)
    state = opt.init(model)
    st = find_long_state(state)
    # one node theta = 1, weight 1000 -> N(D) = 1000/(1+D); S = 32 -> r = 32 (1 + D)/1000
    st = st._replace(nodes=jnp.array([1.0, 0, 0, 0]), weights=jnp.array([1000.0, 0, 0, 0]), have_quad=jnp.array(True))
    state = replace_long_state(state, st)
    g = _grads(model, jax.random.PRNGKey(3))
    jax.config.update("jax_disable_jit", False)
    _, state2 = opt.update(g, state, model)
    assert int(find_long_state(state2).count) == 1
    D = 8.0 / 9.0
    from levanter.optim.longmom import _ratio, LongMomentumSpec  # noqa: PLC0415
    r, n = _ratio(cfg.spec(), st, jnp.float32(1.0), jnp.float32(D))
    assert float(n) == pytest.approx(1000.0 / (1.0 + D), rel=1e-6)
    assert float(r) == pytest.approx(32.0 * (1.0 + D) / 1000.0, rel=1e-6)


def test_gamma_table_and_log():
    """gamma_table lists every measured matrix (one row per layer when stacked) with gamma > 0 and ||W|| of the params,
    and gamma_log10 is the log of the same values."""
    model = _tiny_model()
    model1, state, _ = _run(AdamHDanaConfig(ratio_mode="hand", tstar=3.0, kappa=0.75, **COMMON), model)
    info = label_params(model1, "adamh")
    st = find_long_state(state)
    names, gam, wn = gamma_table(info, model1, st.gamma)
    n_rows = 0
    for i, p in zip(info_leaves(info), jax.tree.leaves(model1)):
        if i.measure:
            n_rows += p.shape[0] if p.ndim > 2 else 1
    assert len(names) == len(gam) == len(wn) == n_rows > 0
    assert np.all(np.isfinite(gam)) and np.all(gam > 0)
    assert any("lm_head" in n for n in names) and not any("embed" in n.lower() for n in names)
    np.testing.assert_allclose(np.sort(np.asarray(gamma_log10(st.gamma))), np.sort(np.log10(gam)), rtol=1e-5)
    w_expect = []
    for i, p in zip(info_leaves(info), jax.tree.leaves(model1)):
        if i.measure:
            a = np.asarray(p, dtype=np.float64)
            w_expect += list(np.sqrt((a.reshape(a.shape[0], -1) ** 2).sum(1))) if a.ndim > 2 else [np.linalg.norm(a)]
    np.testing.assert_allclose(np.sort(wn), np.sort(np.array(w_expect)), rtol=1e-5)
