# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Stochastic Lanczos quadrature (SLQ) of the step-preconditioned Gauss-Newton matrix, for the long-momentum ratio.

Port of the PyTorch reference (adana, src/optim/slq_torch.py + ADanaSLQ.refresh). The operator is R GN R on the measured
tensors (the others are held fixed), with R = sqrt(gamma_T) (sqrt(v_T) + eps)^(-1/2) from the long-momentum state and GN the
Gauss-Newton matrix of the mean-over-tokens cross-entropy (no z-loss) on a fixed batch:

    GN u = J^T H_CE J u / n_tokens,    H_CE = diag(p) - p p^T per position.

J u comes from jax.jvp and J^T from jax.vjp, through a copy of the model whose attention is the plain JAX implementation
(flash / Transformer Engine kernels are custom_vjp and have no forward mode), in fp32 at full matmul precision, chunked over
sequences. Lanczos runs on the host (one jitted product per step), without reorthogonalization; the Gauss rule is an upper
bound and Gauss-Radau (node at 0) a lower bound on z^T f(H) z for f(x) = x/(x + D), which sets the stopping rule, and an
Aitken correction extrapolates a geometric tail. Lanczos vectors are pytrees shaped like the measured parameters and sharded
like them, so under FSDP the recurrence is sharded and the dot products are all-reduces.
"""

import dataclasses
import math
import time
from dataclasses import dataclass
from typing import Callable, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import haliax as hax

from levanter.optim.longmom import LongMomentumState, info_leaves, measure_mask


# --------------------------------------------------------------------------------------------------- quadrature (numpy)
def _tridiag(al, be):
    m = len(al)
    T = np.zeros((m, m))
    i = np.arange(m)
    T[i, i] = al
    T[i[:-1], i[:-1] + 1] = be
    T[i[:-1] + 1, i[:-1]] = be
    return T


def gauss_rule(al, be, C, zn):
    """Gauss rule from Lanczos coefficients: nodes (m,), weights (m,) = zn^2 q1^2, block weights (m, L)."""
    m = len(al)
    th, Q = np.linalg.eigh(_tridiag(al, be[: m - 1]))
    q1 = Q[0, :]
    w = zn**2 * q1**2
    wT = zn * q1[:, None] * (Q.T @ C[:m, :])
    return th, w, wT


def radau_lower(al, be, zn):
    """Gauss-Radau rule with a prescribed node just below 0 (lower bound for f(x) = x/(x+c) on a PSD operator)."""
    m = len(al)
    T = _tridiag(al, be[: m - 1])
    thG = np.linalg.eigvalsh(T)
    a = -1e-8 * max(np.abs(thG).max(), 1e-30)
    rhs = np.zeros(m)
    rhs[-1] = be[m - 1] ** 2
    dlt = np.linalg.lstsq(T - a * np.eye(m), rhs, rcond=None)[0]
    TR = np.zeros((m + 1, m + 1))
    TR[:m, :m] = T
    TR[m, m - 1] = TR[m - 1, m] = be[m - 1]
    TR[m, m] = a + dlt[-1]
    thR, QR = np.linalg.eigh(TR)
    return thR, zn**2 * QR[0, :] ** 2


def fsum(th, w, g, D):
    th = np.maximum(th, 0.0)
    return float(np.sum(w * g * th / (g * th + D)))


def lanczos_quadrature(step_fn, init_fn, n_blocks, m_max=128, chunk=8, eps=0.03, g=1.0, D_check=None, aitken_strict=False,
                       abs_gap=False):
    """One-probe SLQ driver (the PyTorch `slq` with probes=1). init_fn() -> zn; step_fn(j, bprev) -> (C_j, a, b) where the
    device side keeps z, v, v_prev and advances v <- w / b. Returns the same dict as the reference."""
    D_check = [] if D_check is None else list(D_check)
    zn = init_fn()
    bprev = 0.0
    al, be = np.zeros(m_max), np.zeros(m_max)
    C = np.zeros((m_max, n_blocks))
    m_used, gap = m_max, np.nan
    hist = []
    converged = not D_check
    for j in range(m_max):
        Cj, a, b = step_fn(j, bprev)
        C[j] = Cj
        al[j], be[j] = a, b
        if b < 1e-12 * max(abs(a), 1e-30):  # invariant subspace: the quadrature is exact
            m_used = j + 1
            converged = True
            break
        bprev = b
        if D_check and (j + 1) % chunk == 0 and j + 1 < m_max:
            m = j + 1
            thG, wG, _ = gauss_rule(al[:m], be[:m], C, zn)
            NG = [fsum(thG, wG, g, D) for D in D_check]
            hist.append((m, NG))
            thR, wR = radau_lower(al[:m], be[:m], zn)
            gap = max((a_ - fsum(thR, wR, g, D)) / max(a_, 1e-30) for a_, D in zip(NG, D_check))
            conv = len(hist) >= 2 and max(abs(a_ - b_) / max(a_, 1e-30) for a_, b_ in zip(NG, hist[-2][1])) < eps
            if (abs(gap) < eps if abs_gap else gap < eps) or conv:
                m_used = m
                converged = True
                break
    th, w, wT = gauss_rule(al[:m_used], be[:m_used], C, zn)
    if not converged and D_check and hist:
        NGf = [fsum(th, w, g, D) for D in D_check]
        converged = max(abs(a_ - b_) / max(a_, 1e-30) for a_, b_ in zip(NGf, hist[-1][1])) < eps
    corr = []
    n_hi, n_lo = [], []
    if D_check:
        NG = [fsum(th, w, g, D) for D in D_check]
        seq = [h for h in hist if h[0] < m_used] + [(m_used, NG)]
        for k in range(len(D_check)):
            if len(seq) >= (4 if aitken_strict else 3):
                n1, n2, n3 = seq[-3][1][k], seq[-2][1][k], seq[-1][1][k]
                d1, d2 = n2 - n1, n3 - n2
                geo = d1 < 0 and d2 < 0 and 0 < d2 / d1 < 1
                if geo and aitken_strict:
                    d0 = n1 - seq[-4][1][k]
                    q1, q2 = (d1 / d0 if d0 < 0 else -1.0), d2 / d1
                    geo = 0 < q1 < 0.9 and 0 < q2 < 0.9 and max(q1, q2) <= 1.5 * min(q1, q2)
                if geo:
                    corr.append(float(np.clip((n3 - d2 * d2 / (d2 - d1)) / max(n3, 1e-30), 0.25, 1.0)))
                    continue
            corr.append(1.0)
        thR, wR = radau_lower(al[:m_used], be[:m_used], zn)
        n_hi = [fsum(th, w, g, D) for D in D_check]
        n_lo = [fsum(thR, wR, g, D) for D in D_check]
        gap = max((h - l) / max(h, 1e-30) for h, l in zip(n_hi, n_lo))
    pad = m_max - m_used
    return dict(nodes=np.pad(th, (0, pad)), weights=np.pad(w, (0, pad)), block=np.pad(wT, ((0, pad), (0, 0))),
                m_used=m_used, gap=gap, lam_max=float(np.max(th)), hist=hist,
                aitken=float(np.mean(corr)) if corr else 1.0, converged=bool(converged),
                N_hi=np.array(n_hi), N_lo=np.array(n_lo), alpha=al[:m_used], beta=be[:m_used])


# --------------------------------------------------------------------------------------------------- refresh schedule
def next_refresh_after(t: int, sched=(), ratio: float = 2.0, max_gap: int = 50) -> int:
    """next = max(t+1, min(ceil(t * ratio_t), t + max_gap)); sched = ((ratio, until), ...) applies ratio while t < until."""
    r = next((r_ for r_, until in sched if t < until), ratio)
    return max(t + 1, min(int(math.ceil(t * r)), t + max_gap))


# --------------------------------------------------------------------------------------------------- the GN operator
def default_lm_logits(model, example):
    """fp32 logits (batch..., Pos, Vocab) of a Levanter LmHeadModel."""
    from levanter.models.lm_model import split_activations  # noqa: PLC0415

    acts = model.activations(example.tokens, example.attn_mask, key=None)
    acts, _ = split_activations(acts)
    dt = jnp.promote_types(acts.dtype, jnp.float32)  # at least fp32 (fp64 in tests)
    acts = acts.astype(dt)
    head = model.get_lm_head().astype(dt)
    return hax.dot(acts, head, axis=model.Embed)


def _tree_dot(a, b):
    return sum(jnp.vdot(x.astype(jnp.float32), y.astype(jnp.float32)) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


@dataclass(frozen=True)
class SLQConfig:
    m_max: int = 128
    eps: float = 0.03
    check_every: int = 8
    aitken: bool = True
    aitken_strict: bool = True
    reject_gap: float = 0.5
    slq_batch: int = 32  # sequences, total over all devices
    chunk_seqs: int = 0  # sequences per GN chunk (0: one per data-parallel device)
    precision: str = "highest"  # matmul precision inside the products (highest = fp32, default = TF32 on GPUs)
    # with precision != highest, a refresh runs at highest once Delta_next / (2^-11 lam_max_prev) < fp32_floor (PyTorch
    # adana-slq --slq_fp32_floor: below ~2, TF32 rounding of a product reaches the count's threshold; 0 disables)
    fp32_floor: float = 0.0
    seed: int = 1234
    abs_gap: bool = False


class GaussNewtonSLQ:
    """Builds the jitted pieces once per (model structure, batch shape) and runs refreshes."""

    def __init__(self, cfg: SLQConfig, info, logits_fn: Callable = default_lm_logits, Vocab=None,
                 parameter_mapping=None, compute_mapping=None, Batch_name: str = "batch"):
        self.cfg = cfg
        self.info = info
        self.logits_fn = logits_fn
        self.Vocab = Vocab
        self.pmap = parameter_mapping
        self.cmap = compute_mapping
        self.Batch_name = Batch_name
        leaves = info_leaves(info)
        self.measured = [i for i in leaves if i.measure]
        self.block_names = [i.path for i in self.measured]
        self.long_blocks = np.array([i.long for i in self.measured])
        self.mask = measure_mask(info)
        self._step = None
        self._init = None
        self._steps = {}
        self.lam_prev = float("nan")

    # ---- jitted pieces
    def _jit(self, fn):
        if self.pmap is not None:
            return hax.named_jit(fn, axis_resources=self.pmap)
        return eqx.filter_jit(fn)

    def _build(self, precision: str | None = None):
        cfg = self.cfg
        precision = precision or cfg.precision
        logits_fn = self.logits_fn
        Vocab = self.Vocab
        cmap = self.cmap

        def gn(sub, rest, R, chunks, n_tokens, v):
            Rv = jax.tree.map(lambda r, x: r * x, R, v)
            Chunk = chunks.tokens.axes[0]

            def f(s, ex):
                logits = logits_fn(eqx.combine(s, rest), ex)
                return logits.rearrange((..., Vocab)).array

            def body(acc, ex):
                w = ex.loss_weight.array.astype(jnp.float32)
                z, jv = jax.jvp(lambda s: f(s, ex), (sub,), (Rv,))
                p = jax.nn.softmax(z, axis=-1)
                h = (p * jv - p * jnp.sum(p * jv, axis=-1, keepdims=True)) * (w[..., None] / n_tokens)
                _, vjp = jax.vjp(lambda s: f(s, ex), sub)
                (gt,) = vjp(h)
                return jax.tree.map(jnp.add, acc, gt)

            acc0 = jax.tree.map(jnp.zeros_like, sub)
            ctx = hax.axis_mapping(cmap) if cmap is not None else _nullcontext()
            with jax.default_matmul_precision(precision), ctx:
                out = hax.fold(body, Chunk)(acc0, chunks)
            return jax.tree.map(lambda r, x: r * x, R, out)

        def init(sub, key):
            leaves, treedef = jax.tree.flatten(sub)
            keys = jax.random.split(key, len(leaves))
            z = jax.tree.unflatten(treedef, [jax.random.rademacher(k, x.shape, dtype=jnp.float32) for k, x in zip(keys, leaves)])
            zn = jnp.sqrt(_tree_dot(z, z))
            v = jax.tree.map(lambda x: x / zn, z)
            vp = jax.tree.map(jnp.zeros_like, z)
            return z, v, vp, zn

        def step(sub, rest, R, chunks, n_tokens, z, v, vp, bprev):
            C = jnp.stack([jnp.vdot(a, b) for a, b in zip(jax.tree.leaves(z), jax.tree.leaves(v))])
            w = gn(sub, rest, R, chunks, n_tokens, v)
            w = jax.tree.map(lambda x, y: x - bprev * y, w, vp)
            a = _tree_dot(v, w)
            w = jax.tree.map(lambda x, y: x - a * y, w, v)
            b = jnp.sqrt(jnp.maximum(_tree_dot(w, w), 0.0))
            v_next = jax.tree.map(lambda x: x / jnp.where(b > 0, b, 1.0), w)
            return C, a, b, v_next, v

        if self._init is None:
            self._init = self._jit(init)
        self._steps[precision] = (self._jit(step), self._jit(gn))
        self._step, self._gn = self._steps[precision]

    # ---- inputs
    def split(self, model):
        sub = eqx.filter(model, self.mask)
        rest = eqx.filter(model, jax.tree.map(lambda b: not b, self.mask))
        return sub, rest

    def preconditioner(self, sub, long_state: LongMomentumState, adana_eps: float):
        v_leaves = jax.tree.leaves(long_state.v)
        g_leaves = jax.tree.leaves(long_state.gamma)
        s_leaves, treedef = jax.tree.flatten(sub)
        assert len(v_leaves) == len(g_leaves) == len(s_leaves), (len(v_leaves), len(g_leaves), len(s_leaves))
        R = [jnp.sqrt(gm) / jnp.sqrt(jnp.sqrt(v) + adana_eps) for v, gm in zip(v_leaves, g_leaves)]
        return jax.tree.unflatten(treedef, R)

    def chunk_batch(self, example, n_devices: int):
        """First slq_batch sequences of `example` (axis Batch), split into (Chunk, batch) with batch = chunk_seqs."""
        Batch = example.tokens.resolve_axis(self.Batch_name)
        nb = min(self.cfg.slq_batch, Batch.size)
        per = self.cfg.chunk_seqs or n_devices
        nb = (nb // per) * per
        if nb == 0:
            raise ValueError(f"slq_batch {self.cfg.slq_batch} smaller than one chunk of {per} sequences")
        ex = jax.tree.map(lambda x: x[{self.Batch_name: slice(0, nb)}] if isinstance(x, hax.NamedArray) and
                          self.Batch_name in x.axis_names else x, example, is_leaf=lambda x: isinstance(x, hax.NamedArray))
        Chunk, Small = hax.Axis("slq_chunk", nb // per), hax.Axis(self.Batch_name, per)
        ex = jax.tree.map(lambda x: x.unflatten_axis(self.Batch_name, (Chunk, Small)) if isinstance(x, hax.NamedArray) and
                          self.Batch_name in x.axis_names else x, ex, is_leaf=lambda x: isinstance(x, hax.NamedArray))
        n_tokens = jnp.sum(ex.loss_weight.array.astype(jnp.float32))
        return ex, n_tokens, nb

    # ---- one refresh
    def run(self, model, long_state: LongMomentumState, example, *, D_check, adana_eps: float, refresh_index: int,
            n_devices: int = 1):
        cfg = self.cfg
        floor_ratio = float("nan")
        if cfg.precision != "highest" and cfg.fp32_floor > 0 and np.isfinite(self.lam_prev) and self.lam_prev > 0:
            floor_ratio = float(D_check[-1]) / (2.0**-11 * self.lam_prev)
        precision = "highest" if floor_ratio < cfg.fp32_floor else cfg.precision
        if precision not in self._steps:
            self._build(precision)
        self._step, self._gn = self._steps[precision]
        t0 = time.time()
        sub, rest = self.split(model)
        R = self.preconditioner(sub, long_state, adana_eps)
        chunks, n_tokens, nb = self.chunk_batch(example, n_devices)
        key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed), refresh_index)
        dev = {}

        def init_fn():
            z, v, vp, zn = self._init(sub, key)
            dev.update(z=z, v=v, vp=vp)
            return float(zn)

        def step_fn(j, bprev):
            C, a, b, v_next, v = self._step(sub, rest, R, chunks, n_tokens, dev["z"], dev["v"], dev["vp"],
                                            jnp.float32(bprev))
            dev["vp"], dev["v"] = v, v_next
            return np.asarray(C, np.float64), float(a), float(b)

        res = lanczos_quadrature(step_fn, init_fn, len(self.block_names), m_max=cfg.m_max, chunk=cfg.check_every,
                                 eps=cfg.eps, g=1.0, D_check=list(D_check), aitken_strict=cfg.aitken_strict,
                                 abs_gap=cfg.abs_gap)
        corr = res["aitken"] if cfg.aitken else 1.0
        gap = abs(res["gap"]) if cfg.abs_gap else res["gap"]
        accepted = cfg.reject_gap < 0 or res["converged"] or (np.isfinite(gap) and gap <= cfg.reject_gap)
        # the count: Gauss weights when every measured block carries the long term (PyTorch adana-slq: q["w"]); the block
        # weights of the long blocks otherwise (PyTorch hybrid-v3: K_hid). Block weights need not sum to w once the recurrence
        # loses orthogonality (no reorthogonalization), so the Gauss weights are used whenever they are the right object.
        if self.long_blocks.all():
            w_count = res["weights"] * corr
        else:
            w_count = res["block"][:, self.long_blocks].sum(axis=1) * corr
        if np.isfinite(res["lam_max"]):  # the top Ritz value converges early: kept even from a rejected refresh (as PyTorch)
            self.lam_prev = float(res["lam_max"])
        res.update(precision=precision, floor_ratio=floor_ratio)
        res.update(accepted=bool(accepted), corr=corr, w_count=w_count, seconds=time.time() - t0, n_seqs=nb,
                   n_tokens=float(n_tokens), trF=float(np.sum(res["weights"] * np.maximum(res["nodes"], 0.0))))
        return res

    def apply(self, long_state: LongMomentumState, res, next_refresh: int) -> LongMomentumState:
        """Write an accepted quadrature into the state (a rejected one keeps the previous quadrature)."""
        st = long_state._replace(n_refresh=long_state.n_refresh + 1, next_refresh=jnp.asarray(next_refresh, jnp.int32))
        if res["accepted"]:
            st = st._replace(nodes=jnp.asarray(res["nodes"], jnp.float32), weights=jnp.asarray(res["w_count"], jnp.float32),
                             have_quad=jnp.asarray(True))
        return st


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def dense_gn_reference(model, info, example, logits_fn, Vocab, R_leaves):
    """Dense R GN R on the measured leaves (tiny models only, for tests): returns (matrix, leaf sizes)."""
    mask = measure_mask(info)
    sub = eqx.filter(model, mask)
    rest = eqx.filter(model, jax.tree.map(lambda b: not b, mask))
    leaves, treedef = jax.tree.flatten(sub)
    sizes = [x.size for x in leaves]
    flat0 = jnp.concatenate([x.reshape(-1) for x in leaves])
    Rflat = jnp.concatenate([r.reshape(-1) for r in R_leaves])

    def unflat(f):
        out, o = [], 0
        for x in leaves:
            out.append(f[o:o + x.size].reshape(x.shape))
            o += x.size
        return jax.tree.unflatten(treedef, out)

    def logits(f):
        lg = logits_fn(eqx.combine(unflat(f), rest), example)
        return lg.rearrange((..., Vocab)).array

    J = jax.jacfwd(logits)(flat0)  # (..., V, P)
    z = logits(flat0)
    p = jax.nn.softmax(z, axis=-1)
    w = example.loss_weight.array.astype(jnp.float64 if J.dtype == jnp.float64 else jnp.float32)
    n = jnp.sum(w)
    Jf = J.reshape(-1, z.shape[-1], J.shape[-1])
    pf = p.reshape(-1, z.shape[-1])
    wf = w.reshape(-1)
    H = jnp.einsum("t,tv,tvp,tvq->pq", wf, pf, Jf, Jf) - jnp.einsum("t,tvp,tv,tu,tuq->pq", wf, Jf, pf, pf, Jf)
    G = H / n
    return Rflat[:, None] * G * Rflat[None, :], sizes
