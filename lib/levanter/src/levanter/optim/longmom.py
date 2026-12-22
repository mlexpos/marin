# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Long momentum (the DANA family) on top of AdamH / MuonH, plus Euclidean reference versions.

Every tensor's state lives in ONE optax transform, because the long momentum uses one global ratio r_t for all the tensors
that carry it, computed each step from a stored quadrature (nodes, weights) of the step-preconditioned Gauss-Newton matrix
(written into this state by the SLQ refresh, ``levanter.optim.slq``).

Roles (one per parameter leaf):

- ``hb_adam``  AdamH matrix: u = mhat/(sqrt(vhat)+eps) (Adam moments, bias-corrected), step on the hyperball.
- ``hb_muon``  MuonH matrix: u = 0.2 sqrt(max(fan_out, fan_in)) NS(momentum), step on the hyperball.
- ``adam``     plain Adam at adam_lr (embeddings, norm gains, biases), as in AdamH/MuonH.
- ``eu_adana`` Euclidean ADana-SLQ (PyTorch adana-slq): theta -= s gamma [g + A m]/(sqrt v + eps), decaying WD.
- ``eu_msign`` Euclidean hybrid-v3 hidden matrix: theta -= s gamma [0.2 sqrt(max dim) NS5(g + beta buf) + A m/(sqrt v + eps)].
- ``eu_adamw`` Euclidean hybrid-v3 non-hidden tensor: d-muon's AdamW (0.8/0.999, bias-corrected).

The long term is A_t m' with m' = m/(sqrt v + eps), (m, v) ADana's moments averaged over the window Delta_t = delta/(delta + t)
(or a constant Delta), and A_t = r_t / Delta_t. On the hyperball (shared normalizer):

    W <- W - eta_t ||W|| (u + A_t m') / ||u||,   then rescaled back to ||W||,

so with r = 0 a hyperball role is exactly AdamH / MuonH (bit for bit: the same operations). For hb_muon the Moonlight scale
c = 0.2 sqrt(max dim) is folded in as (u + (A/c) m')/||u||, which equals (c u + A m')/||c u||.

The SLQ operator is R GN R with R = sqrt(gamma_T) (sqrt(v) + eps)^(-1/2) on the measured tensors, where gamma_T is the tensor's
effective peak Euclidean rate: the peak lr for the Euclidean roles, eta_peak ||W||/||u|| (per matrix) on the hyperball. The count
is then N(Delta) = sum_k w_k theta_k/(theta_k + Delta) (gamma folded into R, so no separate rate in the kernel), and
r_t = min(cap, S / N(Delta_t)) with S = s * (tokens per step) for the measured ratio.
"""

import dataclasses
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from optax import tree_utils as otu

import haliax as hax
import haliax.nn as hnn

import levanter.tracker
from levanter.optim.config import OptimizerConfig
from levanter.optim.util import (
    _NORM_FLOOR,
    CoefficientType,
    is_linear_like_module,
    map_flattened_linear_layers,
    norm_preserving_update,
    zeropower_via_newtonschulz5,
)
from levanter.utils.jax_utils import leaf_key_paths

HYPERBALL_ROLES = ("hb_adam", "hb_muon")
EUCLID_ROLES = ("eu_adana", "eu_msign", "eu_adamw")


@dataclass(frozen=True)
class LeafInfo:
    """Static description of one parameter leaf. Deliberately not a pytree, so it is a leaf of the label tree."""

    role: str
    long: bool  # carries the long momentum and enters the count
    measure: bool  # inside the SLQ operator (needs ADana's m, v)
    decay: bool  # decaying weight decay (Euclidean roles only)
    scale: float  # muon roles: 0.2 sqrt(max(fan_out, fan_in)) of the flattened matrix
    group: str  # clipping group
    path: str


# --------------------------------------------------------------------------------------------------- labelling
def _axes_size(spec) -> int:
    axes = spec if isinstance(spec, (tuple, list)) else (spec,)
    return int(np.prod([a.size for a in axes]))


def _muon_scale(layer) -> float:
    if isinstance(layer, hnn.Linear):
        return 0.2 * float(np.sqrt(max(_axes_size(layer.Out), _axes_size(layer.In))))
    w = layer.weight
    return 0.2 * float(np.sqrt(max(w.shape[-2:])))


def label_params(params, family: str, *, clip_mode: str = "per_group"):
    """Label tree (prefix of `params`) of LeafInfo for an optimizer family.

    adamh / muonh follow Levanter's AdamH / MuonH masks exactly (same groups, so per-group clipping matches).
    eu_adana: every tensor is ADana with the long term (PyTorch adana-slq scope).
    eu_hybrid: hidden matrices (Linear weights other than lm_head) are msign + long term, the rest AdamW (PyTorch hybrid-v3 with
    --v3_mom hidden). Every tensor is measured (R uses ADana's v everywhere), the count covers the hidden ones.
    """
    if family not in ("adamh", "muonh", "eu_adana", "eu_hybrid"):
        raise ValueError(family)
    paths = leaf_key_paths(params, is_leaf=is_linear_like_module)

    def info(role, long, measure, decay, scale, group, path):
        group = "all" if clip_mode == "global" else group
        return LeafInfo(role, bool(long), bool(measure), bool(decay), float(scale), group, path)

    def fn(node, path):
        if isinstance(path, hax.NamedArray):  # leaf_key_paths keeps NamedArray wrappers around the path string
            path = path.array
        path_str = ".".join(path) if isinstance(path, (list, tuple)) else str(path)
        linear = is_linear_like_module(node)
        has_bias = linear and getattr(node, "bias", None) is not None

        def linear_labels(weight_info, bias_info):
            if isinstance(node, eqx.nn.Linear):
                return eqx.tree_at(lambda m: (m.weight, m.bias), node, (weight_info, bias_info if has_bias else None))
            return dataclasses.replace(node, weight=weight_info, bias=bias_info if has_bias else None)

        if family == "adamh":
            if "Embedding" in path_str or not linear:
                return info("adam", 0, 0, 0, 1.0, "adam", path_str)
            return linear_labels(
                info("hb_adam", 1, 1, 0, 1.0, "adamh", path_str + ".weight"),
                info("adam", 0, 0, 0, 1.0, "adam", path_str + ".bias"),
            )
        if family == "muonh":
            if "Embedding" in path_str:
                return info("adam", 0, 0, 0, 1.0, "adam", path_str)
            if "lm_head" in path_str and linear:
                return linear_labels(
                    info("hb_adam", 0, 0, 0, 1.0, "adamh", path_str + ".weight"),
                    info("adam", 0, 0, 0, 1.0, "adam", path_str + ".bias"),
                )
            if "lm_head" in path_str:
                return info("hb_adam", 0, 0, 0, 1.0, "adamh", path_str)
            if isinstance(node, hnn.Linear):
                return linear_labels(
                    info("hb_muon", 1, 1, 0, _muon_scale(node), "muonh", path_str + ".weight"),
                    info("adam", 0, 0, 0, 1.0, "adam", path_str + ".bias"),
                )
            return info("adam", 0, 0, 0, 1.0, "adam", path_str)
        if family == "eu_adana":
            if linear:
                return linear_labels(
                    info("eu_adana", 1, 1, 1, 1.0, "all", path_str + ".weight"),
                    info("eu_adana", 1, 1, 0, 1.0, "all", path_str + ".bias"),
                )
            return info("eu_adana", 1, 1, 0, 1.0, "all", path_str)
        # eu_hybrid
        if linear and "lm_head" not in path_str and isinstance(node, hnn.Linear):
            return linear_labels(
                info("eu_msign", 1, 1, 1, _muon_scale(node), "all", path_str + ".weight"),
                info("eu_adamw", 0, 1, 0, 1.0, "all", path_str + ".bias"),
            )
        if linear:
            return linear_labels(
                info("eu_adamw", 0, 1, 1, 1.0, "all", path_str + ".weight"),
                info("eu_adamw", 0, 1, 0, 1.0, "all", path_str + ".bias"),
            )
        return info("eu_adamw", 0, 1, 0, 1.0, "all", path_str)

    return hax.tree_util.tree_map(fn, params, paths, is_leaf=is_linear_like_module)


def _is_info(x):
    return isinstance(x, LeafInfo)


def info_leaves(info_tree) -> list[LeafInfo]:
    return jax.tree.leaves(info_tree, is_leaf=_is_info)


def measure_mask(info_tree):
    """Bool prefix tree for eqx.filter: True on the leaves inside the SLQ operator."""
    return jax.tree.map(lambda i: i.measure, info_tree, is_leaf=_is_info)


# --------------------------------------------------------------------------------------------------- array helpers
def _raw(x):
    return x.array if isinstance(x, hax.NamedArray) else x


def _like(template, arr):
    if isinstance(template, hax.NamedArray):
        return hax.named(arr, template.axes)
    return arr


def _map(f, info_tree, *trees):
    """Map f(info, *subtrees) over the info leaves (each other tree has info_tree's structure as a prefix)."""
    return jax.tree.map(f, info_tree, *trees, is_leaf=_is_info)


class _Pack:
    """Several per-leaf results carried through one tree map (not a pytree, so it is a leaf)."""

    __slots__ = ("vals",)

    def __init__(self, vals):
        self.vals = vals


def _unpack(tree, k):
    return jax.tree.map(lambda x: x.vals[k], tree, is_leaf=lambda x: isinstance(x, _Pack))


def _leaves_of(tree):
    return jax.tree.leaves(tree, is_leaf=lambda x: isinstance(x, _Pack))


def _matrix_norm(x):
    """Frobenius norm per matrix: one norm for ndim <= 2, per axis-0 slice (stacked layers) otherwise (keepdims)."""
    if x.ndim <= 2:
        return jnp.linalg.norm(x)
    return jnp.sqrt(jnp.sum(jnp.square(x), axis=tuple(range(1, x.ndim)), keepdims=True))


def hyperball_update(param, u, d, learning_rate, unorm=None):
    """norm_preserving_update with a separate direction d and normalizer u: W - lr ||W|| d / ||u||, rescaled to ||W||.
    With d is u this performs exactly the operations of util.norm_preserving_update. unorm, if given, replaces ||u||
    (shape of _matrix_norm(u))."""
    if param.ndim == 2:
        param_norm = jnp.linalg.norm(param)
        un = jnp.linalg.norm(u) if unorm is None else unorm.astype(param.dtype)
        new_param = param - learning_rate * d * param_norm / jnp.maximum(un, _NORM_FLOOR)
        return new_param / jnp.linalg.norm(new_param) * param_norm - param
    axes = tuple(range(1, param.ndim))
    param_norm = jnp.sqrt(jnp.sum(jnp.square(param), axis=axes, keepdims=True))
    update_norm = jnp.sqrt(jnp.sum(jnp.square(u), axis=axes, keepdims=True)) if unorm is None else unorm.astype(param.dtype)
    new_param = param - learning_rate * d * param_norm / jnp.maximum(update_norm, _NORM_FLOOR)
    new_param_norm = jnp.sqrt(jnp.sum(jnp.square(new_param), axis=axes, keepdims=True))
    return new_param / jnp.maximum(new_param_norm, _NORM_FLOOR) * param_norm - param


# --------------------------------------------------------------------------------------------------- the transform
class LongMomentumState(NamedTuple):
    count: jax.Array  # int32, steps taken
    mu: Any  # Adam / AdamH first moment, momentum buffer (muon roles), AdamW a1 (eu_adamw)
    nu: Any  # Adam / AdamH second moment, AdamW a2
    m: Any  # ADana first moment (measured leaves)
    v: Any  # ADana second moment (measured leaves)
    gamma: Any  # effective peak Euclidean rate per matrix (measured leaves), raw arrays
    nodes: jax.Array  # (m_max,) quadrature nodes of R GN R
    weights: jax.Array  # (m_max,) counted weights (Aitken-corrected, summed over the long blocks)
    have_quad: jax.Array  # bool
    next_refresh: jax.Array  # int32: refresh when count >= next_refresh (host side reads it)
    n_refresh: jax.Array  # int32


@dataclass(frozen=True)
class LongMomentumSpec:
    """Static settings of the transform (hashable; the schedules are passed separately)."""

    family: str
    peak_lr: float
    ratio_mode: str = "measured"  # measured | hand | zero
    s: float = 0.0  # budget fraction (measured)
    tokens_per_step: float = 0.0  # B * L (measured): S = s * tokens_per_step
    tstar: float = 1.0  # hand: r = min(cap, (tstar/t)^kappa), tstar in steps
    kappa: float = 0.75
    cap: float = 1.0
    delta: float = 8.0  # Delta_t = delta / (delta + t)
    delta_const: float = 0.0  # > 0: constant Delta
    adana_eps: float = 1e-8
    # short-memory optimizer
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    # hb_adam leaves that carry the long term: base direction u. "adamh": u = mhat/(sqrt(vhat)+eps) (AdamH's moments);
    # "adana": u = g/(sqrt(v)+adana_eps) with ADana's v, the hyperball form of Euclidean ADana's (g + A m)/(sqrt v + eps):
    # one second moment for both terms, the same one the SLQ operator uses; no AdamH buffers on those leaves.
    # The "adana" base also normalizes by nbar_t = (1 - Delta_t) nbar_{t-1} + Delta_t ||u_t|| (nbar_1 = ||u_1||) instead of
    # the current ||u_t||; nbar is carried in gamma = peak_lr ||W|| / nbar (||W|| is fixed on the hyperball).
    base: str = "adamh"
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    ns_eps: float = 1e-8
    coefficient_type: CoefficientType = "quintic"
    ns_bf16: bool = False
    # Euclidean roles
    weight_decay: float = 0.0
    wd_decaying: bool = True
    wd_ts: float = 1.0
    eu_beta1: float = 0.8
    eu_beta2: float = 0.999
    va: float = 1.0
    # clipping
    max_grad_norm: Optional[float] = None
    clip_mode: str = "per_group"
    m_max: int = 128
    first_refresh: int = 4


def _delta(spec: LongMomentumSpec, t):
    if spec.delta_const > 0:
        return jnp.asarray(spec.delta_const, jnp.float32)
    return spec.delta / (spec.delta + t)


def count_from_quadrature(nodes, weights, D):
    th = jnp.maximum(nodes, 0.0)
    return jnp.sum(weights * th / (th + D))


def _ratio(spec: LongMomentumSpec, state: LongMomentumState, t, D):
    if spec.ratio_mode == "zero":
        z = jnp.zeros((), jnp.float32)
        return z, z
    if spec.ratio_mode == "hand":
        r = jnp.minimum(spec.cap, (spec.tstar / jnp.maximum(t, 1.0)) ** spec.kappa)
        n = count_from_quadrature(state.nodes, state.weights, D)
        return r.astype(jnp.float32), n
    n = jnp.maximum(count_from_quadrature(state.nodes, state.weights, D), 1e-12)
    S = spec.s * spec.tokens_per_step
    r = jnp.where(state.have_quad, jnp.minimum(S / n, spec.cap), 0.0)
    return r.astype(jnp.float32), n


def long_momentum(spec: LongMomentumSpec, learning_rate, adam_lr) -> optax.GradientTransformationExtraArgs:
    eu = spec.family.startswith("eu_")

    def init_fn(params):
        info = label_params(params, spec.family, clip_mode=spec.clip_mode)

        def zeros(p):
            return jax.tree.map(jnp.zeros_like, p)

        def adana_base(i):
            return i.role == "hb_adam" and i.long and spec.base in ("adana", "adana_proj")

        def mu0(i, p):
            ok = i.role in ("adam", "hb_adam", "hb_muon", "eu_msign", "eu_adamw") and not adana_base(i)
            return zeros(p) if ok else None

        def nu0(i, p):
            return zeros(p) if i.role in ("adam", "hb_adam", "eu_adamw") and not adana_base(i) else None

        def mv0(i, p):
            return jax.tree.map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), p) if i.measure else None

        def gamma0(i, p):
            if not i.measure:
                return None
            a = _raw(p)
            shape = () if (eu or a.ndim <= 2) else (a.shape[0],) + (1,) * (a.ndim - 1)
            return jnp.full(shape, spec.peak_lr, jnp.float32)

        return LongMomentumState(
            count=jnp.zeros([], jnp.int32),
            mu=_map(mu0, info, params),
            nu=_map(nu0, info, params),
            m=_map(mv0, info, params),
            v=_map(mv0, info, params),
            gamma=_map(gamma0, info, params),
            nodes=jnp.zeros((spec.m_max,), jnp.float32),
            weights=jnp.zeros((spec.m_max,), jnp.float32),
            have_quad=jnp.zeros([], bool),
            next_refresh=jnp.asarray(spec.first_refresh, jnp.int32),
            n_refresh=jnp.zeros([], jnp.int32),
        )

    def update_fn(updates, state: LongMomentumState, params=None, **extra_args):
        if params is None:
            raise ValueError("long_momentum needs params")
        info = label_params(params, spec.family, clip_mode=spec.clip_mode)
        leaves = info_leaves(info)
        count_inc = optax.safe_increment(state.count)
        t = count_inc.astype(jnp.float32)
        D = _delta(spec, t)
        r, n_count = _ratio(spec, state, t, D)
        A = r / D
        lr = learning_rate
        sched = lr / spec.peak_lr

        # ---- clipping (per group as optax.clip_by_global_norm inside each multi_transform branch, or global)
        if spec.max_grad_norm:
            packs = _leaves_of(_map(lambda i, g: _Pack((i.group, g)), info, updates))
            groups = list(dict.fromkeys(pk.vals[0] for pk in packs))
            # same leaves, same order, same reduction as optax.clip_by_global_norm on each masked group
            gnorm = {grp: optax.global_norm([a for pk in packs if pk.vals[0] == grp for a in jax.tree.leaves(pk.vals[1])])
                     for grp in groups}
            max_norm = spec.max_grad_norm

            def clip(i, g):
                gn = gnorm[i.group]
                trigger = jnp.squeeze(gn < max_norm)
                return jax.tree.map(lambda x: jax.lax.select(trigger, x, (x / gn.astype(x.dtype)) * max_norm), g)

            updates = _map(clip, info, updates)

        # ---- short-memory buffers and the Newton-Schulz inputs
        def momentum_step(i, g, buf):
            if i.role == "hb_muon":
                b = jax.tree.map(lambda m_, g_: spec.momentum * m_ + g_, buf, g)
                n = jax.tree.map(lambda m_, g_: spec.momentum * m_ + g_, b, g) if spec.nesterov else b
                return _Pack((b, n))
            if i.role == "eu_msign":
                b = jax.tree.map(lambda m_, g_: m_ * spec.momentum + g_, buf, g)
                n = jax.tree.map(lambda m_, g_: g_ + spec.momentum * m_, b, g)
                return _Pack((b, n))
            return _Pack((buf, None))

        bufs_nes = _map(momentum_step, info, updates, state.mu)
        new_buf = _unpack(bufs_nes, 0)
        nes = _unpack(bufs_nes, 1)

        def ns(layer):
            w = layer.weight.array
            if spec.ns_bf16:
                o = zeropower_via_newtonschulz5(w.astype(jnp.bfloat16), steps=spec.ns_steps, eps=spec.ns_eps,
                                                coefficient_type=spec.coefficient_type).astype(w.dtype)
            else:
                o = zeropower_via_newtonschulz5(w, steps=spec.ns_steps, eps=spec.ns_eps, coefficient_type=spec.coefficient_type)
            return dataclasses.replace(layer, weight=dataclasses.replace(layer.weight, array=o))

        has_muon = any(i.role in ("hb_muon", "eu_msign") for i in leaves)
        ortho = map_flattened_linear_layers(ns, nes) if has_muon else nes

        # ---- per-leaf updates
        def leaf(i: LeafInfo, p, g, mu, nu, m, v, gam, o, buf):
            pa, ga = _raw(p), _raw(g)
            out_mu, out_nu, out_m, out_v, out_gam = mu, nu, m, v, gam
            mprime = None
            if i.measure:
                ma, va = _raw(m), _raw(v)
                gf = ga.astype(jnp.float32)
                if eu:  # torch: m.lerp_(g, D); v.mul_(1-D).addcmul_(g, g, value=D)
                    ma = ma + D * (gf - ma)
                    va = va * (1 - D) + D * gf * gf
                else:
                    ma = (1 - D) * ma + D * gf
                    va = (1 - D) * va + D * gf * gf
                out_m, out_v = _like(m, ma), _like(v, va)
                inv = 1.0 / (jnp.sqrt(va) + spec.adana_eps)
                mprime = ma * inv
            Al = A if i.long else 0.0

            if i.role == "adam":
                mua = otu.tree_update_moment(ga, _raw(mu), spec.beta1, 1)
                nua = otu.tree_update_moment_per_elem_norm(ga, _raw(nu), spec.beta2, 2)
                mh = otu.tree_bias_correction(mua, spec.beta1, count_inc)
                nh = otu.tree_bias_correction(nua, spec.beta2, count_inc)
                u = mh / (jnp.sqrt(nh + 0.0) + spec.epsilon)
                upd = u * (-adam_lr)
                return _like(p, upd), _like(mu, mua), _like(nu, nua), out_m, out_v, out_gam

            if i.role == "hb_adam" and i.long and spec.base == "adana_proj":
                # naive projected ADana-SLQ: W <- P(W - lr (g + A m)/(sqrt v + eps)), P = rescale to ||W||; lr is a global
                # Euclidean rate (no per-matrix normalizer), so gamma = peak_lr on every measured matrix.
                d = (ga.astype(jnp.float32) * inv + Al * mprime).astype(ga.dtype)
                wn = _matrix_norm(pa)
                new = pa - lr * d
                upd = new / jnp.maximum(_matrix_norm(new), _NORM_FLOOR) * wn - pa
                out_gam = jnp.full_like(gam, spec.peak_lr)
                return _like(p, upd), mu, nu, out_m, out_v, out_gam

            if i.role == "hb_adam" and i.long and spec.base == "adana":
                u = (ga.astype(jnp.float32) * inv).astype(ga.dtype)
                un = _matrix_norm(u).astype(jnp.float32)
                wn = _matrix_norm(pa).astype(jnp.float32)
                nprev = spec.peak_lr * wn / jnp.maximum(gam.astype(jnp.float32), 1e-30)
                nbar = jnp.where(t <= 1.0, un, (1 - D) * nprev + D * un)
                upd = hyperball_update(pa, u, u + Al * mprime.astype(u.dtype), lr, unorm=nbar)
                out_gam = (spec.peak_lr * wn / jnp.maximum(nbar, _NORM_FLOOR)).astype(jnp.float32)
                return _like(p, upd), mu, nu, out_m, out_v, out_gam

            if i.role == "hb_adam":
                mua = otu.tree_update_moment(ga, _raw(mu), spec.beta1, 1)
                nua = otu.tree_update_moment_per_elem_norm(ga, _raw(nu), spec.beta2, 2)
                mh = otu.tree_bias_correction(mua, spec.beta1, count_inc)
                nh = otu.tree_bias_correction(nua, spec.beta2, count_inc)
                u = mh / (jnp.sqrt(nh) + spec.epsilon)
                if i.long:
                    upd = hyperball_update(pa, u, u + Al * mprime.astype(u.dtype), lr)
                else:
                    upd = norm_preserving_update(pa, u, lr)
                if i.measure:
                    out_gam = (spec.peak_lr * _matrix_norm(pa) / jnp.maximum(_matrix_norm(u), _NORM_FLOOR)).astype(jnp.float32)
                return _like(p, upd), _like(mu, mua), _like(nu, nua), out_m, out_v, out_gam

            if i.role == "hb_muon":
                u = _raw(o)
                if i.long:
                    upd = hyperball_update(pa, u, u + (Al / i.scale) * mprime.astype(u.dtype), lr)
                else:
                    upd = norm_preserving_update(pa, u, lr)
                if i.measure:
                    out_gam = (spec.peak_lr * _matrix_norm(pa) / jnp.maximum(i.scale * _matrix_norm(u), _NORM_FLOOR)
                               ).astype(jnp.float32)
                return _like(p, upd), buf, nu, out_m, out_v, out_gam

            # ---- Euclidean roles (PyTorch adana-slq / hybrid-v3), then decaying weight decay
            if i.role == "eu_adana":
                inv = 1.0 / (jnp.sqrt(_raw(out_v)) + spec.adana_eps)
                step = -lr * (ga * inv + Al * mprime)
                new_mu, new_nu = mu, nu
            elif i.role == "eu_msign":
                step = -lr * spec.va * i.scale * _raw(o) - lr * Al * mprime
                new_mu, new_nu = buf, nu
            elif i.role == "eu_adamw":
                b1, b2 = spec.eu_beta1, spec.eu_beta2
                a1 = _raw(mu) + (1 - b1) * (ga - _raw(mu))
                a2 = _raw(nu) + (1 - b2) * (ga * ga - _raw(nu))
                sc = (1 - b1**t) / jnp.sqrt(1 - b2**t)
                step = -lr * spec.va / sc * (a1 / (jnp.sqrt(a2) + spec.epsilon))
                if i.long:
                    step = step - lr * Al * mprime
                new_mu, new_nu = _like(mu, a1), _like(nu, a2)
            else:
                raise ValueError(i.role)
            new_p = pa + step.astype(pa.dtype)
            if i.decay and spec.weight_decay:
                if spec.wd_decaying:
                    wdf = -spec.weight_decay / (1 + t / spec.wd_ts) * sched
                else:
                    wdf = -spec.weight_decay * sched
                new_p = new_p * (1 + wdf)
            out_gam = jnp.full(jnp.shape(gam), spec.peak_lr, jnp.float32) if i.measure else gam
            return _like(p, new_p - pa), new_mu, new_nu, out_m, out_v, out_gam

        res = _map(lambda *a: _Pack(leaf(*a)), info, params, updates, state.mu, state.nu, state.m, state.v, state.gamma,
                   ortho, new_buf)
        upd, mu, nu, m, v, gam = (_unpack(res, k) for k in range(6))

        logs = {"longmom/ratio": r, "longmom/A": A, "longmom/Delta": D, "longmom/N": n_count,
                "longmom/have_quad": state.have_quad.astype(jnp.float32)}
        lg = gamma_log10(gam)
        if lg is not None:
            logs.update({"longmom/log10_gamma_min": jnp.min(lg), "longmom/log10_gamma_med": jnp.median(lg),
                         "longmom/log10_gamma_max": jnp.max(lg)})
        levanter.tracker.jit_log(logs)
        new_state = state._replace(count=count_inc, mu=mu, nu=nu, m=m, v=v, gamma=gam)
        return upd, new_state

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


# --------------------------------------------------------------------------------------------------- state access
def gamma_log10(gamma_tree):
    """log10 of every measured matrix's gamma (eta_peak ||W||/||u|| on the hyperball), flattened; stacked layers give one
    entry per layer. Used for the per-step min / median / max in the tracker."""
    xs = [jnp.ravel(_raw(x)).astype(jnp.float32) for x in jax.tree.leaves(gamma_tree)]
    return jnp.log10(jnp.concatenate(xs)) if xs else None


def gamma_table(info_tree, params, gamma_tree):
    """Host-side table of the stored gammas: (names, gamma, ||W||), one entry per matrix (per layer for stacked layers), in a
    fixed order. ||u|| = eta_peak ||W|| / gamma on the hyperball roles."""
    rows = []

    def f(i, p, g):
        if i.measure and g is not None:
            ga = np.ravel(np.asarray(jax.device_get(_raw(g)), dtype=np.float64))
            wa = np.ravel(np.asarray(jax.device_get(_matrix_norm(_raw(p).astype(jnp.float32))), dtype=np.float64))
            if wa.size == 1 and ga.size > 1:
                wa = np.full_like(ga, wa[0])
            names = [i.path] if ga.size == 1 else [f"{i.path}[{k}]" for k in range(ga.size)]
            rows.append((names, ga, wa))
        return None

    _map(f, info_tree, params, gamma_tree)
    names = [n for r in rows for n in r[0]]
    gam = np.concatenate([r[1] for r in rows]) if rows else np.zeros(0)
    wn = np.concatenate([r[2] for r in rows]) if rows else np.zeros(0)
    return names, gam, wn


def find_long_state(opt_state) -> LongMomentumState:
    found = [x for x in jax.tree.leaves(opt_state, is_leaf=lambda x: isinstance(x, LongMomentumState))
             if isinstance(x, LongMomentumState)]
    if len(found) != 1:
        raise ValueError(f"expected one LongMomentumState in the optimizer state, found {len(found)}")
    return found[0]


def replace_long_state(opt_state, new: LongMomentumState):
    return jax.tree.map(lambda x: new if isinstance(x, LongMomentumState) else x, opt_state,
                        is_leaf=lambda x: isinstance(x, LongMomentumState))


# --------------------------------------------------------------------------------------------------- configs
@dataclass(frozen=True)
class _LongMomentumConfigBase(OptimizerConfig):
    """Shared knobs. ratio_mode: measured (SLQ, r = min(1, s B L / N)), hand (r = min(1, (t*/t)^kappa)), zero."""

    ratio_mode: str = "measured"
    s: float = 0.125
    tokens_per_step: float = 0.0  # B * L; set by the launcher
    tstar: float = 1.0  # steps
    kappa: float = 0.75
    cap: float = 1.0
    delta: float = 8.0
    delta_const: float = 0.0
    adana_eps: float = 1e-8
    m_max: int = 128
    first_refresh: int = 4

    def _spec_kwargs(self):
        return dict(
            peak_lr=self.learning_rate, ratio_mode=self.ratio_mode, s=self.s, tokens_per_step=self.tokens_per_step,
            tstar=self.tstar, kappa=self.kappa, cap=self.cap, delta=self.delta, delta_const=self.delta_const,
            adana_eps=self.adana_eps, m_max=self.m_max, first_refresh=self.first_refresh,
        )


@OptimizerConfig.register_subclass("adamH_dana")
@dataclass(frozen=True)
class AdamHDanaConfig(_LongMomentumConfigBase):
    """AdamH + long momentum on the AdamH matrices (incl. lm_head); embeddings / norms plain Adam. r = 0 is AdamH."""

    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    max_grad_norm: Optional[float] = 1.0
    adam_lr: float = 6e-4
    base: str = "adamh"  # long-term matrices' base direction: "adamh" (r = 0 is AdamH), "adana" (g/(sqrt v + eps), averaged
    # normalizer) or "adana_proj" (Euclidean ADana-SLQ step at a global rate, then projection to ||W||)

    def spec(self) -> LongMomentumSpec:
        return LongMomentumSpec(family="adamh", beta1=self.beta1, beta2=self.beta2, epsilon=self.epsilon,
                                base=self.base,
                                max_grad_norm=self.max_grad_norm, clip_mode="per_group", **self._spec_kwargs())

    def build(self, num_train_steps):
        spec = self.spec()
        return optax.inject_hyperparams(lambda learning_rate, adam_lr: long_momentum(spec, learning_rate, adam_lr))(
            learning_rate=self.lr_scheduler(num_train_steps),
            adam_lr=self.lr_scheduler(num_train_steps, override_lr=self.adam_lr),
        )


@OptimizerConfig.register_subclass("muonH_dana")
@dataclass(frozen=True)
class MuonHDanaConfig(_LongMomentumConfigBase):
    """MuonH + long momentum on the MuonH (hidden) matrices; lm_head AdamH, the rest Adam. r = 0 is MuonH."""

    adam_lr: float = 6e-4
    momentum: float = 0.95
    nesterov: bool = True
    backend_steps: int = 5
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    muon_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    coefficient_type: CoefficientType = "quintic"

    def spec(self) -> LongMomentumSpec:
        return LongMomentumSpec(family="muonh", beta1=self.beta1, beta2=self.beta2, epsilon=self.epsilon,
                                momentum=self.momentum, nesterov=self.nesterov, ns_steps=self.backend_steps,
                                ns_eps=self.muon_epsilon, coefficient_type=self.coefficient_type,
                                max_grad_norm=self.max_grad_norm, clip_mode="per_group", **self._spec_kwargs())

    def build(self, num_train_steps):
        spec = self.spec()
        return optax.inject_hyperparams(lambda learning_rate, adam_lr: long_momentum(spec, learning_rate, adam_lr))(
            learning_rate=self.lr_scheduler(num_train_steps),
            adam_lr=self.lr_scheduler(num_train_steps, override_lr=self.adam_lr),
        )


@OptimizerConfig.register_subclass("adana_slq_eu")
@dataclass(frozen=True)
class AdanaSlqEuclidConfig(_LongMomentumConfigBase):
    """Euclidean ADana-SLQ, the PyTorch adana-slq arm (Enoki parity). weight_decay = omega / wd_ts with wd_decaying."""

    wd_ts: float = 1.0
    wd_decaying: bool = True
    max_grad_norm: Optional[float] = 0.5

    def spec(self) -> LongMomentumSpec:
        return LongMomentumSpec(family="eu_adana", weight_decay=self.weight_decay, wd_decaying=self.wd_decaying,
                                wd_ts=self.wd_ts, max_grad_norm=self.max_grad_norm, clip_mode="global",
                                **self._spec_kwargs())

    def build(self, num_train_steps):
        spec = self.spec()
        return optax.inject_hyperparams(lambda learning_rate: long_momentum(spec, learning_rate, 0.0))(
            learning_rate=self.lr_scheduler(num_train_steps))


@OptimizerConfig.register_subclass("hybrid_v3_eu")
@dataclass(frozen=True)
class HybridV3EuclidConfig(_LongMomentumConfigBase):
    """Euclidean hybrid-v3 (--v3_mom hidden --hyb_va 1 --hyb_plain adamw): the PyTorch muon-class arms (Enoki parity)."""

    wd_ts: float = 1.0
    wd_decaying: bool = True
    beta1: float = 0.8
    beta2: float = 0.999
    epsilon: float = 1e-8
    momentum: float = 0.95
    backend_steps: int = 5
    va: float = 1.0
    max_grad_norm: Optional[float] = 0.5

    def spec(self) -> LongMomentumSpec:
        return LongMomentumSpec(family="eu_hybrid", weight_decay=self.weight_decay, wd_decaying=self.wd_decaying,
                                wd_ts=self.wd_ts, eu_beta1=self.beta1, eu_beta2=self.beta2, epsilon=self.epsilon,
                                momentum=self.momentum, ns_steps=self.backend_steps, ns_eps=1e-7,
                                coefficient_type="simple", ns_bf16=True, va=self.va, max_grad_norm=self.max_grad_norm,
                                clip_mode="global", **self._spec_kwargs())

    def build(self, num_train_steps):
        spec = self.spec()
        return optax.inject_hyperparams(lambda learning_rate: long_momentum(spec, learning_rate, 0.0))(
            learning_rate=self.lr_scheduler(num_train_steps))
