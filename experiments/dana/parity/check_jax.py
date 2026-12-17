# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay dump_torch.py / dump_torch_hybrid.py gradient sequences through levanter.optim.longmom and compare trajectories.

    python check_jax.py torch_adana.npz     # eu_adana: adana, fda, hs2
    python check_jax.py torch_hybrid.npz    # eu_hybrid: hyb, fd, hh

Elementwise roles must agree to fp32 rounding. The hidden matrices' msign step runs in bf16 on both sides (as the study
did), so their trajectories agree to bf16 rounding of the Newton-Schulz map; the map itself is checked in fp32.

The quadrature is installed in the long-momentum state before step 4 with nodes multiplied by the peak rate (the JAX
operator folds gamma into R, PyTorch keeps it in f = g theta / (g theta + D)).
"""

import sys

import equinox as eqx
import haliax as hax
import haliax.nn as hnn
import jax
import jax.numpy as jnp
import numpy as np

from levanter.optim.longmom import LongMomentumSpec, long_momentum
from levanter.optim.util import zeropower_via_newtonschulz5

jax.config.update("jax_platforms", "cpu")

Embed, Qkv, Embed2 = hax.Axis("embed", 32), hax.Axis("qkv", 96), hax.Axis("embed2", 32)
Vocab = hax.Axis("vocab", 64)  # set from the dump in main()
HeadIn = hax.Axis("head_in", 32)  # set from the dump in main()
HIDDEN = ("c_attn", "c_proj")
NAMES = {
    "c_attn": "transformer.h.0.attn.c_attn.weight",
    "c_proj": "transformer.h.0.attn.c_proj.weight",
    "ln": "transformer.h.0.ln_1.weight",
    "lm_head": "lm_head.weight",
}


class Tiny(eqx.Module):
    c_attn: hnn.Linear
    c_proj: hnn.Linear
    ln: hax.NamedArray
    lm_head: hnn.Linear


def build(arrays):
    """Tiny from torch-layout arrays (out, in)."""
    k = jax.random.split(jax.random.PRNGKey(0), 3)
    m = Tiny(
        hnn.Linear.init(In=Embed, Out=Qkv, key=k[0], use_bias=False),
        hnn.Linear.init(In=Embed2, Out=Embed, key=k[1], use_bias=False),
        hax.ones(Embed),
        hnn.Linear.init(In=HeadIn, Out=Vocab, key=k[2], use_bias=False),
    )

    def linear(layer, a):
        w = layer.weight
        out_first = w.axes[0] == layer.Out or (isinstance(layer.Out, tuple) and w.axes[0] in layer.Out)
        arr = a if out_first else a.T
        return dataclasses_replace(layer, weight=hax.named(jnp.asarray(arr), w.axes))

    return Tiny(linear(m.c_attn, arrays["c_attn"]), linear(m.c_proj, arrays["c_proj"]),
                hax.named(jnp.asarray(arrays["ln"]), (Embed,)), linear(m.lm_head, arrays["lm_head"]))


def dataclasses_replace(obj, **kw):
    import dataclasses

    return dataclasses.replace(obj, **kw)


def torch_layout(m: Tiny):
    def lin(layer):
        a = np.asarray(layer.weight.array)
        return a if layer.weight.axes[0] == layer.Out else a.T

    return {"c_attn": lin(m.c_attn), "c_proj": lin(m.c_proj), "ln": np.asarray(m.ln.array), "lm_head": lin(m.lm_head)}


def run_case(z, case):
    T = int(z["T"])
    peak = float(z["peak"])
    hybrid = case in ("hyb", "fd", "hh")
    kw = dict(family="eu_hybrid" if hybrid else "eu_adana", peak_lr=peak, weight_decay=float(z["weight_decay"]),
              wd_decaying=True, wd_ts=float(z["wd_ts"]), clip_mode="global", m_max=len(z["nodes"]),
              tokens_per_step=float(z["tokens_per_step"]))
    if hybrid:  # HybridV3EuclidConfig.spec
        kw.update(eu_beta1=0.8, eu_beta2=0.999, epsilon=1e-8, momentum=0.95, ns_steps=5, ns_eps=1e-7,
                  coefficient_type="simple", ns_bf16=True, va=1.0)
    if case in ("measured", "hyb"):
        kw.update(ratio_mode="measured", s=0.125)
    elif case in ("fixed_delta", "fd"):
        kw.update(ratio_mode="measured", s=0.125, delta_const=0.01)
    else:
        kw.update(ratio_mode="hand", tstar=5.0, kappa=0.75)
    spec = LongMomentumSpec(**kw)
    if hybrid:  # the count over the hidden blocks (PyTorch K_hid)
        names = [str(n) for n in z["names"]]
        weights = z["wT"][:, [names.index(NAMES[k]) for k in HIDDEN]].sum(axis=1)
    else:
        weights = z["w"]
    params = build({k: z[f"init/{v}"] for k, v in NAMES.items()})
    state = long_momentum(spec, peak, 0.0).init(params)
    step = jax.jit(lambda g, s_, p, lr: long_momentum(spec, lr, 0.0).update(g, s_, p))
    worst = {"elementwise": 0.0, "hidden": 0.0}
    init = torch_layout(params)
    for t in range(1, T + 1):
        if t == 4:
            state = state._replace(nodes=jnp.asarray(peak * z["nodes"], jnp.float32),
                                   weights=jnp.asarray(weights, jnp.float32), have_quad=jnp.asarray(True))
        grads = build({k: z[f"grads/{v}"][t - 1] for k, v in NAMES.items()})
        upd, state = step(grads, state, params, jnp.float32(z["lrs"][t - 1]))
        params = eqx.apply_updates(params, upd)
        got = torch_layout(params)
        for k, v in NAMES.items():
            want = z[f"{case}/{v}"][t - 1]
            if hybrid and k in HIDDEN:  # relative error of the displacement from init (bf16 msign on both sides)
                d_want = want - z[f"init/{v}"]
                err = float(np.linalg.norm((got[k] - init[k]) - d_want) / np.linalg.norm(d_want))
                worst["hidden"] = max(worst["hidden"], err)
            else:
                worst["elementwise"] = max(worst["elementwise"], float(np.max(np.abs(got[k] - want))))
    return worst


def main(path):
    global Vocab, HeadIn
    z = np.load(path)
    Vocab = hax.Axis("vocab", z["init/lm_head.weight"].shape[0])
    HeadIn = hax.Axis("head_in", z["init/lm_head.weight"].shape[1])
    hybrid = "hyb/ratio" in z
    ok = True
    if hybrid:
        for nm in ("tall", "wide"):
            x = jnp.asarray(z[f"ns/{nm}/in"])
            got = np.asarray(zeropower_via_newtonschulz5(x, steps=5, eps=1e-7, coefficient_type="simple"))
            err = float(np.max(np.abs(got - z[f"ns/{nm}/out"])))
            good = err < 1e-5
            ok &= good
            print(f"Newton-Schulz fp32 {nm}: max |jax - torch| = {err:.2e} {'OK' if good else 'FAIL'}")
    for case in (("hyb", "fd", "hh") if hybrid else ("measured", "fixed_delta", "hand")):
        worst = run_case(z, case)
        scale = max(float(np.max(np.abs(z[f"{case}/{v}"]))) for v in NAMES.values())
        good = worst["elementwise"] <= 1e-6 * max(scale, 1.0) and worst["hidden"] < 2e-2
        ok &= good
        msg = f"{case:12s} elementwise max |jax - torch| over {int(z['T'])} steps = {worst['elementwise']:.2e} (scale {scale:.3f})"
        if hybrid:
            msg += f"; hidden (bf16 msign) displacement rel err {worst['hidden']:.2e}"
        print(msg, "OK" if good else "FAIL")
    print("PARITY OK" if ok else "PARITY FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "torch_adana.npz")
