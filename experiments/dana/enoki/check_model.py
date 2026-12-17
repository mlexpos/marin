# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Load dump_torch_model.py's PyTorch Enoki weights into experiments/dana/enoki/model.py; compare loss and gradients (fp32).

    python -m experiments.dana.enoki.check_model torch_enoki.npz
"""

import dataclasses
import sys

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np

from experiments.dana.enoki.model import Enoki, EnokiConfig, loss_fn


def load(z, prefix="w/"):
    cfg = EnokiConfig(heads=int(z["heads"]), seq_len=int(z["seq"]), vocab=int(z["vocab"]))
    m = Enoki.init(cfg, jax.random.PRNGKey(0))
    W = lambda n: jnp.asarray(z[f"{prefix}{n}"])

    def lin(layer, arr):  # torch (out, in); haliax Linear weight is (Out..., In...) with out_first
        w = layer.weight
        return dataclasses.replace(layer, weight=hax.named(arr.reshape(w.array.shape), w.axes))

    blocks = []
    for i, b in enumerate(m.blocks):
        p = f"transformer.h.{i}."
        blocks.append(dataclasses.replace(
            b, ln_1=hax.named(W(p + "ln_1.weight"), b.ln_1.axes), c_attn=lin(b.c_attn, W(p + "attn.c_attn.weight")),
            q_ln=hax.named(W(p + "attn.q_layernorm.weight"), b.q_ln.axes),
            k_ln=hax.named(W(p + "attn.k_layernorm.weight"), b.k_ln.axes),
            attn_proj=lin(b.attn_proj, W(p + "attn.c_proj.weight")), ln_2=hax.named(W(p + "ln_2.weight"), b.ln_2.axes),
            c_fc=lin(b.c_fc, W(p + "mlp.c_fc.weight")), mlp_proj=lin(b.mlp_proj, W(p + "mlp.c_proj.weight"))))
    wte = dataclasses.replace(m.wte, weight=hax.named(W("transformer.wte.weight"), m.wte.weight.axes))
    return dataclasses.replace(m, wte=wte, blocks=blocks, ln_f=hax.named(W("transformer.ln_f.weight"), m.ln_f.axes),
                               lm_head=lin(m.lm_head, W("lm_head.weight")))


def torch_names(m):
    """(torch name, accessor) for every parameter."""
    out = [("transformer.wte.weight", lambda t: t.wte.weight), ("transformer.ln_f.weight", lambda t: t.ln_f),
           ("lm_head.weight", lambda t: t.lm_head.weight)]
    for i in range(len(m.blocks)):
        p = f"transformer.h.{i}."
        for tn, f in [("ln_1.weight", lambda b: b.ln_1), ("attn.c_attn.weight", lambda b: b.c_attn.weight),
                      ("attn.q_layernorm.weight", lambda b: b.q_ln), ("attn.k_layernorm.weight", lambda b: b.k_ln),
                      ("attn.c_proj.weight", lambda b: b.attn_proj.weight), ("ln_2.weight", lambda b: b.ln_2),
                      ("mlp.c_fc.weight", lambda b: b.c_fc.weight), ("mlp.c_proj.weight", lambda b: b.mlp_proj.weight)]:
            out.append((p + tn, lambda t, i=i, f=f: f(t.blocks[i])))
    return out


def main(path):
    jax.config.update("jax_default_matmul_precision", "highest")
    z = np.load(path)
    m = load(z)
    Batch, Pos = hax.Axis("batch", z["x"].shape[0]), hax.Axis("position", z["x"].shape[1])
    x = hax.named(jnp.asarray(z["x"], jnp.int32), (Batch, Pos))
    y = hax.named(jnp.asarray(z["y"], jnp.int32), (Batch, Pos))
    f = lambda mm: loss_fn(mm, x, y, attn="xla", dt=jnp.float32)
    (loss, ce), grads = eqx.filter_value_and_grad(f, has_aux=True)(m)
    print(f"loss jax {float(loss):.7f} torch {float(z['loss']):.7f} diff {abs(float(loss) - float(z['loss'])):.2e}")
    worst = 0.0
    for name, acc in torch_names(m):
        g = np.asarray(acc(grads).array).reshape(z[f"g/{name}"].shape)
        want = z[f"g/{name}"]
        rel = float(np.linalg.norm(g - want) / max(np.linalg.norm(want), 1e-30))
        worst = max(worst, rel)
        print(f"  {name:40s} grad rel {rel:.2e}")
    ok = abs(float(loss) - float(z["loss"])) < 1e-5 and worst < 1e-4

    if "gn/lm_head.weight" in z:  # the SLQ operator r GN(r u) against PyTorch's GaussNewtonOperator
        from dataclasses import dataclass as _dc

        from levanter.optim.longmom import label_params
        from levanter.optim.slq import GaussNewtonSLQ, SLQConfig

        @_dc
        class Ex:
            tokens: hax.NamedArray
            loss_weight: hax.NamedArray

        jax.tree_util.register_dataclass(Ex, data_fields=["tokens", "loss_weight"], meta_fields=[])
        info = label_params(m, "eu_adana", clip_mode="global")
        slq = GaussNewtonSLQ(SLQConfig(slq_batch=x.axis_size("batch"), chunk_seqs=1, precision="highest"), info,
                             logits_fn=lambda mm, ex: mm.logits(ex.tokens, attn="xla", dt=jnp.float32), Vocab=m.Vocab)
        slq._build()
        sub, rest = slq.split(m)
        Rtree = jax.tree.map(lambda a: 1.0 / jnp.sqrt(jnp.sqrt(a) + 1e-8), eqx.filter(load(z, "v/"), slq.mask))
        U = eqx.filter(load(z, "u/"), slq.mask)
        chunks, n_tokens, _ = slq.chunk_batch(Ex(x, hax.ones(x.axes)), 1)
        out = slq._gn(sub, rest, Rtree, chunks, n_tokens, U)
        gworst = 0.0
        for name, acc in torch_names(m):
            got = np.asarray(acc(out).array).reshape(z[f"gn/{name}"].shape)
            want = z[f"gn/{name}"]
            rel = float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-30))
            gworst = max(gworst, rel)
        print(f"SLQ operator r GN(r u) vs PyTorch GaussNewtonOperator: worst per-tensor rel {gworst:.2e}")
        ok = ok and gworst < 1e-4
    print("MODEL PARITY OK" if ok else "MODEL PARITY FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "torch_enoki.npz")
