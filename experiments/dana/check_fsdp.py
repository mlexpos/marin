# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FSDP checks for the long-momentum optimizers and the SLQ product, on all local GPUs vs one GPU.

  python experiments/dana/check_fsdp.py --slug 3e18 --arm adamh_dana|muonh_dana [--seqs 8] [--timing 32]

With Delphi's mesh (data = all devices, param_mapping embed -> data: parameters and optimizer state sharded over the GPUs):
  1. one optimizer step (hand ratio, so the long term is on) sharded == unsharded, to float32 reduction-order rounding;
  2. one Gauss-Newton product R GN R v (the SLQ operator) sharded == unsharded;
  3. timing of a GN product on --timing sequences sharded (one SLQ Lanczos step), and the memory high-water mark.
"""

import argparse
import dataclasses
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import delphi_train as delphi  # noqa: E402

import haliax as hax  # noqa: E402
from haliax.partitioning import set_mesh  # noqa: E402
from levanter.layers.attention import AttentionBackend, AttentionMask  # noqa: E402
from levanter.models.lm_model import LmExample  # noqa: E402
from levanter.optim.longmom import AdamHDanaConfig, MuonHDanaConfig, find_long_state, label_params  # noqa: E402
from levanter.optim.slq import GaussNewtonSLQ, SLQConfig  # noqa: E402
from levanter.trainer import TrainerConfig  # noqa: E402
from levanter.utils.mesh import MeshConfig  # noqa: E402


def model_config(slug):
    s = delphi.MODELS[slug]
    from levanter.layers.rotary import Llama3RotaryEmbeddingsConfig  # noqa: PLC0415
    from levanter.models.qwen import Qwen3Config  # noqa: PLC0415

    return Qwen3Config(hidden_dim=s.hidden_dim, intermediate_dim=s.intermediate_dim, num_layers=s.num_layers,
                       num_heads=s.num_heads, num_kv_heads=s.num_heads, max_seq_len=delphi.SEQUENCE_LENGTH,
                       tie_word_embeddings=False, scan_layers=True, gradient_checkpointing=True,
                       attn_backend=AttentionBackend.VANILLA,
                       rope=Llama3RotaryEmbeddingsConfig(theta=500000, factor=8, low_freq_factor=1, high_freq_factor=4,
                                                         original_max_position_embeddings=8192))


def opt_config(arm, slug):
    s = delphi.MODELS[slug]
    kw = dict(learning_rate=s.learning_rate, adam_lr=s.adam_lr, beta2=s.beta2, epsilon=s.epsilon, max_grad_norm=0.1,
              lr_schedule="constant", warmup=0.0, decay=0.0, min_lr_ratio=1.0, ratio_mode="hand", tstar=1000.0)
    return (AdamHDanaConfig if arm == "adamh_dana" else MuonHDanaConfig)(**kw)


def rel(a, b):
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    num = sum(float(jnp.sum((jnp.asarray(x, jnp.float64) - jnp.asarray(y, jnp.float64)) ** 2)) for x, y in zip(la, lb))
    den = sum(float(jnp.sum(jnp.asarray(y, jnp.float64) ** 2)) for y in lb)
    return (num / max(den, 1e-300)) ** 0.5


def to_host(tree):
    return jax.tree.map(lambda x: np.asarray(x), tree)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slug", default="3e18")
    p.add_argument("--arm", default="adamh_dana", choices=("adamh_dana", "muonh_dana"))
    p.add_argument("--seqs", type=int, default=8, help="sequences in the GN equality check")
    p.add_argument("--timing", type=int, default=32, help="sequences in the timed GN product (0: skip)")
    p.add_argument("--precision", default="highest")
    args = p.parse_args()

    n = jax.device_count()
    tc = TrainerConfig(mesh=MeshConfig(axes={"data": -1, "model": 1, "replica": 1}, dcn_axes={"replica_dcn": -1},
                                       batch_axis_name="batch", param_mapping={"embed": "data"}))
    mesh, pmap, cmap = tc.device_mesh, tc.parameter_axis_mapping, tc.compute_axis_mapping
    cfg = model_config(args.slug)
    Vocab = hax.Axis("vocab", 128256)
    opt = opt_config(args.arm, args.slug).build(100)
    print(f"devices {n}; slug {args.slug}; arm {args.arm}; mesh {dict(mesh.shape)}", flush=True)

    key = jax.random.PRNGKey(0)
    # ---- unsharded reference on device 0
    dev0 = jax.devices()[0]
    with jax.default_device(dev0):
        model1 = jax.jit(lambda k: cfg.build(Vocab, key=k))(key)
        leaves, treedef = jax.tree.flatten(model1)
        gk = jax.random.split(jax.random.PRNGKey(1), len(leaves))
        grads1 = jax.tree.unflatten(treedef, [jax.random.normal(k, x.shape, x.dtype) * 1e-3 for k, x in zip(gk, leaves)])
        st1 = jax.jit(opt.init)(model1)
        upd_fn = jax.jit(opt.update)
        u1, st1b = upd_fn(grads1, st1, model1)  # step 1
        u1, st1b = upd_fn(grads1, st1b, model1)  # step 2 (moments non-trivial)
        u1_host = to_host(u1)
        st_long1 = find_long_state(st1b)
    print("unsharded step done", flush=True)

    # ---- sharded
    with set_mesh(mesh), hax.axis_mapping(pmap):
        model4 = hax.shard(model1, pmap)
        grads4 = hax.shard(grads1, pmap)
        st4 = hax.named_jit(opt.init, axis_resources=pmap)(model4)
        upd4 = hax.named_jit(opt.update, axis_resources=pmap)
        u4, st4b = upd4(grads4, st4, model4)
        u4, st4b = upd4(grads4, st4b, model4)
        emb = model4.embeddings.token_embeddings.weight.array
        print("param sharding (embeddings):", emb.sharding, flush=True)
        mu_leaf = [x for x in jax.tree.leaves(find_long_state(st4b).m) if x.ndim >= 2][0]
        print("long-momentum state sharding (first m leaf):", mu_leaf.sharding, flush=True)
        r_upd = rel(to_host(u4), u1_host)
    print(f"[1] optimizer step: relative L2 difference sharded vs unsharded = {r_upd:.3e}", flush=True)

    # ---- GN product
    info = label_params(model1, "adamh" if args.arm == "adamh_dana" else "muonh")
    Batch, Pos = hax.Axis("batch", args.seqs), cfg.max_Pos
    tokens = hax.random.randint(jax.random.PRNGKey(5), (Batch, Pos), 0, Vocab.size)
    lw = hax.ones((Batch, Pos), dtype=jnp.float32) * LmExample.causal_loss_mask(Pos).astype(jnp.float32)
    example = LmExample(tokens=tokens, loss_weight=lw, attn_mask=AttentionMask.causal())
    scfg = SLQConfig(slq_batch=args.seqs, chunk_seqs=n, precision=args.precision)

    with jax.default_device(dev0):  # one sequence per chunk on one GPU (128k-vocab logits are 2 GB per sequence)
        slq1 = GaussNewtonSLQ(dataclasses.replace(scfg, chunk_seqs=1), info, Vocab=Vocab)
        slq1._build()
        sub, rest = slq1.split(model1)
        R = slq1.preconditioner(sub, st_long1, 1e-8)
        chunks, ntok, _ = slq1.chunk_batch(example, 1)
        z, v, vp, zn = slq1._init(sub, jax.random.PRNGKey(9))
        g1 = to_host(slq1._gn(sub, rest, R, chunks, ntok, v))
    print("unsharded GN product done", flush=True)
    with set_mesh(mesh), hax.axis_mapping(pmap):
        slq4 = GaussNewtonSLQ(scfg, info, Vocab=Vocab, parameter_mapping=pmap, compute_mapping=cmap)
        slq4._build()
        m4 = hax.shard(model1, pmap)
        sub4, rest4 = slq4.split(m4)
        R4 = hax.shard(R, pmap)
        ex4 = hax.shard(example, cmap)
        chunks4, ntok4, _ = slq4.chunk_batch(ex4, n)
        v4 = hax.shard(v, pmap)
        g4 = slq4._gn(sub4, rest4, R4, chunks4, ntok4, v4)
        print("GN output sharding (first leaf):", jax.tree.leaves(g4)[0].sharding, flush=True)
        r_gn = rel(to_host(g4), g1)
        print(f"[2] GN product: relative L2 difference sharded vs unsharded = {r_gn:.3e}", flush=True)

        if args.timing:
            B2 = hax.Axis("batch", args.timing)
            tok2 = hax.random.randint(jax.random.PRNGKey(6), (B2, Pos), 0, Vocab.size)
            lw2 = hax.ones((B2, Pos), dtype=jnp.float32) * LmExample.causal_loss_mask(Pos).astype(jnp.float32)
            ex2 = hax.shard(LmExample(tokens=tok2, loss_weight=lw2, attn_mask=AttentionMask.causal()), cmap)
            slq4.cfg = dataclasses.replace(scfg, slq_batch=args.timing)
            ch2, nt2, _ = slq4.chunk_batch(ex2, n)
            out = slq4._gn(sub4, rest4, R4, ch2, nt2, v4)
            jax.block_until_ready(out)
            t0 = time.time()
            for _ in range(3):
                out = slq4._gn(sub4, rest4, R4, ch2, nt2, v4)
            jax.block_until_ready(out)
            dt = (time.time() - t0) / 3
            mem = [d.memory_stats().get("peak_bytes_in_use", 0) / 2**30 for d in jax.local_devices()]
            print(f"[3] GN product on {args.timing} x {Pos.size} tokens over {n} GPUs: {dt:.2f} s "
                  f"(peak memory per GPU {max(mem):.1f} GiB); a 128-step Lanczos refresh ~ {128 * dt / 60:.1f} min",
                  flush=True)


if __name__ == "__main__":
    main()
