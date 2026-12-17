# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Packed NVTE checks beyond check_attention.py: rows with more than 128 documents, and data parallelism.

Compares against a dense fp32 reference with the block-causal document mask, on one GPU and sharded over all
GPUs (batch on the `data` mesh axis), forward and gradient.
"""

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
from haliax import Axis
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from levanter.layers.attention import _packed_nvte_sharded
from transformer_engine.jax.sharding import MeshResource, global_shard_guard

S, H, D = 4096, 4, 64
DOC_LENS = [731, 17, 300, 4096, 23, 9]  # rows with 6, 241, 14, 1, 179, 456 documents


def ids_for(n_rows):
    rows = [np.arange(S) // DOC_LENS[i % len(DOC_LENS)] for i in range(n_rows)]
    rows[0] = np.where(np.arange(S) < S - 1000, rows[0], -1)  # trailing eval padding (segment ID -1)
    return jnp.asarray(np.stack(rows), dtype=jnp.int32)


def reference(q, k, v, ids, scale):
    q, k, v = (x.astype(jnp.float32) for x in (q, k, v))
    s = jnp.einsum("bqhd,bkhd->bhqk", q, k) * scale
    causal = jnp.tril(jnp.ones((S, S), bool))
    mask = causal[None] & (ids[:, :, None] == ids[:, None, :])
    s = jnp.where(mask[:, None], s, -jnp.inf)
    return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, axis=-1), v)


def main():
    n = jax.device_count()
    B = 2 * n
    scale = D**-0.5
    q, k, v = [jax.random.normal(jax.random.key(i), (B, S, H, D), dtype=jnp.bfloat16) for i in range(3)]
    w = jax.random.normal(jax.random.key(9), (B, S, H, D), dtype=jnp.float32)
    ids = ids_for(B)
    Batch, Heads = Axis("batch", B), Axis("heads", H)

    def loss(fn, v):
        return (fn(q, k, v, ids).astype(jnp.float32) * w).sum()

    ref_out = jax.jit(lambda q, k, v, i: reference(q, k, v, i, scale))(q, k, v, ids)
    ref_grad = jax.jit(jax.grad(lambda v: loss(lambda *a: reference(*a, scale), v)))(v)

    def run(mesh_devices, mapping):
        mesh = Mesh(np.array(mesh_devices), ("data",))

        def fn(q, k, v, ids):
            return _packed_nvte_sharded(q, k, v, ids, ids, scale, True, (Batch,), (Heads,))

        with mesh, hax.axis_mapping(mapping), global_shard_guard(MeshResource(dp_resource="data")):
            put = lambda x: jax.device_put(x, NamedSharding(mesh, PartitionSpec("data")))
            qs, ks, vs, i_s = map(put, (q, k, v, ids))
            out = jax.jit(fn)(qs, ks, vs, i_s)
            grad = jax.jit(jax.grad(lambda v: (fn(qs, ks, v, i_s).astype(jnp.float32) * put(w)).sum()))(vs)
        return np.asarray(out, np.float32), np.asarray(grad, np.float32)

    def rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    ro, rg = np.asarray(ref_out), np.asarray(ref_grad, np.float32)
    o1, g1 = run(jax.devices()[:1], {"batch": "data"})
    print(f"1 GPU : out rel {rel(o1, ro):.2e}  grad rel {rel(g1, rg):.2e}")
    for b in range(B):
        print(f"   row {b} ({S // DOC_LENS[b % len(DOC_LENS)] + (S % DOC_LENS[b % len(DOC_LENS)] > 0)} docs): out rel "
              f"{rel(o1[b], ro[b]):.2e}")
    on, gn = run(jax.devices(), {"batch": "data"})
    print(f"{n} GPUs: out rel {rel(on, ro):.2e}  grad rel {rel(gn, rg):.2e}  vs 1 GPU: out {rel(on, o1):.2e}")
    assert rel(o1, ro) < 1e-2 and rel(g1, rg) < 2e-2 and rel(on, ro) < 1e-2 and rel(gn, rg) < 2e-2
    print("Packed attention DP checks passed")


if __name__ == "__main__":
    main()
