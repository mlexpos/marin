# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the optional packed NVTE correctness checks on one GPU."""

import jax
import jax.numpy as jnp
from levanter.layers.attention import _packed_nvte
from transformer_engine.jax.sharding import MeshResource, global_shard_guard


def check_attention():
    shape = (2, 4096, 12, 128)
    q, k, v = [jax.random.normal(jax.random.key(i), shape, dtype=jnp.bfloat16) for i in range(3)]
    ids = jnp.stack([jnp.arange(4096) // 731, jnp.arange(4096) // 1234])
    scale = 128**-0.5

    @jax.jit
    def attend(query, key, value):
        return _packed_nvte(query, key, value, ids, ids, scale, True)

    output = attend(q, k, v)
    changed = attend(q, k.at[:, :731].set(2), v.at[:, :731].set(3))
    assert jnp.array_equal(output[0, 731:], changed[0, 731:])
    assert jnp.array_equal(output[1, 1234:], changed[1, 1234:])
    future = attend(q, k, v.at[:, 300:].set(3))
    assert jnp.array_equal(output[:, :300], future[:, :300])

    grad = jax.jit(jax.grad(lambda x: attend(q, k, x)[0, 731:1462].astype(float).sum()))(v)
    assert jnp.all(grad[0, :731] == 0) and jnp.all(grad[0, 1462:] == 0)
    assert jnp.all(grad[1] == 0) and jnp.any(grad[0, 731:1462] != 0)

    # Check both row tails. Duplicating terminal offsets can silently zero the last document.
    for batch, pos, start in [
        (0, 731, 731),
        (0, 1107, 731),
        (1, 4095, 3702),
        (1, 0, 0),
        (1, 1234, 1234),
        (0, 4095, 3655),
    ]:
        scores = (q[batch, pos].astype(float) * k[batch, start : pos + 1].astype(float)).sum(-1) * scale
        expected = (jax.nn.softmax(scores, axis=0)[..., None] * v[batch, start : pos + 1].astype(float)).sum(0)
        # BF16 fused outputs round at roughly 0.4% relative precision.
        assert jnp.linalg.norm(output[batch, pos] - expected) < 0.01 * jnp.linalg.norm(expected)


if __name__ == "__main__":
    with global_shard_guard(MeshResource()):
        check_attention()
    print("Packed attention checks passed")
