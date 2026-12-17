# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Weights, a batch, the loss (CE + z-loss) and its gradient from PyTorch Enoki (adana src/models/enoki.py), fp32 on CPU.

    PYTHONPATH=$ADANA/src python dump_torch_model.py out.npz [heads]

check_model.py loads the weights into experiments/dana/enoki/model.py and compares.
"""

import sys
import types
from types import SimpleNamespace

import numpy as np
import torch

_tk = types.ModuleType("tiktoken")  # models.base builds a tokenizer for generation only
_tk.get_encoding = lambda name: None
sys.modules.setdefault("tiktoken", _tk)
from models.enoki import Enoki  # noqa: E402


def config(heads, seq, vocab):
    d = 64 * heads
    return SimpleNamespace(
        n_embd=d, n_head=heads, n_layer=max(1, 3 * heads // 4), qkv_dim=64, mlp_hidden_dim=4 * d, multiple_of=256,
        bias=False, dropout=0.0, sequence_length=seq, vocab_size=vocab, init_scheme="ScaledGPT", init_std=0.02,
        moe=False, parallel_block=False, residual_stream_scalar=1.0, z_loss_coeff=1e-4, hoyer_loss_coeff=0.0,
        weight_tying=False, no_qknorm=False, activation_checkpointing=False, checkpoint_every_n=1, liger_loss=False,
        elementwise_attn_output_gate=False, normalization_layer_type="layernorm", rmsnorm_eps=1e-5,
    )


def main(out, heads=2):
    torch.manual_seed(0)
    seq, vocab, B = 64, 512, 3
    cfg = config(heads, seq, vocab)
    model = Enoki(cfg).float()
    x = torch.randint(0, vocab, (B, seq))
    y = torch.randint(0, vocab, (B, seq))
    outp = model(x, targets=y, get_logits=True)
    loss = outp["loss"]
    loss.backward()
    res = dict(x=x.numpy(), y=y.numpy(), loss=float(loss), z_loss=float(outp["aux_losses"]["z_loss"]),
               heads=heads, seq=seq, vocab=vocab, layers=cfg.n_layer)
    for n, p in model.named_parameters():
        res[f"w/{n}"] = p.detach().numpy()
        res[f"g/{n}"] = p.grad.numpy()
    np.savez(out, **res)
    print("loss", float(loss), "params", [n for n, _ in model.named_parameters()])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "torch_enoki.npz", int(sys.argv[2]) if len(sys.argv) > 2 else 2)
