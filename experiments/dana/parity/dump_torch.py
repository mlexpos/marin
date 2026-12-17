# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reference trajectories of PyTorch adana-slq (adana repo, branch sg-clean-hybrid) on fixed gradient sequences.

Run in an environment with torch and the adana sources on PYTHONPATH (src/), e.g.
    PYTHONPATH=$ADANA/src python dump_torch.py out.npz
check_jax.py replays the same gradients through levanter.optim.longmom and compares.

Cases: measured ratio from a fixed quadrature installed before step 4 (as a refresh at t = 4 would), constant Delta 0.01
(fixed-Delta arm), and the hand schedule (hs2). Every case uses decaying weight decay omega/wd_ts on Linear weights and a
schedule (warmup + cosine) on the rate, as the study runs do. Gradients are given (clipping is the training loop's job).
"""

import sys

import numpy as np
import torch

from optim.adana_slq import ADanaSLQ

T = 30
PEAK = 3e-3
B_SEQ, T_EFF = 96, 2048
SHAPES = {  # torch layout (out, in); names follow Enoki so that grouping matches the study
    "transformer.h.0.attn.c_attn.weight": (96, 32),
    "transformer.h.0.attn.c_proj.weight": (32, 32),
    "transformer.h.0.ln_1.weight": (32,),
    "lm_head.weight": (64, 32),
}
DECAY = {"transformer.h.0.attn.c_attn.weight", "transformer.h.0.attn.c_proj.weight", "lm_head.weight"}
CASES = {
    "measured": dict(s=0.125),
    "fixed_delta": dict(s=0.125, delta_const=0.01),
    "hand": dict(rsched_tstar=5.0, rsched_kappa=0.75),
}


def lr_schedule(t):  # t = 1..T
    warm = 5
    if t <= warm:
        return PEAK * t / warm
    return PEAK * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (t - warm) / (T - warm))))


def main(out):
    ADanaSLQ._get_compiled_fn = lambda self, ndim: self._update_slq  # no torch.compile (CPU reference)
    rng = np.random.default_rng(0)
    init = {k: rng.normal(size=s).astype(np.float32) * 0.1 for k, s in SHAPES.items()}
    grads = {k: (rng.normal(size=(T,) + s) * np.exp(-0.05 * np.arange(T)).reshape((T,) + (1,) * len(s))).astype(np.float32)
             for k, s in SHAPES.items()}
    # the quadrature installed at t = 4 (nodes in units of 1/gamma as PyTorch stores them)
    K = 24
    nodes = np.exp(rng.uniform(np.log(1e-2), np.log(1e3), size=K)).astype(np.float64)
    w = rng.uniform(1.0, 1e5, size=K)
    wd_ts = T / 10
    omega = 4.0
    result = dict(lrs=np.array([lr_schedule(t) for t in range(1, T + 1)]), nodes=nodes, w=w, peak=PEAK,
                  tokens_per_step=float(B_SEQ * T_EFF), weight_decay=omega / wd_ts, wd_ts=wd_ts, T=T)
    for k in SHAPES:
        result[f"init/{k}"] = init[k]
        result[f"grads/{k}"] = grads[k]
    for case, kw in CASES.items():
        params = {k: torch.nn.Parameter(torch.tensor(v)) for k, v in init.items()}
        dec = [k for k in SHAPES if k in DECAY]
        nod = [k for k in SHAPES if k not in DECAY]
        groups = [dict(params=[params[k] for k in dec], param_names=dec, weight_decay=omega / wd_ts),
                  dict(params=[params[k] for k in nod], param_names=nod, weight_decay=0.0)]
        opt = ADanaSLQ(groups, lr=PEAK, delta=8.0, epsilon=1e-8, wd_decaying=True, wd_ts=wd_ts, teff=str(T_EFF),
                       batch_seqs=B_SEQ, slq_batch=32, first_refresh=4, **kw)
        traj = {k: [] for k in SHAPES}
        ratios = []
        for t in range(1, T + 1):
            if t == 4:
                L = len(opt.bnames)
                opt.q = dict(nodes=nodes.copy(), w=w.copy(), wT=np.tile(w[:, None] / L, (1, L)), trF=float(nodes @ w),
                             lam_max=float(nodes.max()))
            for g in opt.param_groups:
                g["lr"] = lr_schedule(t)
            for k, p in params.items():
                p.grad = torch.tensor(grads[k][t - 1])
            opt.step()
            ratios.append(float(np.max(opt.ratio)))
            for k, p in params.items():
                traj[k].append(p.detach().numpy().copy())
        for k in SHAPES:
            result[f"{case}/{k}"] = np.stack(traj[k])
        result[f"{case}/ratio"] = np.array(ratios)
        print(case, "ratio", np.round(ratios[:8], 5), "...", round(ratios[-1], 5))
    np.savez(out, **result)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "torch_adana.npz")
