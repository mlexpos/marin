# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reference trajectories of PyTorch hybrid-v3 (the muon-class arms hyb / fd / hh of q_study.sh) on fixed gradients.

    PYTHONPATH=$ADANA/src python dump_torch_hybrid.py out.npz

Flags as q_study.sh: --opt hybrid-v3 --v3_rho_fixed 1 --hyb_msign_lr lr --hyb_va 1 --hyb_plain adamw --v3_kernel slq
--v3_mom hidden --v3_split global, decaying weight decay. The quadrature (nodes, Gauss weights, per-tensor block weights) is
installed before step 4 together with rho = rho_fixed, as a refresh at t = 4 would. lm_head has 10048 rows so that PyTorch's
hidden-matrix rule (size(0) < 10000) leaves it on the AdamW side, as in Enoki.
"""

import sys

import numpy as np
import torch

from optim.hybrid_v3 import HybridV3
from optim.muon import zeropower_via_newtonschulz5

T = 30
PEAK = 3e-3
B_SEQ, T_EFF = 96, 2048
SHAPES = {
    "transformer.h.0.attn.c_attn.weight": (96, 32),
    "transformer.h.0.attn.c_proj.weight": (32, 32),
    "transformer.h.0.ln_1.weight": (32,),
    "lm_head.weight": (10048, 2),  # rows decide PyTorch's hidden rule; width kept small (elementwise role)
}
DECAY = {"transformer.h.0.attn.c_attn.weight", "transformer.h.0.attn.c_proj.weight", "lm_head.weight"}
CASES = {
    "hyb": dict(s=0.125),
    "fd": dict(s=0.125, delta_const=0.01),
    "hh": dict(rsched_tstar=5.0, rsched_kappa=0.75),
}


def lr_schedule(t):
    warm = 5
    if t <= warm:
        return PEAK * t / warm
    return PEAK * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (t - warm) / (T - warm))))


def main(out):
    rng = np.random.default_rng(1)
    init = {k: rng.normal(size=s).astype(np.float32) * 0.1 for k, s in SHAPES.items()}
    grads = {k: (rng.normal(size=(T,) + s) * np.exp(-0.05 * np.arange(T)).reshape((T,) + (1,) * len(s))).astype(np.float32)
             for k, s in SHAPES.items()}
    K = 24
    nodes = np.exp(rng.uniform(np.log(1e-2), np.log(1e3), size=K))
    names = list(SHAPES)
    wT = rng.uniform(1.0, 3e4, size=(K, len(names)))
    w = wT.sum(axis=1)
    wd_ts = T / 10
    omega = 4.0
    result = dict(lrs=np.array([lr_schedule(t) for t in range(1, T + 1)]), nodes=nodes, w=w, wT=wT, peak=PEAK,
                  tokens_per_step=float(B_SEQ * T_EFF), weight_decay=omega / wd_ts, wd_ts=wd_ts, T=T,
                  names=np.array(names))
    # the Newton-Schulz map alone, in fp32, on a tall and a wide matrix (the trajectories run it in bf16 as the study did)
    for nm, shp in (("tall", (96, 32)), ("wide", (32, 96))):
        x = rng.normal(size=shp).astype(np.float32)
        result[f"ns/{nm}/in"] = x
        result[f"ns/{nm}/out"] = zeropower_via_newtonschulz5(torch.tensor(x), steps=5).numpy()
    for k in SHAPES:
        result[f"init/{k}"] = init[k]
        result[f"grads/{k}"] = grads[k]
    for case, kw in CASES.items():
        params = {k: torch.nn.Parameter(torch.tensor(v)) for k, v in init.items()}
        dec = [k for k in names if k in DECAY]
        nod = [k for k in names if k not in DECAY]
        groups = [dict(params=[params[k] for k in dec], param_names=dec, weight_decay=omega / wd_ts),
                  dict(params=[params[k] for k in nod], param_names=nod, weight_decay=0.0)]
        opt = HybridV3(groups, kernel="slq", mom="hidden", split="global", rho_fixed=1.0, lr=PEAK, msign_lr=PEAK,
                       va=1.0, plain="adamw", epsilon=1e-8, wd_decaying=True, wd_ts=wd_ts, teff=str(T_EFF),
                       batch_seqs=B_SEQ, slq_batch=32, first_refresh=4, **kw)
        assert [opt.pnames[i] for i in range(len(names)) if opt.hid[i]] == names[:2], opt.hid
        col = {n: i for i, n in enumerate(opt.pnames)}
        traj = {k: [] for k in SHAPES}
        ratios = []
        for t in range(1, T + 1):
            if t == 4:
                opt.q = dict(nodes=nodes.copy(), w=w.copy(), wT=wT[:, [names.index(n) for n in opt.pnames]].copy(),
                             trF=float(nodes @ w), lam_max=float(nodes.max()))
                opt.rho = opt.rho_fixed
            for g in opt.param_groups:
                g["lr"] = lr_schedule(t)
            for k, p in params.items():
                p.grad = torch.tensor(grads[k][t - 1])
            opt.step()
            ratios.append(float(opt.ratio[col[names[0]]]))
            for k, p in params.items():
                traj[k].append(p.detach().numpy().copy())
        for k in SHAPES:
            result[f"{case}/{k}"] = np.stack(traj[k])
        result[f"{case}/ratio"] = np.array(ratios)
        print(case, "ratio", np.round(ratios[:8], 5), "...", round(ratios[-1], 5))
    np.savez(out, **result)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "torch_hybrid.npz")
