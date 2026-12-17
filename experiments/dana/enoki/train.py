# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Enoki on FineWeb with the scaling-game arms in Levanter's optimizer code: the M3 check against the PyTorch study.

Reproduces one PyTorch run of adana q_study.sh (`one ARM H B KNOB ETA`) step for step:
  - model experiments/dana/enoki/model.py (bf16 autocast numerics, cuDNN attention);
  - data: the study's fineweb-100BT token files and readers (data.py), batch B = 32 x acc, data_seed 1337;
  - schedule cos_inf (warmup T/50 from lr/100, cosine to lr/10), T = 20 N / (2048 B);
  - clipping torch.nn.utils.clip_grad_norm_(0.5) on the accumulated gradient (coef = 0.5 / (norm + 1e-6), at most 1);
  - optimizer levanter.optim.longmom: eu_adana (adana / fda / hs2) or eu_hybrid (hyb / fd / hh), weight decay omega / wd_ts
    with omega 4, wd_ts = T / 10, decaying (launch.sh);
  - the SLQ refresh before the optimizer step on the last microbatch (first slq_batch sequences), at t = 4 then the arm's
    schedule, GN in fp32 without autocast (Adam arms) or TF32 with the fp32 floor (muon arms);
  - evaluation every eval_interval steps and at T: the first 64 batches of the validation reader (reset each time), loss
    = CE + 1e-4 z-loss as PyTorch reports it (pure CE logged too).
Writes history.jsonl, slq_diag.npz and val.jsonl to --out.
"""

import argparse
import dataclasses
import json
import math
import os
import time

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from levanter.optim.longmom import LongMomentumSpec, find_long_state, label_params, long_momentum, replace_long_state
from levanter.optim.slq import GaussNewtonSLQ, SLQConfig, next_refresh_after

from experiments.dana.enoki.data import DataReader, MultiFileDataReader, load_tokens
from experiments.dana.enoki.model import Enoki, EnokiConfig, loss_fn

ADAM_ARMS = {"adana", "fda", "hs2"}
MUON_ARMS = {"hyb", "fd", "hh"}


def cos_inf(step, n_iter, n_warm, div=100.0, final_div=0.1):
    base, final = 1.0 / div, 1.0 / div / final_div
    if step < n_warm:
        return step / n_warm + (1 - step / n_warm) / div
    t = (step - n_warm) / (n_iter - n_warm)
    return final + 0.5 * (1.0 - final) * (1 + math.cos(math.pi * t))


@dataclasses.dataclass
class Example:
    """What GaussNewtonSLQ reads: tokens and loss weights with a `batch` axis."""

    tokens: hax.NamedArray
    loss_weight: hax.NamedArray


jax.tree_util.register_dataclass(Example, data_fields=["tokens", "loss_weight"], meta_fields=[])


def build_spec(args, T, cfg):
    muon = args.arm in MUON_ARMS
    wd_ts = T / 10
    kw = dict(
        family="eu_hybrid" if muon else "eu_adana", peak_lr=args.lr, weight_decay=4.0 / wd_ts, wd_decaying=True,
        wd_ts=wd_ts, clip_mode="global", max_grad_norm=None, tokens_per_step=float(args.batch * cfg.seq_len),
        m_max=args.slq_m, first_refresh=4,
    )
    if muon:  # HybridV3EuclidConfig
        kw.update(eu_beta1=0.8, eu_beta2=0.999, epsilon=1e-8, momentum=0.95, ns_steps=5, ns_eps=1e-7,
                  coefficient_type="simple", ns_bf16=True, va=1.0)
    if args.arm in ("adana", "hyb"):
        kw.update(ratio_mode="measured", s=args.s)
    elif args.arm in ("fda", "fd"):
        kw.update(ratio_mode="measured", s=args.s, delta_const=0.01)
    else:
        kw.update(ratio_mode="hand", tstar=args.tstar_frac * T, kappa=0.75)
    return LongMomentumSpec(**kw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=sorted(ADAM_ARMS | MUON_ARMS))
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--micro", type=int, default=32)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--s", type=float, default=0.125, help="measured arms: the knob")
    p.add_argument("--tstar-frac", type=float, default=0.1, help="hand arms: t* as a fraction of T (the knob)")
    p.add_argument("--iters", type=int, default=None, help="default 20 N / (2048 B)")
    p.add_argument("--stop-after", type=int, default=None, help="stop early (smoke), keeping T and the schedule")
    p.add_argument("--data-dir", required=True, help="fineweb-100BT directory with val.bin, train_*.bin")
    p.add_argument("--n-train-files", type=int, default=4)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=1337)
    p.add_argument("--eval-interval", type=int, default=115)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--slq-batch", type=int, default=32)
    p.add_argument("--slq-m", type=int, default=None)
    p.add_argument("--attn", default="cudnn", choices=("cudnn", "xla"), help="training attention (xla: CPU smoke)")
    args = p.parse_args()
    muon = args.arm in MUON_ARMS
    args.slq_m = args.slq_m or (512 if muon else 128)
    os.makedirs(args.out, exist_ok=True)

    cfg = EnokiConfig(heads=args.heads)
    T = args.iters or int(20 * cfg.n_params() / (2048 * args.batch))
    acc = args.batch // args.micro
    n_warm = T // 50
    spec = build_spec(args, T, cfg)
    print(f"Enoki h{args.heads}: d {cfg.d} L {cfg.layers} N {cfg.n_params() / 1e6:.1f}M; T {T}, B {args.batch} "
          f"({args.micro} x {acc}); arm {args.arm}: {spec}", flush=True)
    json.dump(dict(vars(args), T=T, spec=str(spec)), open(os.path.join(args.out, "config.json"), "w"), indent=1)

    Batch, Pos = hax.Axis("batch", args.micro), hax.Axis("position", cfg.seq_len)
    Acc = hax.Axis("acc", acc)
    model = Enoki.init(cfg, jax.random.PRNGKey(args.seed))
    opt_state = long_momentum(spec, args.lr, 0.0).init(model)

    def micro_loss(m, x, y):
        return loss_fn(m, hax.named(x, (Batch, Pos)), hax.named(y, (Batch, Pos)), attn=args.attn)

    @eqx.filter_jit
    def train_step(m, st, xs, ys, lr):
        def body(gacc, xy):
            (loss, ce), g = eqx.filter_value_and_grad(micro_loss, has_aux=True)(m, xy[0], xy[1])
            return jax.tree.map(lambda a, b: a + b / acc, gacc, g), (loss, ce)

        g0 = jax.tree.map(jnp.zeros_like, eqx.filter(m, eqx.is_inexact_array))
        grads, (losses, ces) = jax.lax.scan(body, g0, (xs, ys))
        gnorm = optax.global_norm(grads)
        coef = jnp.minimum(1.0, 0.5 / (gnorm + 1e-6))
        grads = jax.tree.map(lambda g: g * coef, grads)
        upd, st = long_momentum(spec, lr, 0.0).update(grads, st, m)
        return eqx.apply_updates(m, upd), st, jnp.mean(losses), jnp.mean(ces), gnorm

    @eqx.filter_jit
    def eval_step(m, x, y):
        return micro_loss(m, x, y)

    # data
    files = sorted(os.path.join(args.data_dir, f) for f in os.listdir(args.data_dir) if f.startswith("train_"))
    train = MultiFileDataReader(files[: args.n_train_files], args.micro, cfg.seq_len, seed=args.data_seed)
    val = DataReader(load_tokens(os.path.join(args.data_dir, "val.bin")), args.micro, cfg.seq_len, seed=args.data_seed)

    # SLQ
    slq = None
    if spec.ratio_mode == "measured":
        info = label_params(model, spec.family, clip_mode=spec.clip_mode)
        slq_cfg = SLQConfig(m_max=args.slq_m, slq_batch=args.slq_batch, chunk_seqs=1 if not muon else 4,
                            precision="default" if muon else "highest", fp32_floor=2.0 if muon else 0.0, seed=1234)
        logits_fn = lambda m, ex: m.logits(ex.tokens, attn="xla", dt=jnp.float32)
        slq = GaussNewtonSLQ(slq_cfg, info, logits_fn=logits_fn, Vocab=model.Vocab)
        sched, ratio, max_gap = (((2.0, 128),), 2.0 ** 0.25, 100000) if muon else ((), 2.0, max(50, T // 8))
    diag = []

    def delta(t):
        return spec.delta_const if spec.delta_const > 0 else spec.delta / (spec.delta + t)

    hist = open(os.path.join(args.out, "history.jsonl"), "w")
    vlog = open(os.path.join(args.out, "val.jsonl"), "w")
    stop = min(T, args.stop_after or T)
    t0 = time.time()
    for it in range(0, stop + 1):
        if it % args.eval_interval == 0 or it == T or it == stop:
            val.set_step(0)
            ls, cs = [], []
            for _ in range(args.eval_batches):
                x, y = val.sample_batch()
                l, c = eval_step(model, jnp.asarray(x), jnp.asarray(y))
                ls.append(float(l)); cs.append(float(c))
            rec = dict(step=it, val_loss=float(np.mean(ls)), val_ce=float(np.mean(cs)), time=time.time() - t0)
            vlog.write(json.dumps(rec) + "\n"); vlog.flush()
            print(f"[eval] step {it}: val loss {rec['val_loss']:.4f} (CE {rec['val_ce']:.4f})", flush=True)
        if it == stop:
            break
        xs, ys = zip(*[train.sample_batch() for _ in range(acc)])
        xs, ys = jnp.asarray(np.stack(xs)), jnp.asarray(np.stack(ys))
        long = find_long_state(opt_state)
        if slq is not None and it >= int(long.next_refresh):
            nxt = next_refresh_after(it, sched, ratio, max_gap)
            Dn, Dx = delta(it + 1), delta(nxt + 1)
            ex = Example(hax.named(xs[-1], (Batch, Pos)), hax.ones((Batch, Pos)))
            res = slq.run(model, long, ex, D_check=[Dn, Dx], adana_eps=spec.adana_eps, refresh_index=int(long.n_refresh),
                          n_devices=1)
            new_long = slq.apply(long, res, nxt)
            opt_state = replace_long_state(opt_state, new_long)
            th = np.maximum(res["nodes"], 0.0)
            N = float(np.sum(res["w_count"] * th / (th + Dn)))
            r = min(spec.s * spec.tokens_per_step / max(N, 1e-12), spec.cap)
            row = dict(t=it, N=N, ratio=r, m_used=res["m_used"], gap=res["gap"], aitken=res["corr"],
                       accepted=float(res["accepted"]), lam_max=res["lam_max"], trF=res["trF"], seconds=res["seconds"],
                       Delta=Dn, next=nxt, fp32=float(res["precision"] == "highest"), floor_ratio=res["floor_ratio"],
                       nodes=res["nodes"], w=res["w_count"])
            diag.append(row)
            np.savez(os.path.join(args.out, "slq_diag.npz"), **{k: np.array([d[k] for d in diag]) for k in diag[0]})
            print(f"[slq] t={it}: N={N:.4g} r={r:.4g} m={res['m_used']} gap={res['gap']:.3g} accepted={res['accepted']} "
                  f"{res['precision']} {res['seconds']:.1f}s (next {nxt})", flush=True)
        lr = args.lr * cos_inf(it, T, n_warm)
        model, opt_state, loss, ce, gnorm = train_step(model, opt_state, xs, ys, jnp.float32(lr))
        if (it + 1) % 50 == 0 or it < 10:
            long = find_long_state(opt_state)
            t = it + 1
            D = delta(t)
            if spec.ratio_mode == "hand":
                rr = min(spec.cap, (spec.tstar / t) ** spec.kappa)
            elif bool(long.have_quad):
                th = np.maximum(np.asarray(long.nodes), 0.0)
                Nn = float(np.sum(np.asarray(long.weights) * th / (th + D)))
                rr = min(spec.s * spec.tokens_per_step / max(Nn, 1e-12), spec.cap)
            else:
                rr = 0.0
            rec = dict(step=t, loss=float(loss), ce=float(ce), grad_norm=float(gnorm), lr=lr, ratio=rr, Delta=D,
                       time=time.time() - t0)
            hist.write(json.dumps(rec) + "\n"); hist.flush()
            if (it + 1) % 200 == 0 or it < 10:
                print(f"step {t}: loss {rec['loss']:.4f} lr {lr:.3g} r {rr:.4g} |g| {rec['grad_norm']:.3f} "
                      f"{rec['time']:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
