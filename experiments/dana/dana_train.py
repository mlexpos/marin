# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Delphi recipe with the optimizer replaced by a long-momentum (DANA family) arm.

Everything except the optimizer is delphi_train.build_config (model, data, schedule, batch, trainer). Arms:

  adamh   AdamH (the Delphi baseline)                     muonh   MuonH
  adana   AdamH + long momentum, measured ratio (A1)      hyb     MuonH + long momentum, measured ratio (M1)
  fda     A1 with the window frozen at Delta = 0.01 (A2)  fd      M1 with Delta = 0.01 (M2)
  hs2     AdamH + long momentum, r = min(1,(t*/t)^k) (A3) hh      MuonH + long momentum, hand ratio (M3)

Measured arms: r_t = min(1, s B L / N(Delta_t)), N from an SLQ refresh of the step-preconditioned Gauss-Newton matrix on the
first --slq-batch sequences of the step's batch, run before the step at t = 4, then x2 (Adam arms; max gap max(50, T/8)) or
x2 until 128 then x2^(1/4) (muon arms). The refresh runs inside Trainer.train_step (patched below), so data loading,
evaluation and checkpointing are train_lm's; the quadrature and the refresh schedule live in the optimizer state and survive
a resume.
"""

import argparse
import dataclasses
import logging
import math
import os
import sys

import jax
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import delphi_train as delphi  # noqa: E402

import equinox as eqx  # noqa: E402
import levanter.tracker  # noqa: E402
from levanter.layers.attention import AttentionBackend  # noqa: E402
from levanter.main import train_lm  # noqa: E402
from levanter.optim.longmom import (  # noqa: E402
    AdamHDanaConfig,
    MuonHDanaConfig,
    find_long_state,
    gamma_table,
    label_params,
    replace_long_state,
)
from levanter.optim.muonh import MuonHConfig  # noqa: E402
from levanter.optim.slq import GaussNewtonSLQ, SLQConfig, next_refresh_after  # noqa: E402
from levanter.trainer import Trainer  # noqa: E402

logger = logging.getLogger("dana_train")

ADAM_ARMS = {"adana": "measured", "fda": "measured", "hs2": "hand"}
MUON_ARMS = {"hyb": "measured", "fd": "measured", "hh": "hand"}
ALL_ARMS = ["adamh", "muonh", *ADAM_ARMS, *MUON_ARMS]


def build_optimizer(args, base):
    """base: Delphi's AdamHConfig for this size (lr, adam_lr, beta2, eps, schedule)."""
    spec = delphi.MODELS[args.slug]
    steps = args.steps or spec.num_train_steps
    B, L = args.batch_size or spec.batch_size, delphi.SEQUENCE_LENGTH
    sched = dict(lr_schedule=base.lr_schedule, warmup=base.warmup, decay=base.decay, min_lr_ratio=base.min_lr_ratio,
                 rewarmup=base.rewarmup)
    adam_lr = args.adam_lr if args.adam_lr is not None else base.adam_lr
    if args.arm == "adamh":
        return dataclasses.replace(base, learning_rate=args.lr or base.learning_rate, adam_lr=adam_lr)
    muon = args.arm == "muonh" or args.arm in MUON_ARMS
    # MuonH rate: Marin's MuonH IsoFLOP ladder rule 0.0025 sqrt(B/8) (no horizon term) unless --lr is given
    lr = args.lr or (0.0025 * math.sqrt(B / 8) if muon else base.learning_rate)
    common = dict(learning_rate=lr, adam_lr=adam_lr, beta1=base.beta1, beta2=base.beta2, epsilon=base.epsilon,
                  max_grad_norm=base.max_grad_norm, **sched)
    if args.arm == "muonh":
        return MuonHConfig(**common)
    knobs = dict(
        ratio_mode=ADAM_ARMS.get(args.arm) or MUON_ARMS.get(args.arm),
        s=args.s,
        tokens_per_step=float(B * L),
        tstar=args.tstar,
        kappa=args.kappa,
        delta_const=0.01 if args.arm in ("fda", "fd") else 0.0,
        m_max=args.slq_m,
    )
    if muon:
        assert args.base_beta1 is None, "--base-beta1 applies to the Adam class only"
        return MuonHDanaConfig(**common, **knobs)
    return AdamHDanaConfig(**common, **knobs, base_beta1=args.base_beta1)



def _stack_rows(rows):
    """Stack refresh rows into arrays; a key missing from older rows (e.g. gamma before it was logged) is filled with NaN."""
    out = {}
    for k in dict.fromkeys(k for d in rows for k in d):
        vals = [d.get(k) for d in rows]
        tmpl = next(np.asarray(v) for v in vals if v is not None)
        vals = [np.asarray(v) if v is not None else np.full(tmpl.shape, np.nan) for v in vals]
        if any(v.shape != tmpl.shape for v in vals):  # ragged (e.g. a different matrix count): keep the latest shape only
            vals = [v if v.shape == tmpl.shape else np.full(tmpl.shape, np.nan) for v in vals]
        out[k] = np.stack(vals)
    return out

class Refresher:
    """Runs the SLQ refresh before a training step when the optimizer state says it is due."""

    def __init__(self, args, model_config, opt_config, num_steps):
        self.args = args
        self.opt = opt_config
        self.family = "muonh" if isinstance(opt_config, MuonHDanaConfig) else "adamh"
        self.vanilla_config = dataclasses.replace(model_config, attn_backend=AttentionBackend.VANILLA)
        if self.family == "muonh":
            self.sched, self.ratio, self.max_gap = ((2.0, 128),), 2.0 ** 0.25, 100000
        else:
            self.sched, self.ratio, self.max_gap = (), 2.0, max(50, num_steps // 8)
        self.slq_cfg = SLQConfig(m_max=args.slq_m, slq_batch=args.slq_batch, precision=args.slq_precision,
                                 fp32_floor=args.slq_fp32_floor)
        self.slq = None
        self.treedef = None
        self.diag = []
        self.diag_path = os.path.join(args.out_root, args.run_id_resolved, "slq_diag.npz")
        if os.path.exists(self.diag_path):  # a resumed run keeps the refreshes it already logged
            try:
                z = np.load(self.diag_path)
                keys = [k for k in z.files if k not in ("gamma_names", "peak_lr")]
                self.diag = [{k: z[k][i] for k in keys} for i in range(len(z["t"]))]
                if "gamma_names" in z.files:
                    self._g_names = [str(x) for x in z["gamma_names"]]
                logger.info("loaded %d earlier SLQ refreshes from %s", len(self.diag), self.diag_path)
            except Exception as e:
                logger.warning("could not read %s (%r); it will be overwritten", self.diag_path, e)
                self.diag = []

    def active(self):
        return getattr(self.opt, "ratio_mode", None) == "measured"

    def delta(self, t):
        return self.opt.delta_const if self.opt.delta_const > 0 else self.opt.delta / (self.opt.delta + t)

    def vanilla(self, model):
        if self.treedef is None:
            skel = eqx.filter_eval_shape(self.vanilla_config.build, model.Vocab, key=jax.random.PRNGKey(0))
            self.treedef = jax.tree.structure(skel)
        return jax.tree.unflatten(self.treedef, jax.tree.leaves(model))

    def maybe(self, trainer, state, batch):
        if not self.active():
            return state
        long = find_long_state(state.opt_state)
        t = int(state.step)
        if t < int(long.next_refresh):
            return state
        if self.slq is None:
            info = label_params(self.vanilla(state.model), self.family)  # labels must share the twin's treedef
            self.slq = GaussNewtonSLQ(self.slq_cfg, info, Vocab=state.model.Vocab,
                                      parameter_mapping=trainer.parameter_axis_mapping,
                                      compute_mapping=trainer.compute_axis_mapping)
        nxt = next_refresh_after(t, self.sched, self.ratio, self.max_gap)
        D_now, D_next = self.delta(t + 1), self.delta(nxt + 1)
        res = self.slq.run(self.vanilla(state.model), long, batch, D_check=[D_now, D_next], adana_eps=self.opt.adana_eps,
                           refresh_index=int(long.n_refresh), n_devices=jax.device_count())
        new_long = self.slq.apply(long, res, nxt)
        th = np.maximum(res["nodes"], 0.0)
        N_now = float(np.sum(res["w_count"] * th / (th + D_now)))
        S = self.opt.s * self.opt.tokens_per_step
        row = dict(t=t, N=N_now, ratio=min(S / max(N_now, 1e-12), self.opt.cap), m_used=res["m_used"], gap=res["gap"],
                   aitken=res["corr"], accepted=float(res["accepted"]), lam_max=res["lam_max"], trF=res["trF"],
                   seconds=res["seconds"], n_seqs=res["n_seqs"], Delta=D_now, next=nxt,
                   fp32=float(res["precision"] == "highest"), floor_ratio=res["floor_ratio"])
        levanter.tracker.log({f"slq/{k}": v for k, v in row.items()}, step=t)
        logger.info("SLQ refresh t=%d: N=%.4g r=%.4g m=%d gap=%.3g aitken=%.3f accepted=%s %s %.1fs (next %d)", t, N_now,
                    row["ratio"], res["m_used"], res["gap"], res["corr"], res["accepted"], res["precision"],
                    res["seconds"], nxt)
        # per-matrix gamma = eta_peak ||W||/||u|| used by this refresh's operator, and ||W|| (so ||u|| = eta_peak ||W||/gamma).
        # The gamma tree has the training model's structure (not the vanilla-attention twin's). Diagnostics never stop a run.
        try:
            n_prev = len(getattr(self, "_g_names", []))
            try:
                g_names, g_val, g_wn = gamma_table(label_params(state.model, self.family), state.model, long.gamma)
            except Exception as e:
                logger.warning("gamma_table failed at t=%d: %r", t, e)
                g_names, g_val, g_wn = getattr(self, "_g_names", []), np.full(n_prev, np.nan), np.full(n_prev, np.nan)
            self._g_names = g_names
            if jax.process_index() == 0:
                self.diag = [d for d in self.diag if int(d["t"]) < t]  # a refresh repeated after a resume replaces the old row
                self.diag.append(dict(row, nodes=res["nodes"], w=res["w_count"], gamma=g_val, wnorm=g_wn))
                os.makedirs(os.path.dirname(self.diag_path), exist_ok=True)
                np.savez(self.diag_path, gamma_names=np.array(g_names),
                         peak_lr=np.float64(getattr(self.opt, "learning_rate", np.nan)), **_stack_rows(self.diag))
        except Exception as e:
            logger.warning("writing %s failed at t=%d: %r", self.diag_path, t, e)
        return dataclasses.replace(state, opt_state=replace_long_state(state.opt_state, new_long))


def install(refresher: Refresher):
    orig = Trainer.train_step

    def train_step(self, state, *batch, **kw):
        state = refresher.maybe(self, state, batch[0])
        return orig(self, state, *batch, **kw)

    Trainer.train_step = train_step


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=ALL_ARMS)
    p.add_argument("--slug", default="3e18", choices=sorted(delphi.MODELS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-id", default=None)
    p.add_argument("--manifest", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--ckpt-root", default=None, help="checkpoint root (default: out-root)")
    p.add_argument("--steps", type=int, default=None, help="override num_train_steps (smoke only; changes the schedule)")
    p.add_argument("--per-device", type=int, default=None)
    p.add_argument("--steps-per-eval", type=int, default=1000)
    p.add_argument("--max-eval-batches", type=int, default=None)
    p.add_argument("--ckpt-minutes", type=float, default=10.0)
    p.add_argument("--wandb-entity", default="ep-rmt-ml-opt")
    p.add_argument("--wandb-project", default="delphi_dev")
    p.add_argument("--wandb-mode", default="offline")
    p.add_argument("--attn-backend", choices=("jax_flash", "nvte"), default="nvte")
    # run shape, schedule, checkpoints and WSD branches (as in delphi_train)
    p.add_argument("--batch-size", type=int, default=None, help="sequences per step; default = the spec's")
    p.add_argument("--epsilon", type=float, default=None)
    p.add_argument("--beta2", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--decay-steps", type=int, default=None)
    p.add_argument("--keep-every", type=int, default=None, help="permanent checkpoint every N steps")
    p.add_argument("--keep-until", type=int, default=None)
    p.add_argument("--initialize-from", default=None, help="trainer checkpoint to branch from (WSD decay branch)")
    p.add_argument("--wandb-group", default=None)
    p.add_argument("--tags", nargs="*", default=[])
    p.add_argument("--no-grad-ckpt", action="store_true")
    # optimizer
    p.add_argument("--lr", type=float, default=None, help="peak rate (default: Delphi's AdamH rate; MuonH 0.0025 sqrt(B/8))")
    p.add_argument("--adam-lr", type=float, default=None)
    p.add_argument("--s", type=float, default=0.125, help="measured arms: budget fraction s")
    p.add_argument("--tstar", type=float, default=1.0, help="hand arms: t* in steps")
    p.add_argument("--kappa", type=float, default=0.75)
    p.add_argument("--base-beta1", type=float, default=None,
                   help="Adam-class long-term matrices: base momentum (default beta1; 0 = raw-gradient base, adana-P0)")
    p.add_argument("--slq-batch", type=int, default=32, help="SLQ sequences, total over all devices")
    # class defaults as in the PyTorch study (q_study.sh): Adam arms m 128 in fp32; muon arms m 512 in TF32 with the
    # fp32 floor at 2
    p.add_argument("--slq-m", type=int, default=None, help="Lanczos steps (default: 128 Adam arms, 512 muon arms)")
    p.add_argument("--slq-precision", default=None, choices=("highest", "high", "default"),
                   help="default: highest (fp32) for Adam arms, default (TF32) for muon arms")
    p.add_argument("--slq-fp32-floor", type=float, default=None, help="default: 0 Adam arms, 2 muon arms")
    args = p.parse_args()
    args.run_id_resolved = args.run_id or f"dana-{args.arm}-{args.slug}-seed{args.seed}"
    args.run_id = args.run_id_resolved
    muon_arm = args.arm in MUON_ARMS
    if args.slq_m is None:
        args.slq_m = 512 if muon_arm else 128
    if args.slq_precision is None:
        args.slq_precision = "default" if muon_arm else "highest"
    if args.slq_fp32_floor is None:
        args.slq_fp32_floor = 2.0 if muon_arm else 0.0

    config = delphi.build_config(args)
    opt = build_optimizer(args, config.optimizer)
    config = dataclasses.replace(config, optimizer=opt)
    config.trainer.tracker.tags.append(f"arm={args.arm}")
    steps = config.trainer.num_train_steps
    refresher = Refresher(args, config.model, opt, steps)
    if refresher.active():
        install(refresher)
    logger.info("arm %s optimizer %s", args.arm, opt)

    if args.attn_backend == "nvte":
        from transformer_engine.jax.sharding import MeshResource, global_shard_guard  # noqa: PLC0415

        # TE's custom partitioner must know that the batch is sharded over the data axis (multi-GPU); an empty
        # MeshResource only works on one device
        with global_shard_guard(MeshResource(dp_resource="data" if jax.device_count() > 1 else None)):
            train_lm.main(config)
    else:
        train_lm.main(config)


if __name__ == "__main__":
    main()
