# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare a Levanter Enoki run (train.py output) with the PyTorch study run it reproduces.

    python compare.py LEVANTER_OUT PYTORCH_HISTORY.csv PYTORCH_SLQ_DIAG.npz OUT_PREFIX

Prints validation loss at matching steps, the measured ratio r_t and the count N at the refreshes, and writes a two-panel
figure OUT_PREFIX.png (validation loss; r_t) plus OUT_PREFIX.csv.
"""

import json
import sys

import numpy as np


def main(lev, hist, diag, out):
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lv = [json.loads(line) for line in open(f"{lev}/val.jsonl")]
    lh = [json.loads(line) for line in open(f"{lev}/history.jsonl")]
    rows = list(csv.DictReader(open(hist)))
    tv = {int(float(r["_step"])): float(r["val/loss"]) for r in rows if r.get("val/loss") not in (None, "", "NaN")}
    tr = {int(float(r["_step"])): float(r["slq/ratio_global"]) for r in rows
          if r.get("slq/ratio_global") not in (None, "", "NaN")}
    print(f"{'step':>6} {'val torch':>10} {'val levanter':>13} {'diff':>8}")
    table = []
    for rec in lv:
        s = rec["step"]
        if s in tv:
            table.append((s, tv[s], rec["val_loss"]))
            print(f"{s:6d} {tv[s]:10.4f} {rec['val_loss']:13.4f} {rec['val_loss'] - tv[s]:+8.4f}")
    with open(f"{out}.csv", "w") as f:
        f.write("step,val_torch,val_levanter\n")
        for s, a, b in table:
            f.write(f"{s},{a},{b}\n")
    zt = np.load(diag, allow_pickle=True)
    zl = np.load(f"{lev}/slq_diag.npz")
    print(f"\n{'t':>6} {'N torch':>11} {'N levanter':>11} {'m t/l':>9} {'gap t/l':>15}")
    nt = {int(t): (n, m, g) for t, n, m, g in zip(zt["t"], zt["N"], zt["m_used"], zt["gap"])}
    for t, n, m, g in zip(zl["t"], zl["N"], zl["m_used"], zl["gap"]):
        if int(t) in nt:
            a = nt[int(t)]
            print(f"{int(t):6d} {a[0]:11.4g} {n:11.4g} {int(a[1]):4d}/{int(m):<4d} {a[2]:+7.3f}/{g:+7.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot([s for s, _, _ in table], [a for _, a, _ in table], label="PyTorch (study)")
    ax[0].plot([s for s, _, _ in table], [b for _, _, b in table], "--", label="Levanter port")
    ax[0].set_xlabel("step"); ax[0].set_ylabel("validation loss (CE + z-loss)"); ax[0].legend()
    lo = min(min(a, b) for _, a, b in table)
    ax[0].set_ylim(lo - 0.05, lo + 1.0)
    ax[1].plot(sorted(tr), [tr[s] for s in sorted(tr)], label="PyTorch (study)")
    ax[1].plot([r["step"] for r in lh], [r["ratio"] for r in lh], "--", label="Levanter port")
    ax[1].set_xscale("log"); ax[1].set_xlabel("step"); ax[1].set_ylabel("ratio r_t"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(f"{out}.png", dpi=150)
    print(f"\nwrote {out}.png, {out}.csv")


if __name__ == "__main__":
    main(*sys.argv[1:5])
