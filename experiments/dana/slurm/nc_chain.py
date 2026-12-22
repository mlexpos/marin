"""Auto-centred adanap (projected ADana-SLQ) sweep chain for the Delphi game v2 (near-Chinchilla, T/T_chin 0.5/1/2).

Grid coordinates per (model, B): u = log2 s, v = log2 m (m = lr multiplier; matrices get gamma0 = 3e-4 m, other tensors Delphi's
adam_lr x m). A grid is the 3x3 block centre x 2^{-1,0,1} in both coordinates; one extension round adds up to EXT_SLOTS cells
per batch past an edge optimum.

Commands (all read finished runs under --runs/<model>/ : any prefix, name *-nc-<model>-adanap-s<S>-m<M>-B<B>-k<0p5|1|2>):
  centre --target d768      fit optima of every smaller model, predict the target's centre per batch, write slots_<target>_grid.json
  extend --target d768      read the target's grid, write slots_<target>_ext.json (cells past edge optima; empty slots = skip)
  record                    write the current optima + fit to fit_<stamp>.json (no slots)
  slot --target d768 --kind grid --B 64 --idx 3     print "S M" for a slot, or "skip"

Protocol (v2 note sec:protocol):
  optimum per (model, B, horizon): best cell, refined by a quadratic fit in (u, v) on the cells within one step of it when that
    fit is convex and its minimum stays within one step; a coordinate whose best cell is on the sampled edge is flagged and its
    optimum recorded as a bound half a step past the edge (excluded from that coordinate's power law).
  fit: u* = a_u + b_u log2(N/N0) + c_u log2(B/64), same for v*, on the T = T_chin optima (k1) of all bracketed cells; ridge
    (Gaussian) prior on the exponents from the Enoki adana-slq fit (eta ~ N^-0.35 B^-0.62, s ~ N^-0.31 B^+0.43), sd 0.15 (N) and
    0.25 (B); optimum noise 0.35 octave. Prediction clamped to within 2 octaves of the prior-only transfer from the largest
    finished model; if a coordinate has no bracketed optimum the prior-only transfer is used.
"""
import argparse, glob, json, math, os, re, time

import numpy as np

SHAPES = {"d512": (512, 6), "d640": (640, 7), "d768": (768, 8), "d896": (896, 10), "d1024": (1024, 11), "d1280": (1280, 13)}
BATCHES = {"d512": [32, 64, 96], "d768": [32, 64, 96], "d1024": [32, 64, 128]}
N0 = 16 * 6 * 512 ** 2
PRIOR = {"u": (-0.31, 0.43), "v": (-0.35, -0.62)}   # (N exponent, B exponent) for log2 s and log2 m
PRIOR_SD_N, PRIOR_SD_B, NOISE = 0.15, 0.25, 0.35
EXT_SLOTS = 3
KS = ("k1", "k2", "k0p5")
NAME = re.compile(r"^[a-z]+-nc-(d\d+)-adanap-s([0-9.e-]+)-m([0-9.e-]+)-B(\d+)-(k0p5|k1|k2)$")


def nparams(model):
    d, L = SHAPES[model]
    return 16 * L * d * d


def fmt(x):
    return f"{x:.3g}"


def final_loss(rd):
    f = os.path.join(rd, "eval_metrics.jsonl")
    if not (os.path.exists(f) and os.path.exists(os.path.join(rd, "FINISHED"))):
        return None
    rows = {}
    for line in open(f):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "eval/paloma/macro_loss" in d:
            rows[int(d["step"])] = d["eval/paloma/macro_loss"]
    return rows[max(rows)] if rows else None


def load(runs):
    """{(model, B, k): {(u, v): loss}} from finished adanap runs (duplicates: lowest loss)."""
    out = {}
    for rd in glob.glob(os.path.join(runs, "*", "*-nc-*-adanap-*")):
        m = NAME.match(os.path.basename(rd))
        if not m or not os.path.isdir(rd):
            continue
        loss = final_loss(rd)
        if loss is None or not math.isfinite(loss):
            continue
        model, s, mm, B, k = m.group(1), float(m.group(2)), float(m.group(3)), int(m.group(4)), m.group(5)
        key, uv = (model, B, k), (round(math.log2(s), 3), round(math.log2(mm), 3))
        cell = out.setdefault(key, {})
        cell[uv] = min(loss, cell.get(uv, 9e9))
    return out


def optimum(cells):
    """(u*, v*, edge_u, edge_v, best_loss) from {(u, v): loss}. edge_* in {None, -1, +1}."""
    (ub, vb), lb = min(cells.items(), key=lambda kv: kv[1])
    us, vs = [u for u, _ in cells], [v for _, v in cells]
    eu = +1 if not any(u > ub + 0.25 for u in us) else (-1 if not any(u < ub - 0.25 for u in us) else None)
    ev = +1 if not any(v > vb + 0.25 for v in vs) else (-1 if not any(v < vb - 0.25 for v in vs) else None)
    u_, v_ = ub, vb
    near = [(u, v, l) for (u, v), l in cells.items() if abs(u - ub) <= 1.3 and abs(v - vb) <= 1.3]
    if len(near) >= 6 and eu is None and ev is None:
        A = np.array([[1, u - ub, v - vb, (u - ub) ** 2, (v - vb) ** 2, (u - ub) * (v - vb)] for u, v, _ in near])
        y = np.array([l for _, _, l in near])
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
        if np.all(np.linalg.eigvalsh(H) > 1e-6):
            du, dv = np.linalg.solve(H, -c[1:3])
            if abs(du) <= 1 and abs(dv) <= 1:
                u_, v_ = ub + du, vb + dv
    if eu is not None:
        u_ = ub + 0.5 * eu
    if ev is not None:
        v_ = vb + 0.5 * ev
    return float(u_), float(v_), eu, ev, float(lb)


def fit(opt, k="k1"):
    """Ridge fit of u*, v* on (log2 N/N0, log2 B/64) over bracketed optima at horizon k. Returns {coord: (a, b, c, n)}."""
    res = {}
    for ci, coord in enumerate(("u", "v")):
        rows = [(math.log2(nparams(mo) / N0), math.log2(B / 64), o[ci]) for (mo, B, kk), o in opt.items()
                if kk == k and o[2 + ci] is None]
        bN, bB = PRIOR[coord]
        # unknowns (a, b, c); prior on b, c; flat a (tiny ridge)
        X = [[1.0, x, z] for x, z, _ in rows]
        y = [t for _, _, t in rows]
        W = [1 / NOISE ** 2] * len(rows)
        X += [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
        y += [bN, bB, 0.0]
        W += [1 / PRIOR_SD_N ** 2, 1 / PRIOR_SD_B ** 2, 1e-6]
        X, y, W = np.array(X), np.array(y), np.array(W)
        theta = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * y))
        res[coord] = (float(theta[0]), float(theta[1]), float(theta[2]), len(rows))
    return res


def prior_transfer(opt, target, B, k="k1"):
    """Prior-only centre: optimum of the largest finished model at the nearest batch, moved by the prior exponents."""
    done = [(nparams(mo), mo, BB) for (mo, BB, kk) in opt if kk == k and nparams(mo) < nparams(target)]
    if not done:
        raise SystemExit("no finished smaller model")
    Nmax = max(n for n, _, _ in done)
    mo, BB = min(((mo, BB) for n, mo, BB in done if n == Nmax), key=lambda t: abs(math.log2(t[1] / B)))
    u, v = opt[(mo, BB, k)][:2]
    dN, dB = math.log2(nparams(target) / nparams(mo)), math.log2(B / BB)
    return u + PRIOR["u"][0] * dN + PRIOR["u"][1] * dB, v + PRIOR["v"][0] * dN + PRIOR["v"][1] * dB, mo, BB


def all_optima(data):
    return {key: optimum(cells) for key, cells in data.items() if len(cells) >= 3}


def cmd_centre(a):
    data = load(a.runs)
    opt = all_optima(data)
    F = fit(opt)
    out = {"target": a.target, "made": time.strftime("%Y-%m-%d %H:%M"), "fit": F, "batches": {}}
    for B in BATCHES[a.target]:
        pu, pv, src_mo, src_B = prior_transfer(opt, a.target, B)
        x, z = math.log2(nparams(a.target) / N0), math.log2(B / 64)
        cu = F["u"][0] + F["u"][1] * x + F["u"][2] * z if F["u"][3] >= 1 else pu
        cv = F["v"][0] + F["v"][1] * x + F["v"][2] * z if F["v"][3] >= 1 else pv
        cu, cv = min(max(cu, pu - 2), pu + 2), min(max(cv, pv - 2), pv + 2)
        sc, mc = float(fmt(2 ** cu)), float(fmt(2 ** cv))
        slots = [{"s": float(fmt(sc * 2 ** i)), "m": float(fmt(mc * 2 ** j))} for i in (0, -1, 1) for j in (0, -1, 1)]
        out["batches"][str(B)] = {"centre": {"s": sc, "m": mc}, "prior": {"s": 2 ** pu, "m": 2 ** pv, "from": f"{src_mo} B{src_B}"},
                                  "slots": slots}
    out["optima"] = {f"{mo}|{B}|{k}": o for (mo, B, k), o in sorted(opt.items())}
    path = os.path.join(a.data, f"slots_{a.target}_grid.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({B: v["centre"] for B, v in out["batches"].items()}), "->", path)


def cmd_extend(a):
    data = load(a.runs)
    out = {"target": a.target, "made": time.strftime("%Y-%m-%d %H:%M"), "batches": {}}
    for B in BATCHES[a.target]:
        new = []
        for k in KS:
            cells = data.get((a.target, B, k), {})
            if len(cells) < 3:
                continue
            u_, v_, eu, ev, _ = optimum(cells)
            (ub, vb), _ = min(cells.items(), key=lambda kv: kv[1])
            cand = []
            if eu is not None and ev is not None:
                cand = [(ub + eu, vb), (ub, vb + ev), (ub + eu, vb + ev)]
            elif eu is not None:
                cand = [(ub + eu, vb + d) for d in (0, -1, 1)]
            elif ev is not None:
                cand = [(ub + d, vb + ev) for d in (0, -1, 1)]
            for c in cand:
                seen = list(cells) + new
                if not any(abs(c[0] - x) < 0.1 and abs(c[1] - y) < 0.1 for x, y in seen) and len(new) < EXT_SLOTS:
                    new.append(c)
        out["batches"][str(B)] = {"slots": [{"s": float(fmt(2 ** u)), "m": float(fmt(2 ** v))} for u, v in new]}
    path = os.path.join(a.data, f"slots_{a.target}_ext.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out["batches"]), "->", path)


def cmd_record(a):
    data = load(a.runs)
    opt = all_optima(data)
    out = {"made": time.strftime("%Y-%m-%d %H:%M"), "fit": {k: fit(opt, k) for k in KS},
           "optima": {f"{mo}|{B}|{k}": o for (mo, B, k), o in sorted(opt.items())}}
    path = os.path.join(a.data, f"fit_{time.strftime('%Y%m%d_%H%M')}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out["fit"]["k1"]), "->", path)


def cmd_slot(a):
    path = os.path.join(a.data, f"slots_{a.target}_{a.kind}.json")
    try:
        slots = json.load(open(path))["batches"][str(a.B)]["slots"]
    except (OSError, KeyError, ValueError):
        print("skip"); return
    if a.idx >= len(slots):
        print("skip"); return
    print(fmt(slots[a.idx]["s"]), fmt(slots[a.idx]["m"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["centre", "extend", "record", "slot"])
    p.add_argument("--runs", default="/project/rrg-epaq/shared/delphi_env/runs/nc")
    p.add_argument("--data", default="/project/rrg-epaq/shared/delphi_env/chain")
    p.add_argument("--target")
    p.add_argument("--kind", default="grid")
    p.add_argument("--B", type=int)
    p.add_argument("--idx", type=int)
    a = p.parse_args()
    os.makedirs(a.data, exist_ok=True)
    {"centre": cmd_centre, "extend": cmd_extend, "record": cmd_record, "slot": cmd_slot}[a.cmd](a)
