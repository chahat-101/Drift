"""C2 analysis pipeline: hours-scale detector-rate drift in the 72Q 15-hour series (v3/prereg/c2_prereg.md).

Subcommands (results in v3/results/c2/; a step is skipped if its JSON exists):
  cache     per-run detection-event totals for all 21 samples -> ~/data/google_qec/c2_cache/ (no stats)
  dev       sections 4-5 and 7 on the dev set (samples 00-04); a pipeline test, never a result
  shufdev   sections 4-5 and 7 on the series with sample labels shuffled (fixed shuffle): code-path test
  seconds   section 7 same-device seconds scale (frozen C1 code) on the dev set only
  checks    section 6: false alarm and power (H1, H2) on label-shuffled series data
  confirm   sections 4-5 and 7 on the unshuffled series (step 4). Refuses to run unless this file and the
            C1/loader code it imports are committed and unchanged.

Definitions (prereg sections 3-4):
  y(u,s,j)   per-round rate of unit u = (patch, ancilla) in sample s, configuration j = (basis, rounds):
             C / N with C = interior-layer detection events of the ancilla over all 50,000 shots and
             N = 50,000 * n_int (frozen C1 mapping, interior layers only, runs with n_int < 3 dropped)
  two-way    16 x J table per unit: MS_sample = J * var(sample means, ddof=1);
             MS_inter = residual SS / ((S-1)(J-1));  F = MS_sample / MS_inter;  e = sample mean - grand
  S_hours    mean F over units;  S_trend = mean over units of Spearman(sample index, e)^2
  null       per (patch, configuration) one shuffle of the sample labels, shared by the patch's ancillas
  R_hours    sigma_hours / SE_fp, sigma_hours^2 = mean over units of (MS_sample - MS_inter) / J
  injection  shot-level injection (each non-firing interior detector set to 1 with prob. q) adds
             Binomial(N - C, q) events to the run total: exact in distribution for y, so it is applied
             to the totals. q = delta / (1 - y).

Seed: every random stream is np.random.default_rng([20261210, <step id>, ...]).
Run from ~/drift/v3:  .venv/bin/python -I scripts/c2_analysis.py <cmd> [--part d3|d5]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import stim

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import c1_analysis as C1                                   # frozen C1 code (mapping, seconds scale)

SEED = 20261210
ROOT = Path.home() / "data/google_qec/72q/google_72Q_surface_code_d3_d5_set1"
CACHE = Path.home() / "data/google_qec/c2_cache"
OUT = Path(__file__).resolve().parents[1] / "results/c2"
SHOTS = 50_000
W = 2000
ALPHA = 0.01
DEV = [f"sample_{i:02d}" for i in range(0, 5)]
SERIES = [f"sample_{i:02d}" for i in range(5, 21)]
PATCHES = {3: ["d3_at_q3_5", "d3_at_q5_3", "d3_at_q5_5", "d3_at_q5_7", "d3_at_q7_5"],
           5: ["d5_at_q5_5"]}
RECAL = {"08|09", "12|13", "16|17"}       # assumed recalibration boundaries (prereg section 7)
N_WORKERS = 8
# random-stream step ids
S_BASE_FIXED, S_PERM_MAIN, S_BOOT = 10, 11, 12
S_FA_BASE, S_FA_PERM, S_P1, S_P2, S_P1_PERM, S_P2_PERM = 20, 21, 22, 23, 24, 25
S_SEC_RUN, S_SEC_BOOT = 30, 31


def rng_for(*ids):
    return np.random.default_rng([SEED, *ids])


# ---------------------------------------------------------------- data ----

def configs():
    """Configurations j = (basis, rounds) kept: rounds with >= 3 interior layers, sorted."""
    rounds = sorted(int(p.name[1:]) for p in (ROOT / "sample_00/d3_at_q5_5/X").iterdir())
    return [(b, r) for b in ("X", "Z") for r in rounds if r - 1 >= 3]


def _run_counts(rd):
    """Shot-level interior counts c [50000, A] int16, n_int, ancilla list for one run dir."""
    circ = stim.Circuit.from_file(str(rd / "circuit_ideal.stim"))
    meta = json.loads((rd / "metadata.json").read_text())
    det = stim.read_shot_data_file(path=str(rd / "detection_events.b8"), format="b8",
                                   num_detectors=circ.num_detectors)
    assert det.shape[0] == meta["shots"] == SHOTS
    idx, anc = C1.interior_index(circ, meta)
    return det[:, idx].sum(axis=1, dtype=np.int16), int(idx.shape[0]), anc


def _run_totals(args):
    sample, patch, basis, r = args
    c, n_int, anc = _run_counts(ROOT / sample / patch / basis / f"r{r:02d}")
    return f"{patch}|{basis}|{r}", c.sum(0, dtype=np.int64), n_int, anc


def build_cache(samples):
    """Per sample: npz with total interior events per ancilla for each run. No statistics."""
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(s, p, b, r) for s in samples for d in (3, 5) for p in PATCHES[d] for b, r in configs()]
    todo = [j for j in jobs if not (CACHE / f"{j[0]}.npz").exists()]
    if not todo:
        print("cache complete")
        return
    t0 = time.time()
    per_sample = {}
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for (s, p, b, r), (key, tot, n_int, anc) in zip(todo, ex.map(_run_totals, todo, chunksize=4)):
            per_sample.setdefault(s, {})[key] = (tot, n_int, anc)
    for s, d in per_sample.items():
        arrays = {k: v[0] for k, v in d.items()}
        info = {k: dict(n_int=v[1], anc=[list(a) for a in v[2]]) for k, v in d.items()}
        tmp = CACHE / f"{s}.{os.getpid()}.tmp.npz"
        np.savez(tmp, info=json.dumps(info), **{k.replace("|", "__"): a for k, a in arrays.items()})
        os.replace(tmp, CACHE / f"{s}.npz")
    print(f"cached {len(per_sample)} samples, {len(todo)} runs, {time.time() - t0:.0f}s")


def load_tables(samples, d):
    """Per patch: C [A, S, J] int64 totals, N [J] trials per ancilla-run, ancillas. Sample order as given."""
    cfg = configs()
    out = {}
    for p in PATCHES[d]:
        Cp, anc0, N = [], None, None
        for s in samples:
            z = np.load(CACHE / f"{s}.npz", allow_pickle=False)
            info = json.loads(str(z["info"]))
            row, n_ints = [], []
            for b, r in cfg:
                key = f"{p}|{b}|{r}"
                row.append(z[key.replace("|", "__")])
                n_ints.append(info[key]["n_int"])
                anc = [tuple(a) for a in info[key]["anc"]]
                anc0 = anc0 or anc
                assert anc == anc0, f"ancilla order differs: {s} {key}"
            Cp.append(np.stack(row, axis=1))           # [A, J]
            Nj = SHOTS * np.array(n_ints)
            assert N is None or (Nj == N).all()
            N = Nj
        out[p] = dict(C=np.stack(Cp, axis=1), N=N, anc=anc0)   # C [A, S, J]
    return out


def rates(tables):
    return {p: t["C"] / t["N"][None, None, :] for p, t in tables.items()}


def shuffle_labels(Y, rng):
    """Per (patch, configuration): one shuffle of the sample axis, shared by the patch's ancillas."""
    out = {}
    for p, y in Y.items():
        A, S, J = y.shape
        idx = rng.permuted(np.tile(np.arange(S), (J, 1)), axis=1).T      # [S, J]
        out[p] = np.take_along_axis(y, np.broadcast_to(idx, (A, S, J)), axis=1)
    return out


def shuffle_tables(tables, rng):
    """shuffle_labels on the totals C (so injection can follow)."""
    C = shuffle_labels({p: t["C"] for p, t in tables.items()}, rng)
    return {p: dict(t, C=C[p]) for p, t in tables.items()}


# ----------------------------------------------------------- statistics ----

def two_way(Y):
    """Y [..., S, J] -> MS_sample, MS_inter, F, e [..., S]."""
    S, J = Y.shape[-2:]
    ms = Y.mean(-1)
    cj = Y.mean(-2)
    g = Y.mean((-2, -1))
    e = ms - g[..., None]
    ms_s = J * (e ** 2).sum(-1) / (S - 1)
    resid = Y - ms[..., None] - cj[..., None, :] + g[..., None, None]
    ms_i = (resid ** 2).sum((-2, -1)) / ((S - 1) * (J - 1))
    return ms_s, ms_i, ms_s / ms_i, e


def spearman_index(e):
    """Spearman correlation of e [..., S] with sample index 1..S (ties have probability 0)."""
    S = e.shape[-1]
    re = np.argsort(np.argsort(e, axis=-1), axis=-1)
    d = re - np.arange(S)
    return 1 - 6 * (d ** 2).sum(-1) / (S * (S * S - 1))


def perm_stack(y, n_perm, rng):
    """[n_perm+1, A, S, J]: row 0 observed, rows 1.. permuted (per-configuration sample shuffles)."""
    A, S, J = y.shape
    idx = rng.permuted(np.tile(np.arange(S), (n_perm, J, 1)), axis=2).transpose(0, 2, 1)  # [P, S, J]
    perm = np.take_along_axis(np.broadcast_to(y, (n_perm, A, S, J)),
                              np.broadcast_to(idx[:, None], (n_perm, A, S, J)), axis=2)
    return np.concatenate([y[None], perm])


def perm_p(obs, perms):
    return float((1 + np.sum(perms >= obs)) / (len(perms) + 1))


def se_fp(ycells):
    """SE_fp exactly as frozen C1 (c1_analysis.se_fp): median over (run, ancilla) of sqrt(p(1-p)/2000),
    p = per-round rate of that ancilla in that run. A C2 cell (patch, ancilla, sample, config) is one
    (run, ancilla) pair, so the cells are passed straight to the frozen function."""
    return C1.se_fp([a.ravel() for a in ycells])


def se_fp_unit_pooled(tables):
    """For the record only (not used): median over units (patch, ancilla) of sqrt(p(1-p)/2000), with p the
    unit's rate pooled over all samples and configurations (total events / total trials)."""
    p = np.concatenate([t["C"].sum((1, 2)) / (t["N"].sum() * t["C"].shape[1]) for t in tables.values()])
    return float(np.median(np.sqrt(p * (1 - p) / W)))


def unit_stats(Y, n_perm, rng, cols=None):
    """Per patch observed+permuted unit stats. cols selects configurations (split analyses);
    the same permutations are used for any column subset (they are drawn per configuration)."""
    out = {}
    for p, y in Y.items():
        stack = perm_stack(y, n_perm, rng)
        if cols is not None:
            stack = stack[..., cols]
        ms_s, ms_i, F, e = two_way(stack)
        out[p] = dict(F=F, rho2=spearman_index(e) ** 2, e=e, sig2=(ms_s[0] - ms_i[0]) / stack.shape[-1],
                      y=stack[0])
    return out


def pooled(us, patches=None):
    ps = patches or list(us)
    F = np.concatenate([us[p]["F"] for p in ps], axis=1)          # [P+1, U]
    r2 = np.concatenate([us[p]["rho2"] for p in ps], axis=1)
    Sh, St = F.mean(1), r2.mean(1)
    sig2_u = np.concatenate([us[p]["sig2"] for p in ps])
    se = se_fp([us[p]["y"] for p in ps])
    sig2 = float(sig2_u.mean())
    return dict(n_units=int(F.shape[1]), S_hours=float(Sh[0]), p_hours=perm_p(Sh[0], Sh[1:]),
                null_mean_hours=float(Sh[1:].mean()), S_trend=float(St[0]), p_trend=perm_p(St[0], St[1:]),
                null_mean_trend=float(St[1:].mean()), sigma_hours2=sig2,
                sigma_hours=float(np.sqrt(max(0.0, sig2))), SE_fp=se,
                R_hours=float(np.sqrt(max(0.0, sig2)) / se))


def bootstrap_R(us, n_boot, rng):
    ps = list(us)
    sig2_u = np.concatenate([us[p]["sig2"] for p in ps])
    cells = [row.ravel() for p in ps for row in us[p]["y"]]        # per unit: its [S, J] cells
    U = len(sig2_u)
    Rs = np.empty(n_boot)
    for k in range(n_boot):
        i = rng.integers(0, U, U)
        se = C1.se_fp([cells[j] for j in i])                       # frozen C1 SE_fp on resampled units
        Rs[k] = np.sqrt(max(0.0, sig2_u[i].mean())) / se
    lo, hi = np.percentile(Rs, [2.5, 97.5])
    return float(lo), float(hi)


def decide(t, R_lo):
    h1, h2 = t["p_hours"] < ALPHA, t["p_trend"] < ALPHA
    return dict(H1=bool(h1), H2=bool(h2), H3=bool((h1 or h2) and R_lo > 1))


# --------------------------------------------------------- exploratory ----

def staleness(us, se):
    """D(L) and R(L) for L = 1..S-1 (null mean from the permutations)."""
    e = np.concatenate([us[p]["e"] for p in us], axis=1)          # [P+1, U, S]
    S = e.shape[-1]
    out = []
    for L in range(1, S):
        d2 = ((e[..., :-L] - e[..., L:]) ** 2).mean((-2, -1))     # [P+1]
        D = float(d2[0] - d2[1:].mean())
        out.append(dict(L=L, D_obs=float(d2[0]), D_null=float(d2[1:].mean()), D=D,
                        R=float(np.sqrt(max(0.0, D)) / (np.sqrt(2) * se))))
    return out


def recal_steps(us, names):
    """Mean squared adjacent differences of e at the assumed recalibration boundaries vs the others."""
    bnd = [f"{names[i][-2:]}|{names[i + 1][-2:]}" for i in range(len(names) - 1)]
    at = [i for i, b in enumerate(bnd) if b in RECAL]
    if not at:
        return dict(applicable=False, reason="no assumed recalibration boundary in these samples")
    other = [i for i in range(len(bnd)) if i not in at]
    e = np.concatenate([us[p]["e"] for p in us], axis=1)          # [P+1, U, S]
    sq = (e[..., 1:] - e[..., :-1]) ** 2                           # [P+1, U, S-1]
    m_at, m_ot = sq[..., at].mean((-2, -1)), sq[..., other].mean((-2, -1))
    ratio = m_at / m_ot
    return dict(applicable=True, boundaries_at=[bnd[i] for i in at], n_other=len(other),
                msd_at=float(m_at[0]), msd_other=float(m_ot[0]), ratio=float(ratio[0]),
                ratio_null_mean=float(ratio[1:].mean()), p_ratio=perm_p(ratio[0], ratio[1:]))


def shared_agreement(us, tables):
    """Correlation over samples of e between d3_at_q5_5 and d5_at_q5_5 on the same ancilla qubits."""
    a, b = "d3_at_q5_5", "d5_at_q5_5"
    if a not in us or b not in us:
        return None
    ia = {q: i for i, q in enumerate(tables[a]["anc"])}
    ib = {q: i for i, q in enumerate(tables[b]["anc"])}
    shared = sorted(set(ia) & set(ib))
    ea = us[a]["e"][:, [ia[q] for q in shared]]                  # [P+1, K, S]
    eb = us[b]["e"][:, [ib[q] for q in shared]]
    za = (ea - ea.mean(-1, keepdims=True)) / ea.std(-1, keepdims=True)
    zb = (eb - eb.mean(-1, keepdims=True)) / eb.std(-1, keepdims=True)
    r = (za * zb).mean(-1).mean(-1)                                # mean Pearson r over shared ancillas
    return dict(shared_ancillas=[list(q) for q in shared], mean_r=float(r[0]),
                null_mean_r=float(r[1:].mean()), p_mean_r=perm_p(r[0], r[1:]))


def analyse(Y, tables, names, n_perm, n_boot, step, d):
    """Sections 4-5 and 7 (except the seconds-scale part) for one distance."""
    t0 = time.time()
    cfg = configs()
    rng = rng_for(S_PERM_MAIN, step, d)
    perms = {p: perm_stack(y, n_perm, rng) for p, y in Y.items()}   # drawn once, reused for splits

    def stats_for(cols=None, patches=None):
        us = {}
        for p in (patches or Y):
            st = perms[p] if cols is None else perms[p][..., cols]
            ms_s, ms_i, F, e = two_way(st)
            us[p] = dict(F=F, rho2=spearman_index(e) ** 2, e=e, sig2=(ms_s[0] - ms_i[0]) / st.shape[-1],
                         y=st[0])
        return us

    us = stats_for()
    main = pooled(us)
    lo, hi = bootstrap_R(us, n_boot, rng_for(S_BOOT, step, d))
    main.update(R_hours_ci95=[lo, hi], decision=decide(main, lo))
    expl = dict(staleness=staleness(us, main["SE_fp"]), recal=recal_steps(us, names),
                per_patch={p: pooled({p: us[p]}) for p in us},
                shared_agreement=None)   # filled in by analyse_both (needs both q5_5 patches)
    splits = {}
    for b in ("X", "Z"):
        cols = [k for k, (bb, _) in enumerate(cfg) if bb == b]
        splits[f"basis={b}"] = pooled(stats_for(cols))
    for r in sorted({r for _, r in cfg}):
        cols = [k for k, (_, rr) in enumerate(cfg) if rr == r]
        splits[f"rounds={r}"] = pooled(stats_for(cols))
    expl["splits"] = splits
    return dict(distance=d, samples=names, n_samples=len(names), J=len(cfg), configs=cfg,
                patches=list(Y), n_perm=n_perm, n_boot=n_boot, **main, exploratory=expl,
                seconds=time.time() - t0)


def analyse_both(tables_by_d, names, n_perm, n_boot, step, shuffle_rng_step=None):
    """tables -> (optionally label-shuffled with a fixed stream) -> analyse; d=5 also gets the d3
    centre patch for the shared-qubit agreement."""
    res = {}
    for d, tables in tables_by_d.items():
        if shuffle_rng_step is not None:
            tables = shuffle_tables(tables, rng_for(shuffle_rng_step, d))
        res[d] = analyse(rates(tables), tables, names, n_perm, n_boot, step, d)
    # shared-qubit agreement needs both patches: recompute on the combined dict
    t3, t5 = tables_by_d[3], tables_by_d[5]
    if shuffle_rng_step is not None:
        t3, t5 = shuffle_tables(t3, rng_for(shuffle_rng_step, 3)), shuffle_tables(t5, rng_for(shuffle_rng_step, 5))
    pair = {"d3_at_q5_5": t3["d3_at_q5_5"], "d5_at_q5_5": t5["d5_at_q5_5"]}
    us = unit_stats(rates(pair), n_perm, rng_for(S_PERM_MAIN, step, 35))
    res[5]["exploratory"]["shared_agreement"] = shared_agreement(us, pair)
    return res


# ------------------------------------------------------------- checks ----

def inject_totals(tables, cells, delta_fn, rng):
    """Add Binomial(N - C, q) events, q = delta / (1 - y), to the chosen (patch, ancilla, sample) cells
    in every configuration. delta_fn(sample position) -> per-round rate increase."""
    out = {p: dict(t, C=t["C"].copy()) for p, t in tables.items()}
    for p, a, s in cells:
        t = out[p]
        N = t["N"]
        Cc = t["C"][a, s]
        q = delta_fn(s) / (1 - Cc / N)
        t["C"][a, s] = Cc + rng.binomial(N - Cc, q)
    return out


def checks(d, repeats=50, n_perm=200):
    """Section 6 on label-shuffled series data. The unshuffled series is shuffled before any statistic."""
    t0 = time.time()
    raw = load_tables(SERIES, d)        # unshuffled: used only as input to shuffle_tables below
    base = shuffle_tables(raw, rng_for(S_BASE_FIXED, d))           # fixed base shuffle (power checks)
    se = se_fp(list(rates(base).values()))                          # frozen C1 SE_fp; shuffle-invariant
    se_pooled = se_fp_unit_pooled(base)                             # logged for the record, not used
    print(f"  d={d}: SE_fp (C1, median over (run, ancilla)) = {se:.6f}; "
          f"median over units of pooled rate = {se_pooled:.6f}", flush=True)
    units = [(p, a) for p in PATCHES[d] for a in range(base[p]["C"].shape[0])]
    k = int(round(0.25 * len(units)))
    S = len(SERIES)
    res = dict(distance=d, n_units=len(units), units_injected=k, SE_fp=se,
               SE_fp_definition="frozen C1 se_fp: median over (run, ancilla) cells",
               SE_fp_unit_pooled_for_record=se_pooled, repeats=repeats, n_perm=n_perm,
               false_alarm=[], power_H1=[], power_H2=[])
    for rep in range(repeats):
        # false alarm: a new base shuffle each repeat
        fa_base = shuffle_tables(raw, rng_for(S_FA_BASE, d, rep))
        t = pooled(unit_stats(rates(fa_base), n_perm, rng_for(S_FA_PERM, d, rep)))
        res["false_alarm"].append(dict(rep=rep, S_hours=t["S_hours"], p_hours=t["p_hours"],
                                       S_trend=t["S_trend"], p_trend=t["p_trend"]))
        # power H1: 25% of units, 8 random samples, +2 SE_fp per round in every run of those samples
        r1 = rng_for(S_P1, d, rep)
        pick = r1.choice(len(units), k, replace=False)
        samp = set(r1.choice(S, 8, replace=False).tolist())
        cells = [(units[i][0], units[i][1], s) for i in pick for s in sorted(samp)]
        inj = inject_totals(base, cells, lambda s: 2 * se, r1)
        t = pooled(unit_stats(rates(inj), n_perm, rng_for(S_P1_PERM, d, rep)))
        res["power_H1"].append(dict(rep=rep, S_hours=t["S_hours"], p_hours=t["p_hours"],
                                    S_trend=t["S_trend"], p_trend=t["p_trend"]))
        # power H2: 25% of units, linear ramp 0 .. 3.25 SE_fp over the 16 sample positions
        r2 = rng_for(S_P2, d, rep)
        pick = r2.choice(len(units), k, replace=False)
        cells = [(units[i][0], units[i][1], s) for i in pick for s in range(S)]
        inj = inject_totals(base, cells, lambda s: 3.25 * se * s / (S - 1), r2)
        t = pooled(unit_stats(rates(inj), n_perm, rng_for(S_P2_PERM, d, rep)))
        res["power_H2"].append(dict(rep=rep, S_hours=t["S_hours"], p_hours=t["p_hours"],
                                    S_trend=t["S_trend"], p_trend=t["p_trend"]))
        if rep % 10 == 9:
            print(f"  d={d}: {rep + 1}/{repeats} repeats, {time.time() - t0:.0f}s", flush=True)
    fa_h = sum(r["p_hours"] >= ALPHA for r in res["false_alarm"])
    fa_t = sum(r["p_trend"] >= ALPHA for r in res["false_alarm"])
    p1 = sum(r["p_hours"] < ALPHA for r in res["power_H1"])
    p2 = sum(r["p_trend"] < ALPHA for r in res["power_H2"])
    med = lambda key, f: float(np.median([r[f] for r in res[key]]))
    res["summary"] = dict(false_alarm_hours_ok=fa_h, false_alarm_trend_ok=fa_t,
                          false_alarm_pass=fa_h >= 45 and fa_t >= 45,
                          power_H1_hits=p1, power_H1_pass=p1 >= 40, power_H2_hits=p2, power_H2_pass=p2 >= 40,
                          median_S_hours_null=med("false_alarm", "S_hours"),
                          median_S_trend_null=med("false_alarm", "S_trend"),
                          median_S_hours_H1=med("power_H1", "S_hours"),
                          median_S_trend_H2=med("power_H2", "S_trend"))
    res["seconds"] = time.time() - t0
    return res


# --------------------------------------------- seconds scale (frozen C1 code) ----

def _seconds_run(args):
    sample, patch, basis, r, idx = args
    c, n_int, _ = _run_counts(ROOT / sample / patch / basis / f"r{r:02d}")
    st = C1.run_stats(c, n_int, 1000, rng_for(S_SEC_RUN, int(sample[-2:]), idx))
    return st, c.mean(0) / n_int


def seconds_scale(samples, d):
    """Section 7: C1's half-block S_fluct, S_trend, R (1,000 permutations, 2,000 bootstraps) per distance."""
    t0 = time.time()
    jobs = [(s, p, b, r) for s in samples for p in PATCHES[d] for b, r in configs()]
    jobs = [(*j, i) for i, j in enumerate(jobs)]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        out = list(ex.map(_seconds_run, jobs, chunksize=2))
    stats = [o[0] for o in out]
    rts = [o[1] for o in out]
    t = C1.group_tests(stats)
    R = C1.drift_ratio(stats, rts)
    lo, hi = C1.bootstrap_R(stats, rts, 2000, rng_for(S_SEC_BOOT, d))
    R.update(R_ci95=[lo, hi])
    return dict(distance=d, samples=samples, n_runs=len(jobs), **t, **R, seconds=time.time() - t0)


# ---------------------------------------------------------------- CLI ----

def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1))
    print(f"wrote {OUT / name}")


def done(name):
    if (OUT / name).exists():
        print(f"skip: {OUT / name} exists")
        return True
    return False


def parts(arg):
    return [3, 5] if arg == "all" else [int(arg[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "dev", "shufdev", "seconds", "checks", "confirm"])
    ap.add_argument("--part", default="all", choices=["all", "d3", "d5"])
    ap.add_argument("--samples", default="all", choices=["all", "dev", "series"], help="cache only")
    a = ap.parse_args()
    if a.cmd == "cache":
        build_cache({"all": DEV + SERIES, "dev": DEV, "series": SERIES}[a.samples])
    elif a.cmd == "dev":
        if not done("dev_main.json"):
            tabs = {d: load_tables(DEV, d) for d in (3, 5)}
            res = analyse_both(tabs, DEV, 1000, 2000, step=0)
            save("dev_main.json", {f"d{d}": r for d, r in res.items()})
    elif a.cmd == "shufdev":
        if not done("shuffled_series_main.json"):
            tabs = {d: load_tables(SERIES, d) for d in (3, 5)}
            res = analyse_both(tabs, SERIES, 1000, 2000, step=1, shuffle_rng_step=S_BASE_FIXED)
            save("shuffled_series_main.json", {f"d{d}": r for d, r in res.items()})
    elif a.cmd == "seconds":
        for d in parts(a.part):
            if not done(f"dev_seconds_d{d}.json"):
                save(f"dev_seconds_d{d}.json", seconds_scale(DEV, d))
    elif a.cmd == "checks":
        for d in parts(a.part):
            if not done(f"check_d{d}.json"):
                save(f"check_d{d}.json", checks(d))
    elif a.cmd == "confirm":
        here = Path(__file__).resolve()
        files = [here, here.parent / "c1_analysis.py", here.parent / "google_qec.py"]
        dirty = subprocess.run(["git", "status", "--porcelain", *map(str, files)], capture_output=True,
                               text=True, cwd=here.parent).stdout.strip()
        if dirty:
            sys.exit(f"refusing: uncommitted changes in the pipeline code (freeze it first):\n{dirty}")
        if not done("confirm_main.json"):
            tabs = {d: load_tables(SERIES, d) for d in (3, 5)}
            res = analyse_both(tabs, SERIES, 1000, 2000, step=2)
            save("confirm_main.json", {f"d{d}": r for d, r in res.items()})
        for d in parts(a.part):
            if not done(f"confirm_seconds_d{d}.json"):
                save(f"confirm_seconds_d{d}.json", seconds_scale(SERIES, d))


if __name__ == "__main__":
    main()
