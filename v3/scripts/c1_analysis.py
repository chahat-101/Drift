"""C1 analysis pipeline: fast within-run detector-rate drift in the 105Q data (v3/prereg/c1_prereg.md).

Subcommands (results go to v3/results/c1/; a step is skipped if its JSON exists):
  dev      sections 3-5 and 7 on the dev set (patch d3_at_q6_7), 1,000 permutations
  checks   section 6: power + false-alarm checks (d=3 dev set; d=5 30 runs shuffled inside blocks)
  confirm  sections 3-5 and 7 on the confirmatory set. Refuses to run unless this file is
           committed and unchanged (prereg section 9 step 4). Not run yet.

Definitions (prereg section 3-4):
  c(a, s)   detection events of ancilla a in the interior detector layers of shot s
            (first and last layers excluded); n_int = rounds - 1 interior layers
  halves    each 5,000-shot block split into shots 0-2499 / 2500-4999
  z(r,a,b)  Welch z of mean c, second half minus first half (ddof=1 variances)
  S_fluct   mean z^2 over (r, a, b);  S_trend = mean over (r, a) of (sum_b z / sqrt(10))^2
  null      shuffle shot order inside each block == choose a random 2,500-shot subset as the
            "second half"; implemented as 0/1 masks times the count matrix (exact, fast)
  R         sigma_drift / (sqrt(2) * SE_fp), bootstrap CI over runs

Seed: every random stream is np.random.default_rng([20261208, <step id>, ...]).
Run from ~/drift/v3:  .venv/bin/python -I scripts/c1_analysis.py dev|checks [--part d3|d5|d3shuf]
(OPENBLAS_NUM_THREADS=1 is as fast as 8 threads here; run parts as parallel processes.)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import stim

SEED = 20261208
ROOT = Path.home() / "data/google_qec/google_105Q_surface_code_d3_d5_d7"
CACHE = Path.home() / "data/google_qec/c1_cache"
OUT = Path(__file__).resolve().parents[1] / "results/c1"
DEV_PATCH = "d3_at_q6_7"
NB, BS, HALF = 10, 5000, 2500
W = 2000
CYCLE_S = 1.1e-6        # paper's QEC cycle time; device time per run ~ shots * rounds * CYCLE_S
ALPHA = 0.01
# step ids for random streams
S_MAIN, S_BOOT, S_PICK5, S_POWER, S_NULL, S_DEVSHUF = 1, 2, 3, 4, 5, 6


def rng_for(*ids):
    return np.random.default_rng([SEED, *ids])


# ---------------------------------------------------------------- data ----

def interior_index(circuit, meta):
    """Detector indices [n_int, A] of interior layers, ancillas in metadata order."""
    anc = [tuple(x) for x in meta["meas_qubit_coords"]]
    col = {a: i for i, a in enumerate(anc)}
    coords = circuit.get_detector_coordinates()
    ts = sorted({v[2] for v in coords.values()})
    interior = ts[1:-1]
    idx = np.full((len(interior), len(anc)), -1)
    row = {t: i for i, t in enumerate(interior)}
    for k, v in coords.items():
        if v[2] in row:
            a = (v[0], v[1])
            assert len(v) == 6 and (v[3], v[4]) == a and v[5] == v[2] - 1, (k, v)
            assert idx[row[v[2]], col[a]] == -1
            idx[row[v[2]], col[a]] = k
    assert (idx >= 0).all(), "an interior layer is missing an ancilla"
    return idx, anc


def load_counts(rel):
    """(c [50000, A] int16, tot [50000] int32 all-detector events per shot, info dict). Cached."""
    f = CACHE / (rel.replace("/", "__") + ".npz")
    if f.exists():
        z = np.load(f, allow_pickle=False)
        return z["c"], z["tot"], json.loads(str(z["info"]))
    rd = ROOT / rel
    circ = stim.Circuit.from_file(str(rd / "circuit_ideal.stim"))
    meta = json.loads((rd / "metadata.json").read_text())
    det = stim.read_shot_data_file(path=str(rd / "detection_events.b8"), format="b8",
                                   num_detectors=circ.num_detectors)
    assert det.shape[0] == meta["shots"] == NB * BS
    idx, anc = interior_index(circ, meta)
    c = det[:, idx].sum(axis=1, dtype=np.int16)
    tot = det.sum(axis=1, dtype=np.int32)
    info = dict(rel=rel, d=meta["distance"], basis=meta["basis"], rounds=meta["rounds"],
                n_int=int(idx.shape[0]), n_anc=len(anc))
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")   # atomic: parallel jobs share the cache
    np.savez(tmp, c=c, tot=tot, info=json.dumps(info))
    os.replace(tmp, f)
    return c, tot, info


def all_runs():
    return sorted(str(p.parent.relative_to(ROOT)) for p in ROOT.rglob("metadata.json"))


def n_interior(rel):
    return int(rel.rsplit("/r", 1)[1]) - 1


def run_set(name):
    """dev | conf_d3 | conf_d5 | all_d5 (each with runs of < 3 interior layers dropped)."""
    runs = [r for r in all_runs() if n_interior(r) >= 3]
    if name == "dev":
        return [r for r in runs if r.startswith(DEV_PATCH + "/")]
    if name == "conf_d3":
        return [r for r in runs if r.startswith("d3_") and not r.startswith(DEV_PATCH + "/")]
    if name in ("conf_d5", "all_d5"):
        return [r for r in runs if r.startswith("d5_")]
    raise ValueError(name)


def shuffle_in_blocks(c, rng):
    """Same random shot permutation for all ancillas, independently inside each block."""
    cb = c.reshape(NB, BS, -1)
    perm = rng.permuted(np.tile(np.arange(BS), (NB, 1)), axis=1)
    return np.take_along_axis(cb, perm[:, :, None], axis=1).reshape(c.shape)


# ----------------------------------------------------------- statistics ----

def half_masks(rng, n_perm):
    """[n_perm, BS] float64 0/1 masks, each with HALF ones: a random 'second half'."""
    base = np.zeros((n_perm, BS))
    base[:, :HALF] = 1.0
    return rng.permuted(base, axis=1)


def run_stats(c, n_int, n_perm, rng):
    """Per-run sums for observed (row 0) and n_perm permutations (rows 1..).

    Returns dict of arrays [n_perm+1]: fl = sum_ab z^2, tr = sum_a (sum_b z)^2 / NB,
    d2 = sum_ab dp^2 (dp = per-round rate change), plus z_obs [NB, A], dp_obs [NB, A].
    """
    cb = c.reshape(NB, BS, -1).astype(np.float64)
    A = cb.shape[2]
    zsum = np.zeros((n_perm + 1, A))
    fl = np.zeros(n_perm + 1)
    d2 = np.zeros(n_perm + 1)
    z_obs = np.zeros((NB, A))
    dp_obs = np.zeros((NB, A))
    obs_mask = np.zeros((1, BS))
    obs_mask[0, HALF:] = 1.0
    for b in range(NB):
        x = cb[b]
        m = np.vstack([obs_mask, half_masks(rng, n_perm)]) if n_perm else obs_mask
        s2, q2 = m @ x, m @ (x * x)
        s1, q1 = x.sum(0) - s2, (x * x).sum(0) - q2
        m1, m2 = s1 / HALF, s2 / HALF
        v1 = (q1 - s1 * s1 / HALF) / (HALF - 1)
        v2 = (q2 - s2 * s2 / HALF) / (HALF - 1)
        se = np.sqrt((v1 + v2) / HALF)
        if not (se > 0).all():
            raise FloatingPointError("zero variance in a half-block")
        z = (m2 - m1) / se
        dp = (m2 - m1) / n_int
        zsum += z
        fl += (z * z).sum(1)
        d2 += (dp * dp).sum(1)
        z_obs[b], dp_obs[b] = z[0], dp[0]
    return dict(fl=fl, tr=(zsum * zsum).sum(1) / NB, d2=d2, z_obs=z_obs, dp_obs=dp_obs, A=A)


def perm_p(obs, perms):
    return float((1 + np.sum(perms >= obs)) / (len(perms) + 1))


def group_tests(stats):
    """S_fluct, S_trend with permutation p over a list of run_stats outputs."""
    nu = sum(s["A"] * NB for s in stats)
    na = sum(s["A"] for s in stats)
    fl = sum(s["fl"] for s in stats) / nu
    tr = sum(s["tr"] for s in stats) / na
    return dict(S_fluct=float(fl[0]), p_fluct=perm_p(fl[0], fl[1:]),
                S_trend=float(tr[0]), p_trend=perm_p(tr[0], tr[1:]),
                null_mean_fluct=float(fl[1:].mean()), null_mean_trend=float(tr[1:].mean()))


def se_fp(rates):
    p = np.concatenate(rates)
    return float(np.median(np.sqrt(p * (1 - p) / W)))


def drift_ratio(stats, rates):
    """R point estimate from per-run observed and permutation-mean dp^2."""
    nu = sum(s["A"] * NB for s in stats)
    obs = sum(s["d2"][0] for s in stats) / nu
    noise = sum(s["d2"][1:].mean() for s in stats) / nu
    sig2 = obs - noise
    se = se_fp(rates)
    sig = np.sqrt(max(0.0, sig2))
    return dict(sigma_drift2=float(sig2), sigma_drift=float(sig), SE_fp=se,
                R=float(sig / (np.sqrt(2) * se)), mean_dp2_obs=float(obs), mean_dp2_null=float(noise))


def bootstrap_R(stats, rates, n_boot, rng):
    """95% percentile CI of R, resampling runs (with their permutation means and rates)."""
    per_obs = np.array([s["d2"][0] / (s["A"] * NB) for s in stats])
    per_null = np.array([s["d2"][1:].mean() / (s["A"] * NB) for s in stats])
    units = np.array([s["A"] * NB for s in stats], float)
    n = len(stats)
    Rs = np.empty(n_boot)
    for k in range(n_boot):
        i = rng.integers(0, n, n)
        sig2 = np.sum((per_obs[i] - per_null[i]) * units[i]) / units[i].sum()
        se = se_fp([rates[j] for j in i])
        Rs[k] = np.sqrt(max(0.0, sig2)) / (np.sqrt(2) * se)
    lo, hi = np.percentile(Rs, [2.5, 97.5])
    return float(lo), float(hi)


def decide(t, R_lo):
    h1, h2 = t["p_fluct"] < ALPHA, t["p_trend"] < ALPHA
    return dict(H1=bool(h1), H2=bool(h2), H3=bool((h1 or h2) and R_lo > 1))


# --------------------------------------------------------- exploratory ----

def bursts(tot, rounds):
    """500-shot windows inside blocks flagged if mean > block mean + 6 * block SD / sqrt(500)."""
    t = tot.reshape(NB, NB, 500).astype(np.float64)
    bm = t.reshape(NB, -1).mean(1)
    bsd = t.reshape(NB, -1).std(1, ddof=1)
    wm = t.mean(2)
    flag = wm > bm[:, None] + 6 * bsd[:, None] / np.sqrt(500)
    return [(int(b), int(w)) for b, w in zip(*np.nonzero(flag))], NB * BS * rounds * CYCLE_S


def block_rates(c, n_int):
    """Per-block per-round rates [NB, A] and the variance of each block's mean c [NB, A]."""
    cb = c.reshape(NB, BS, -1).astype(np.float64)
    return cb.mean(1) / n_int, cb.var(1, ddof=1) / BS / n_int**2


def exploratory(loaded, stats):
    out = {}
    # bursts
    flagged, dev_time, per_run = 0, 0.0, []
    for (c, tot, info), _ in zip(loaded, stats):
        fw, secs = bursts(tot, info["rounds"])
        flagged += len(fw)
        dev_time += secs
        if fw:
            per_run.append(dict(run=info["rel"], windows=fw))
    out["bursts"] = dict(flagged_windows=flagged, windows_total=len(loaded) * NB * NB,
                         device_time_s_est=dev_time, rate_per_s=flagged / dev_time,
                         runs_with_flags=per_run,
                         d5_test_cases=[r["run"] for r in per_run if r["run"].startswith("d5_")])
    # pattern effect (A vs ~A) and first-block effect, per-round rates
    pat, pat_noise, fb, fb_noise = [], [], [], []
    for c, _, info in loaded:
        p, v = block_rates(c, info["n_int"])
        pat.append(p[0::2] - p[1::2])
        pat_noise.append(v[0::2] + v[1::2])
        rest = p[1:].mean(0)
        v_rest = v[1:].sum(0) / (NB - 1) ** 2
        fb.append(p[0] - rest)
        fb_noise.append(v[0] + v_rest)
    pat, pat_noise = np.concatenate(pat).ravel(), np.concatenate(pat_noise).ravel()
    fb, fb_noise = np.concatenate(fb), np.concatenate(fb_noise)
    out["pattern_effect"] = dict(
        units="(run, ancilla, complement pair)", n=int(pat.size),
        rms_diff=float(np.sqrt(np.mean(pat**2))), rms_noise=float(np.sqrt(np.mean(pat_noise))),
        excess_rms=float(np.sqrt(max(0.0, np.mean(pat**2) - np.mean(pat_noise)))),
        mean_abs_z=float(np.mean(np.abs(pat) / np.sqrt(pat_noise))))
    out["first_block_effect"] = dict(
        units="(run, ancilla): block 0 minus mean of blocks 1-9", n=int(fb.size),
        mean_diff=float(fb.mean()), rms_diff=float(np.sqrt(np.mean(fb**2))),
        rms_noise=float(np.sqrt(np.mean(fb_noise))),
        mean_z=float(np.mean(fb / np.sqrt(fb_noise))),
        frac_positive=float(np.mean(fb > 0)))
    # splits by basis and by round count
    infos = [x[2] for x in loaded]
    rates = [x[0].mean(0) / x[2]["n_int"] for x in loaded]
    splits = {}
    for key, val in [("basis", b) for b in ("X", "Z")] + \
            [("rounds", r) for r in sorted({i["rounds"] for i in infos})]:
        sel = [k for k, i in enumerate(infos) if i[key] == val]
        st = [stats[k] for k in sel]
        splits[f"{key}={val}"] = dict(n_runs=len(sel), **group_tests(st),
                                      **drift_ratio(st, [rates[k] for k in sel]))
    out["splits"] = splits
    return out


# ------------------------------------------------------------- pipeline ----

def analyse(runs, n_perm, n_boot, step):
    """Sections 4-5 and 7 on a list of runs (one distance)."""
    t0 = time.time()
    loaded = [load_counts(r) for r in runs]
    rng = rng_for(S_MAIN, step)
    stats = [run_stats(c, info["n_int"], n_perm, rng) for c, _, info in loaded]
    rates = [c.mean(0) / info["n_int"] for c, _, info in loaded]
    t = group_tests(stats)
    R = drift_ratio(stats, rates)
    lo, hi = bootstrap_R(stats, rates, n_boot, rng_for(S_BOOT, step))
    R.update(R_ci95=[lo, hi])
    res = dict(runs=runs, n_runs=len(runs), n_perm=n_perm, n_boot=n_boot, **t, **R,
               decision=decide(t, lo), exploratory=exploratory(loaded, stats),
               seconds=time.time() - t0)
    return res


def inject(c, n_int, rates, frac, delta, rng):
    """Section 6 injection on counts: in the second half of every block, for a random `frac` of
    (run, ancilla) units, each interior detector that did not fire is set to 1 with probability
    q = delta / (1 - p(a)), so the expected per-round rate rises by delta. c is a list per run."""
    units = [(i, a) for i in range(len(c)) for a in range(c[i].shape[1])]
    k = int(round(frac * len(units)))
    pick = rng.choice(len(units), size=k, replace=False)
    out = [x.copy() for x in c]
    for u in pick:
        i, a = units[u]
        q = delta / (1 - rates[i][a])
        sec = out[i].reshape(NB, BS, -1)[:, HALF:, a]   # view into out[i] (contiguous reshape)
        sec += rng.binomial(n_int[i] - sec, q).astype(sec.dtype)
    return out, k


def power_and_null(name, runs, shuffle, repeats, n_perm, step):
    """50 repeats with injection (power) and 50 without (false alarm)."""
    loaded = [load_counts(r) for r in runs]
    c0 = [x[0] for x in loaded]
    n_int = [x[2]["n_int"] for x in loaded]
    rates = [c.mean(0) / n for c, n in zip(c0, n_int)]   # shuffle-invariant
    delta = se_fp(rates)
    res = dict(name=name, runs=runs, n_runs=len(runs), shuffled_in_blocks=shuffle, repeats=repeats,
               n_perm=n_perm, SE_fp=delta, injected_delta_per_round=delta, power=[], null=[])
    t0 = time.time()
    for rep in range(repeats):
        for kind in ("power", "null"):
            rng = rng_for(S_POWER if kind == "power" else S_NULL, step, rep)
            c = [shuffle_in_blocks(x, rng) for x in c0] if shuffle else c0
            k = 0
            if kind == "power":
                c, k = inject(c, n_int, rates, 0.10, delta, rng)
            stats = [run_stats(x, n, n_perm, rng) for x, n in zip(c, n_int)]
            t = group_tests(stats)
            res[kind].append(dict(rep=rep, n_injected_units=k, **t))
        if rep % 10 == 9:
            print(f"  {name}: {rep + 1}/{repeats} repeats, {time.time() - t0:.0f}s", flush=True)
    pw = sum(r["p_fluct"] < ALPHA for r in res["power"])
    fa_f = sum(r["p_fluct"] >= ALPHA for r in res["null"])
    fa_t = sum(r["p_trend"] >= ALPHA for r in res["null"])
    res["summary"] = dict(
        power_hits=pw, power_pass=pw >= 40,
        null_fluct_ok=fa_f, null_trend_ok=fa_t, false_alarm_pass=fa_f >= 45 and fa_t >= 45,
        median_S_fluct_power=float(np.median([r["S_fluct"] for r in res["power"]])),
        median_S_fluct_null=float(np.median([r["S_fluct"] for r in res["null"]])),
        median_S_trend_null=float(np.median([r["S_trend"] for r in res["null"]])))
    res["seconds"] = time.time() - t0
    return res


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1))
    print(f"wrote {OUT / name}")


def done(name):
    if (OUT / name).exists():
        print(f"skip: {OUT / name} exists")
        return True
    return False


def cmd_dev():
    if not done("dev_main.json"):
        save("dev_main.json", analyse(run_set("dev"), n_perm=1000, n_boot=2000, step=0))


def cmd_checks(part):
    if part in ("all", "d3") and not done("check_d3_dev.json"):
        save("check_d3_dev.json", power_and_null("d3_dev", run_set("dev"), shuffle=False,
                                                 repeats=50, n_perm=200, step=3))
    if part in ("all", "d5") and not done("check_d5_shuffled.json"):
        pool = run_set("all_d5")
        pick = sorted(rng_for(S_PICK5).choice(len(pool), size=30, replace=False))
        save("check_d5_shuffled.json", power_and_null("d5_shuffled", [pool[i] for i in pick],
                                                      shuffle=True, repeats=50, n_perm=200, step=5))
    # Supplementary (not in prereg): dev set shuffled inside blocks, to separate a pipeline
    # false alarm from real drift in the dev data.
    if part in ("all", "d3shuf") and not done("check_d3_dev_shuffled.json"):
        save("check_d3_dev_shuffled.json", power_and_null("d3_dev_shuffled", run_set("dev"),
                                                          shuffle=True, repeats=50, n_perm=200, step=6))


def cmd_confirm():
    me = Path(__file__).resolve()
    dirty = subprocess.run(["git", "status", "--porcelain", str(me)], capture_output=True,
                           text=True, cwd=me.parent).stdout.strip()
    if dirty:
        sys.exit(f"refusing: {me.name} has uncommitted changes (freeze the code first)")
    for d, name in ((3, "conf_d3"), (5, "conf_d5")):
        if not done(f"confirm_d{d}.json"):
            save(f"confirm_d{d}.json", analyse(run_set(name), n_perm=1000, n_boot=2000, step=10 + d))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "checks", "confirm"])
    ap.add_argument("--part", default="all", choices=["all", "d3", "d5", "d3shuf"], help="checks only")
    a = ap.parse_args()
    {"dev": cmd_dev, "checks": lambda: cmd_checks(a.part), "confirm": cmd_confirm}[a.cmd]()
