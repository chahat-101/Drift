"""Independent audit of the C3 confirmatory run.

Does not import or run c3_analysis.py. It reads only:
- the per-run error-bit cache ~/data/google_qec/c3_cache/confirm/;
- the raw data (for the prior re-decode check);
- v3/notes/c3_results.md (the reported numbers, parsed from its tables);
- v3/results/c3/cf_settings.json, confirm_main.json and logs/confirm.log;
- git metadata.

Usage: OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/c3_audit.py  ->  results/c3/audit.json
"""
import hashlib
import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pymatching
import stim

V3 = Path(__file__).resolve().parents[1]
REPO = V3.parent
CACHE = Path.home() / "data/google_qec/c3_cache/confirm"
DATA = Path.home() / "data/google_qec/72q/google_72Q_surface_code_d3_d5_set1"
NOTE = V3 / "notes/c3_results.md"
RES = V3 / "results/c3"
RL_DEM = "decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem"
SERIES = [f"sample_{i:02d}" for i in range(5, 21)]
PATCHES = ["d3_at_q3_5", "d3_at_q5_3", "d3_at_q5_5", "d3_at_q5_7", "d3_at_q7_5", "d5_at_q5_5"]
SHOTS = 50_000
FREEZE = "b209be3"
TOL = 0.005                  # flag relative differences above 0.5%
N_REDECODE = 10_000          # shots re-decoded per run in check (c)
SEED = 20261211


def dist(patch):
    return int(patch[1])


# ------------------------------------------------------------ cache ----

def read_cache():
    """Per run: arm counts; integrity (counts == popcount of stored bits); Google-vs-RL agreement."""
    runs, bad = {}, []
    files = sorted(CACHE.glob("*.npz"))
    for f in files:
        s, p, b, r = f.stem.split("__")
        z = np.load(f)
        names = z["names"].tolist()
        counts = z["counts"].astype(int)
        bits = np.unpackbits(z["bits"], axis=1)[:, :SHOTS].astype(bool)
        if z["bits"].shape[1] * 8 < SHOTS or not np.array_equal(bits.sum(1), counts):
            bad.append(f.name)
        rl = [n for n in names if n.startswith("RL:")]
        g = bits[names.index("G_RL")]
        agree = {n[3:]: float(np.mean(bits[names.index(n)] == g)) for n in rl}
        runs[(s, p, b, int(r[1:]))] = dict(names=names, counts=dict(zip(names, counts.tolist())), g_agree=agree)
    return runs, bad, [f.name for f in CACHE.iterdir() if f.suffix != ".npz"]


# --------------------------------------------------- recomputation ----

def recompute(runs, d, cf_arm):
    S = len(SERIES)
    E = np.zeros((S, S))
    si = np.zeros(S)
    cf = np.zeros(S)
    for (s, p, b, r), v in runs.items():
        if dist(p) != d:
            continue
        i = SERIES.index(s)
        for t in SERIES:
            E[i, SERIES.index(t)] += v["counts"][f"RL:{t}"]
        si[i] += v["counts"]["SI"]
        cf[i] += v["counts"][cf_arm]
    fresh = np.diag(E).copy()
    gap = np.abs(np.arange(S)[:, None] - np.arange(S)[None, :])
    late = np.array([E[i, gap[i] >= 8].mean() for i in range(S)])
    ratio = E / fresh[:, None] - 1
    curve = {k: float(ratio[gap == k].mean()) for k in (1, 8, 15)}
    G = float(np.sum(si - fresh))
    lost = float(np.sum(late - fresh))
    D = float(np.sum(late - cf))
    return dict(E_fresh=float(fresh.sum()), E_SI=float(si.sum()), E_late=float(late.sum()), E_CF=float(cf.sum()),
                G=G, lost=lost, rho_late=lost / G, D_cf=D, kappa=D / lost,
                curve_g1=curve[1], curve_g8=curve[8], curve_g15=curve[15],
                cf_beats_late=int(np.sum(cf < late)), late_worse_than_fresh=int(np.sum(late > fresh)))


# ------------------------------------------------- reported numbers ----

def _row(text, prefix):
    for line in text.splitlines():
        if line.startswith(prefix):
            return [c.strip() for c in line.strip().strip("|").split("|")]
    raise KeyError(prefix)


def _lead(cell):
    m = re.search(r"[-+−]?\d[\d,]*(?:\.\d+)?%?", cell.replace("**", ""))
    t = m.group(0).replace(",", "").replace("−", "-")
    return float(t[:-1]) / 100 if t.endswith("%") else float(t)


def reported():
    text = NOTE.read_text()
    rows = {
        "E_fresh": ("| Errors with the fresh prior", 1),
        "E_SI": ("| SI, Σ_s E(s, SI)", 1),
        "E_late": ("| Late stale, Σ_s E_late(s)", 1),
        "E_CF": ("| CF, Σ_s E(s, CF)", 1),
        "G": ("| Calibration gain G", 1),
        "lost": ("| Lost after 8+ h", 1),
        "rho_late": ("| **rho_late**", 1),
        "D_cf": ("| **D_cf**", 1),
        "kappa": ("| kappa = D_cf / lost", 1),
        "curve_g1": ("| 1 | 30 |", 2),
        "curve_g8": ("| 8 | 16 |", 2),
        "curve_g15": ("| 15 | 2 |", 2),
    }
    out = {"d3": {}, "d5": {}}
    for k, (prefix, c0) in rows.items():
        cells = _row(text, prefix)
        out["d3"][k], out["d5"][k] = _lead(cells[c0]), _lead(cells[c0 + 1])
    m = re.search(r"CF beats the late-stale prior in \*\*(\d+)/16\*\* samples \(d=3\) and \*\*(\d+)/16\*\* \(d=5\)", text)
    out["d3"]["cf_beats_late"], out["d5"]["cf_beats_late"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"worse than the fresh one in \*\*(\d+)/16\*\* samples at both distances", text)
    out["d3"]["late_worse_than_fresh"] = out["d5"]["late_worse_than_fresh"] = int(m.group(1))
    return out


def pipeline_json():
    c = json.loads((RES / "confirm_main.json").read_text())
    out = {}
    for d in ("d3", "d5"):
        s = c[d]
        out[d] = dict(E_fresh=float(np.trace(np.array(s["E"]))), E_SI=float(sum(s["E_SI"])), E_CF=float(sum(s["E_CF"])),
                      G=s["G"], lost=s["lost_late"], rho_late=s["rho_late"], D_cf=s["D_cf"], kappa=s["kappa"],
                      curve_g1=s["staleness_curve"][1], curve_g8=s["staleness_curve"][8],
                      curve_g15=s["staleness_curve"][15])
    return out


# ------------------------------------------------------ check (a) ----

def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=REPO).stdout.strip()


def check_a(runs):
    log = (RES / "logs/confirm.log").read_text().splitlines()
    prog = [re.fullmatch(r"\s*(\d+)/(\d+) jobs, (\d+)s", ln) for ln in log]
    steps = [(int(m.group(1)), int(m.group(2)), int(m.group(3))) for m in prog if m]
    other = [ln for ln, m in zip(log, prog) if not m]
    wrote = [ln for ln in other if ln.startswith("wrote ") and ln.endswith("confirm_main.json")]
    unexpected = [ln for ln in other if ln not in wrote]
    log_ok = (len(wrote) == 1 and not unexpected and all(t == 768 for _, t, _ in steps)
              and [k for k, _, _ in steps] == sorted({k for k, _, _ in steps}) and steps[-1][0] == 768
              and all(a[2] <= b[2] for a, b in zip(steps, steps[1:])))
    files = {}
    for rel in ("v3/scripts/c3_analysis.py", "v3/results/c3/cf_settings.json"):
        files[rel] = dict(
            last_commit=git("log", "-1", "--format=%h", "--", rel),
            blob_frozen=git("rev-parse", f"{FREEZE}:{rel}"),
            blob_disk=git("hash-object", rel),
            mtime=(REPO / rel).stat().st_mtime)
    freeze_time = int(git("log", "-1", "--format=%ct", FREEZE))
    mt = [f.stat().st_mtime for f in CACHE.glob("*.npz")]
    log_birth = subprocess.run(["stat", "-c", "%W", str(RES / "logs/confirm.log")], capture_output=True,
                               text=True).stdout.strip()
    out_mtime = (RES / "confirm_main.json").stat().st_mtime
    code_ok = all(v["last_commit"].startswith(FREEZE) and v["blob_frozen"] == v["blob_disk"]
                  and v["mtime"] < freeze_time for v in files.values())
    time_ok = freeze_time <= float(log_birth) <= min(mt) and max(mt) <= out_mtime
    return dict(PASS=bool(log_ok and code_ok and time_ok and len(mt) == 768),
                log=dict(progress_lines=len(steps), denominators=sorted({t for _, t, _ in steps}),
                         first=steps[0], last=steps[-1], wrote_lines=len(wrote), unexpected_lines=unexpected,
                         ok=log_ok),
                files=files, freeze_commit_time=freeze_time, log_birth=float(log_birth),
                cache_mtime_min=min(mt), cache_mtime_max=max(mt), output_mtime=out_mtime,
                code_ok=code_ok, time_ok=time_ok)


# ------------------------------------------------------ check (b) ----

def check_b(runs):
    rounds_used = sorted({k[3] for k in runs})
    grid = {(s, p, b, r) for s in SERIES for p in PATCHES for b in "XZ" for r in rounds_used}
    avail = set()
    for s in SERIES:
        for p in PATCHES:
            for b in "XZ":
                avail |= {int(x.name[1:]) for x in (DATA / s / p / b).iterdir() if x.name.startswith("r")}
    expected = sorted(r for r in avail if 2 <= r <= 70 and r != 13)
    ok = 13 not in rounds_used and rounds_used == expected and set(runs) == grid and len(runs) == 768
    return dict(PASS=bool(ok), rounds_used=rounds_used, rounds_in_data=sorted(avail),
                prereg_rule_gives=expected, runs=len(runs), full_grid=set(runs) == grid,
                samples=sorted({k[0] for k in runs}) == SERIES)


# ------------------------------------------------------ check (c) ----

def _redecode(job):
    s, p, b, r = job
    rd = DATA / s / p / b / f"r{r:02d}"
    paths = {t: DATA / t / p / b / f"r{r:02d}" / RL_DEM for t in SERIES}
    sha = {t: hashlib.sha256(paths[t].read_bytes()).hexdigest() for t in SERIES}
    dems = {t: stim.DetectorErrorModel.from_file(str(paths[t])) for t in SERIES}
    n_det = dems[s].num_detectors
    det = stim.read_shot_data_file(path=str(rd / "detection_events.b8"), format="b8", num_detectors=n_det)[:N_REDECODE]
    raw = np.fromfile(rd / "obs_flips_actual.b8", dtype=np.uint8)
    assert len(raw) == SHOTS
    obs = (raw & 1).astype(bool)[:N_REDECODE]
    z = np.load(CACHE / f"{s}__{p}__{b}__r{r:02d}.npz")
    names = z["names"].tolist()
    cached = np.unpackbits(z["bits"], axis=1)[:, :N_REDECODE].astype(bool)
    A = np.zeros((len(SERIES), len(SERIES)))
    for i, t in enumerate(SERIES):
        m = pymatching.Matching.from_detector_error_model(dems[t], enable_correlations=True)
        err = m.decode_batch(det, enable_correlations=True)[:, 0].astype(bool) != obs
        for j, u in enumerate(SERIES):
            A[i, j] = np.mean(err == cached[names.index(f"RL:{u}")])
    return dict(run=f"{s}__{p}__{b}__r{r:02d}", A=A.tolist(), distinct_files=len(set(sha.values())))


def check_c(runs):
    rng = np.random.default_rng(SEED)
    configs = sorted({(p, b, r) for (_, p, b, r) in runs})
    jobs = [(SERIES[rng.integers(len(SERIES))], p, b, r) for (p, b, r) in configs]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(_redecode, jobs))
    diag = [res_i["A"][k][k] for res_i in res for k in range(len(SERIES))]
    off = [res_i["A"][k][j] for res_i in res for k in range(len(SERIES)) for j in range(len(SERIES)) if j != k]
    best_is_named = all(int(np.argmax(res_i["A"][k])) == k for res_i in res for k in range(len(SERIES)))
    distinct = all(res_i["distinct_files"] == len(SERIES) for res_i in res)
    # every run: Google's own RL-prior predictions agree best with our arm labelled with the run's own sample
    g_best = sum(max(v["g_agree"], key=v["g_agree"].get) == k[0] for k, v in runs.items())
    g_gap = {}
    for k, v in runs.items():
        gp = abs(SERIES.index(max(v["g_agree"], key=v["g_agree"].get)) - SERIES.index(k[0]))
        g_gap[gp] = g_gap.get(gp, 0) + 1
    g_own = [runs[k]["g_agree"][k[0]] for k in runs]
    g_top = [max(runs[k]["g_agree"].values()) for k in runs]
    g_rank = [sorted(runs[k]["g_agree"].values(), reverse=True).index(runs[k]["g_agree"][k[0]]) + 1 for k in runs]
    # PASS = provenance: for every prior file, the cached arm it reproduces best is the arm named after its
    # sample, and the 16 files differ. Bit-exact reproduction is reported separately.
    return dict(PASS=bool(best_is_named and distinct), bit_exact=bool(min(diag) == 1.0),
                runs_redecoded=len(res), prior_files_checked=len(res) * len(SERIES), shots_per_run=N_REDECODE,
                named_agreement_min=min(diag), other_agreement_max=max(off), other_agreement_median=float(np.median(off)),
                best_match_is_named=best_is_named, prior_files_distinct=distinct,
                google_best_match_own_sample=f"{g_best}/{len(runs)}",
                google_best_match_gap_counts=dict(sorted(g_gap.items())),
                google_own_rank_counts={r: g_rank.count(r) for r in sorted(set(g_rank))},
                google_agree_own_median=float(np.median(g_own)),
                google_agree_best_minus_own_max=float(np.max(np.array(g_top) - np.array(g_own))),
                details=res)


# ----------------------------------------- supplementary (post hoc) ----

def prior_scan():
    """Largest mechanism probability in every RL prior file of the series (768 files)."""
    out = []
    for s in SERIES:
        for p in PATCHES:
            for b in "XZ":
                for r in (10, 30, 50, 70):
                    dem = stim.DetectorErrorModel.from_file(str(DATA / s / p / b / f"r{r:02d}" / RL_DEM))
                    pmax = max(i.args_copy()[0] for i in dem.flattened() if i.type == "error")
                    out.append((pmax, f"{s}__{p}__{b}__r{r:02d}"))
    out.sort(reverse=True)
    vals = np.array([x[0] for x in out])
    return dict(median_max_p=float(np.median(vals)), n_max_p_above_0_1=int(np.sum(vals > 0.1)),
                top10=[[round(v, 4), k] for v, k in out[:10]])


def leave_one_patch_out(runs, cf_arm):
    """d=3 point estimates with each patch left out (post hoc sensitivity, no CIs)."""
    out = {}
    for drop in [p for p in PATCHES if dist(p) == 3]:
        sub = {k: v for k, v in runs.items() if k[1] != drop}
        m = recompute(sub, 3, cf_arm)
        out[drop] = {k: m[k] for k in ("rho_late", "D_cf", "kappa", "curve_g1", "curve_g8", "cf_beats_late")}
    return out


def subsets(runs, cf_arms):
    """Post hoc point estimates on subsets: d3 patch q7_5 alone, d5 by basis; and, per patch, how many more
    errors our fresh-prior arm makes than Google's own RL-prior predictions."""
    out = {}
    q75 = {k: v for k, v in runs.items() if k[1] == "d3_at_q7_5"}
    out["d3_at_q7_5_only"] = {k: v for k, v in recompute(q75, 3, cf_arms[3]).items()
                              if k in ("rho_late", "D_cf", "kappa", "cf_beats_late")}
    for b in "XZ":
        sub = {k: v for k, v in runs.items() if k[2] == b}
        out[f"d5_{b}_only"] = {k: v for k, v in recompute(sub, 5, cf_arms[5]).items()
                               if k in ("rho_late", "D_cf", "kappa", "cf_beats_late")}
    fg = {}
    for p in PATCHES:
        own = sum(v["counts"][f"RL:{k[0]}"] for k, v in runs.items() if k[1] == p)
        goo = sum(v["counts"]["G_RL"] for k, v in runs.items() if k[1] == p)
        fg[p] = own / goo - 1
    out["fresh_arm_vs_google_rl_by_patch"] = fg
    return out


# ------------------------------------------------------------- main ----

def main():
    runs, bad, stray = read_cache()
    cf_set = json.loads((RES / "cf_settings.json").read_text())["chosen"]
    rep, pj = reported(), pipeline_json()
    comp = {}
    for d in (3, 5):
        c = cf_set[f"d{d}"]
        arm = f"CF:{int(c['pool'])}:{float(c['lam'])}"
        mine = recompute(runs, d, arm)
        rows = {}
        for k, v in mine.items():
            r = rep[f"d{d}"][k]
            rel = abs(v - r) / abs(r) if r else abs(v)
            pjv = pj[f"d{d}"].get(k)
            rows[k] = dict(audit=v, reported=r, rel_diff=rel,
                           PASS=bool(v == r) if isinstance(r, int) else bool(rel <= TOL),
                           pipeline_json=pjv,
                           pipeline_rel_diff=None if pjv is None else abs(v - pjv) / abs(pjv))
        comp[f"d{d}"] = dict(cf_arm=arm, rows=rows)
    out = dict(cache=dict(files=len(runs), count_bit_mismatch=bad, non_npz_files=stray,
                          PASS=not bad and not stray and len(runs) == 768),
               recompute=comp, a=check_a(runs), b=check_b(runs), c=check_c(runs),
               supplementary=dict(prior_max_p=prior_scan(),
                                  d3_leave_one_patch_out=leave_one_patch_out(runs, comp["d3"]["cf_arm"]),
                                  subsets=subsets(runs, {3: comp["d3"]["cf_arm"], 5: comp["d5"]["cf_arm"]})))
    (RES / "audit.json").write_text(json.dumps(out, indent=1))
    for d in ("d3", "d5"):
        print(d, comp[d]["cf_arm"])
        for k, v in comp[d]["rows"].items():
            print(f"  {k:22s} audit {v['audit']:>14.6g}  reported {v['reported']:>14.6g}  rel {v['rel_diff']:.2e}  "
                  f"json-rel {v['pipeline_rel_diff'] if v['pipeline_rel_diff'] is None else format(v['pipeline_rel_diff'], '.1e')}"
                  f"  {'PASS' if v['PASS'] else 'FLAG'}")
    for k in ("cache", "a", "b", "c"):
        print(k, {kk: vv for kk, vv in out[k].items() if kk not in ("details", "files")})
    print("supplementary", json.dumps(out["supplementary"], indent=1))
    print("wrote", RES / "audit.json")


if __name__ == "__main__":
    main()
