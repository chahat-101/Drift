"""C3 POST HOC (not pre-registered) robustness analysis. It changes no registered decision.

Uses the frozen pipeline module (c3_analysis.py at b209be3) only for constants, rng_for and mcnemar.
The statistics are re-implemented here so that they also work when priors are masked (see GEN below).

Data:
- the C3 confirm cache (per-run error bits of every arm);
- the C2 detection-rate cache (per-ancilla interior detection counts, all 21 samples);
- the raw run files, but only where a part needs them: RL prior DEMs (anomaly scan, part a), and
  detection events + outcomes for the capped re-decode (part d).
Google's predictions (part c) come from the C3 cache (arm G_RL).

GEN: statistics on a list of units u = (patch, basis), each a 16 x 16 matrix E_u(s, t) with a validity mask
V_u over samples (masked samples are dropped as rows and columns of that unit only).
- T_fresh = sum_u T_u.  H1 permutations: one global random permutation per draw, restricted to V_u in each
  unit; with no masks this is exactly the registered test.
- beta: least squares on log E_u(s, t) with unit-specific row and column effects (stratified). With a single
  unit (e.g. the summed matrix) this is exactly the registered beta. Permutations relabel time order globally.
- rho_late, D_cf, kappa: per (u, s) contributions, a row s counts in unit u only if it has a late (g >= 8)
  valid column there; G is summed over the same (u, s). Bootstrap over samples s (2,000).
- Staleness curve: R(s, t) = sum_u E_u(s, t) / sum_u E_u(s, s) - 1 over units where both s and t are valid.
- Past-vs-future asymmetry: gap-matched mean of R over pairs with t < s (prior from the past) minus pairs with
  t > s (prior from the future); bootstrap CI over s.
With no masks and one summed unit, GEN reproduces confirm_main.json exactly (checked at the start).

  OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/c3_posthoc.py   ->   results/c3/posthoc.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pymatching
import stim
from scipy import stats as sst

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import c3_analysis as C3  # noqa: E402  (frozen; constants and rng_for only)

RES = C3.OUT
CACHE = C3.CACHE / "confirm"
C2CACHE = Path.home() / "data/google_qec/c2_cache"
DATA = C3.ROOT
RL_DEM = Path("decoding_results") / C3.PW_RL / "error_model.dem"
SERIES, ALL = C3.SERIES, C3.DEV + C3.SERIES
S = len(SERIES)
SHOTS, LATE = C3.SHOTS, 8
ANOM_P, CAP = 0.10, 0.05     # prior-quality rule (fixed before looking further) and the cap for part (d)
GAP = np.abs(np.arange(S)[:, None] - np.arange(S)[None, :])


def dist(p):
    return int(p[1])


# ------------------------------------------------------------ loading ----

def load_units():
    chosen = json.loads((RES / "cf_settings.json").read_text())["chosen"]
    cf_arm = {d: f"CF:{int(chosen[f'd{d}']['pool'])}:{chosen[f'd{d}']['lam']}" for d in (3, 5)}
    U, runs = {}, {}
    for f in sorted(CACHE.glob("*.npz")):
        s, p, b, r = f.stem.split("__")
        z = np.load(f)
        names = z["names"].tolist()
        cnt = dict(zip(names, z["counts"].tolist()))
        u = U.setdefault((p, b), dict(E=np.zeros((S, S)), si=np.zeros(S), cf=np.zeros(S), mb=np.zeros(S),
                                      mc=np.zeros(S)))
        i = SERIES.index(s)
        for j, t in enumerate(SERIES):
            u["E"][i, j] += cnt[f"RL:{t}"]
        u["si"][i] += cnt["SI"]
        u["cf"][i] += cnt[cf_arm[dist(p)]]
        bits = np.unpackbits(z["bits"][[names.index("SI"), names.index(f"RL:{s}")]], axis=1)[:, :SHOTS].astype(bool)
        u["mb"][i] += np.sum(bits[0] & ~bits[1])
        u["mc"][i] += np.sum(~bits[0] & bits[1])
        runs[(s, p, b, int(r[1:]))] = cnt
    return U, runs


# ------------------------------------------------------ statistics (GEN) ----

def gen_stats(units, step, n_perm=C3.N_PERM, n_boot=C3.N_BOOT):
    """units: list of dict(E, si, cf, mb, mc, V)."""
    # H1
    rng = C3.rng_for(C3.S_H1, step)
    perms = np.argsort(rng.random((n_perm, S)), axis=1)
    T, Tp = 0.0, np.zeros(n_perm)
    for u in units:
        v = np.flatnonzero(u["V"])
        n = len(v)
        if n < 2:
            continue
        sub = u["E"][np.ix_(v, v)]
        rows, dg = sub.sum(1), np.diag(sub)
        T += float(np.sum((rows - dg) / (n - 1) - dg))
        w = perms[u["V"][perms]].reshape(n_perm, n)
        Tp += rows.sum() / (n - 1) - n / (n - 1) * u["E"][v[None, :], w].sum(1)
    p1 = float((1 + np.sum(Tp >= T)) / (n_perm + 1))
    # H2
    rng = C3.rng_for(C3.S_H2, step)
    perms = np.argsort(rng.random((n_perm, S)), axis=1)
    pos = np.argsort(perms, axis=1)
    num = den = 0.0
    nump, denp = np.zeros(n_perm), np.zeros(n_perm)
    for u in units:
        v = np.flatnonzero(u["V"])
        n = len(v)
        if n < 3:
            continue
        ii, jj = np.where(~np.eye(n, dtype=bool))
        I, J = v[ii], v[jj]
        X = np.zeros((len(ii), 2 * n - 1))
        X[np.arange(len(ii)), ii] = 1
        sel = jj > 0
        X[np.arange(len(ii))[sel], n + jj[sel] - 1] = 1
        M = np.eye(len(ii)) - X @ np.linalg.pinv(X)
        y = np.log(u["E"][I, J])
        g = np.abs(I - J).astype(float)
        num += g @ (M @ y)
        den += g @ M @ g
        Gp = np.abs(pos[:, I] - pos[:, J]).astype(float)
        MG = Gp @ M
        nump += MG @ y
        denp += np.einsum("pk,pk->p", MG, Gp)
    beta = float(num / den)
    p2 = float((1 + np.sum(nump / denp >= beta)) / (n_perm + 1))
    # row parts
    F, L, SI, CF = np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S)
    inc = np.zeros(S, bool)
    n_contrib = 0
    mb = mc = 0
    num_st, den_st = np.zeros((S, S)), np.zeros((S, S))
    for u in units:
        V = u["V"]
        for s in np.flatnonzero(V):
            mb += int(u["mb"][s])
            mc += int(u["mc"][s])
            num_st[s, V] += u["E"][s, V]
            den_st[s, V] += u["E"][s, s]
            late = V & (GAP[s] >= LATE)
            if late.any():
                F[s] += u["E"][s, s]
                L[s] += u["E"][s, late].mean()
                SI[s] += u["si"][s]
                CF[s] += u["cf"][s]
                inc[s] = True
                n_contrib += 1
    c0 = C3.mcnemar(mb, mc)
    c0_ok = c0["p"] < C3.ALPHA and c0["fresh_fewer"]
    valid = den_st > 0
    ratio = np.where(valid, num_st / np.where(valid, den_st, 1) - 1, 0.0)
    past = np.tril(np.ones((S, S), bool), -1)
    fut = np.triu(np.ones((S, S), bool), 1)

    def per_row(mask):
        sm = np.array([[ratio[s, mask[s] & valid[s] & (GAP[s] == k)].sum() for k in range(S)] for s in range(S)])
        ct = np.array([[np.sum(mask[s] & valid[s] & (GAP[s] == k)) for k in range(S)] for s in range(S)])
        return sm, ct

    cs, cc = per_row(np.ones((S, S), bool))
    ps, pc = per_row(past)
    fs, fc = per_row(fut)

    def summ(ix):
        G = float(np.sum(SI[ix] - F[ix]))
        lost = float(np.sum(L[ix] - F[ix]))
        D = float(np.sum(L[ix] - CF[ix]))
        c_s, c_c = cs[ix].sum(0), cc[ix].sum(0)
        p_s, p_c, f_s, f_c = ps[ix].sum(0), pc[ix].sum(0), fs[ix].sum(0), fc[ix].sum(0)
        P = np.where(p_c > 0, p_s / np.maximum(p_c, 1), np.nan)
        Fu = np.where(f_c > 0, f_s / np.maximum(f_c, 1), np.nan)
        nk = np.minimum(p_c, f_c)[1:]
        asym = float(np.nansum(nk * (P - Fu)[1:]) / nk.sum()) if nk.sum() else None
        return dict(G=G, lost=lost, rho=lost / G if (c0_ok and G != 0) else None, D=D,
                    kappa=D / lost if lost != 0 else None,
                    curve=np.where(c_c > 0, c_s / np.maximum(c_c, 1), np.nan), past=P, future=Fu, asym=asym)

    point = summ(np.arange(S))
    rng = C3.rng_for(C3.S_BOOT, step)
    boots = [summ(rng.integers(0, S, S)) for _ in range(n_boot)]

    def ci(k):
        v = np.array([b[k] for b in boots if b[k] is not None], float)
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None

    def cci(k):
        a = np.array([b[k] for b in boots])
        return [[float(np.nanpercentile(a[:, g], 2.5)), float(np.nanpercentile(a[:, g], 97.5))]
                if np.isfinite(a[:, g]).any() else None for g in range(S)]

    rho_ci, d_ci = ci("rho"), ci("D")
    h1, h2 = p1 < C3.ALPHA, p2 < C3.ALPHA
    fl = lambda a: [None if not np.isfinite(x) else float(x) for x in a]  # noqa: E731
    return dict(
        T_fresh=T, p_H1=p1, beta=beta, p_H2=p2, C0=c0, G=point["G"], lost_late=point["lost"],
        rho_late=point["rho"], rho_late_ci95=rho_ci, D_cf=point["D"], D_cf_ci95=d_ci,
        kappa=point["kappa"], kappa_ci95=ci("kappa"),
        cf_wins=int(np.sum(CF[inc] < L[inc])), rows_with_late=int(inc.sum()), unit_rows_with_late=n_contrib,
        curve=fl(point["curve"]), curve_ci95=cci("curve"), past_curve=fl(point["past"]),
        past_curve_ci95=cci("past"), future_curve=fl(point["future"]),
        asym=point["asym"], asym_ci95=ci("asym"),
        thresholds=dict(H1=bool(h1), H2=bool(h2), C0=bool(c0_ok),
                        H3=bool((h1 or h2) and c0_ok and rho_ci is not None and rho_ci[0] > 0.20),
                        H4=bool(d_ci is not None and d_ci[0] > 0)))


def summed(units):
    """One unit = the sum of units (registered estimators); only meaningful without masks."""
    assert all(u["V"].all() for u in units)
    return [dict(E=sum(u["E"] for u in units), si=sum(u["si"] for u in units), cf=sum(u["cf"] for u in units),
                 mb=sum(u["mb"] for u in units), mc=sum(u["mc"] for u in units), V=np.ones(S, bool))]


def with_mask(U, keys, masks=None):
    return [dict(U[k], V=(masks or {}).get(k, np.ones(S, bool))) for k in keys]


# ----------------------------------------------------------- prior scan ----

def _comps(inst, co):
    out = [[]]
    for t in inst.targets_copy():
        if t.is_separator():
            out.append([])
        elif t.is_relative_detector_id():
            c = co[t.val]
            out[-1].append((int(c[0]), int(c[1]), int(c[2])))
        elif t.is_logical_observable_id():
            out[-1].append((-1, -1, -1))       # observable marker
    return out


def _signature(comps):
    """Spatial signature: components of (x, y, t - t0), t0 = earliest detector layer of the mechanism."""
    ts = [c[2] for comp in comps for c in comp if c[0] >= 0]
    t0 = min(ts) if ts else 0
    return tuple(sorted(tuple(sorted((c[0], c[1], c[2] - t0) if c[0] >= 0 else c for c in comp))
                        for comp in comps)), t0


SIG_X = (((8, 5, 0),),)
SIG_Z = (((8, 5, 0),), ((9, 4, 0),))


def _scan(job):
    s, p, b, r = job
    dem = stim.DetectorErrorModel.from_file(str(DATA / s / p / b / f"r{r:02d}" / RL_DEM))
    co = dem.get_detector_coordinates()
    top, target, n_big = (0.0, None, None), [], 0
    want = SIG_X if b == "X" else SIG_Z
    for inst in dem:
        if inst.type != "error":
            continue
        pr = inst.args_copy()[0]
        comps = _comps(inst, co)
        if pr > ANOM_P:
            n_big += 1
        sig, t0 = _signature(comps)
        if pr > top[0]:
            top = (pr, sig, t0)
        if sig == want and t0 >= 1:
            target.append(pr)
    return dict(sample=s, patch=p, basis=b, r=r, max_p=top[0], max_sig=str(top[1]), n_above=n_big,
                target_p=target)


def prior_scan():
    jobs = [(s, p, b, r) for s in ALL for p in C3.PATCHES for b in "XZ" for r in C3.EVAL_R]
    with ProcessPoolExecutor(C3.N_WORKERS) as ex:
        res = list(ex.map(_scan, jobs, chunksize=4))
    anom = {}
    for x in res:
        key = (x["sample"], x["patch"], x["basis"])
        anom.setdefault(key, []).append(x["max_p"] > ANOM_P)
    r_invariant = all(len(set(v)) == 1 for v in anom.values())
    return res, {k: any(v) for k, v in anom.items()}, r_invariant


# --------------------------------------------------------- C2 rates (b) ----

def c2_rates(patch, ancillas):
    """Interior detection rate per ancilla, pooled over all C2 configurations, per sample and basis."""
    out = {}
    for s in ALL:
        z = np.load(C2CACHE / f"{s}.npz", allow_pickle=False)
        info = json.loads(str(z["info"]))
        for b in "XZ":
            keys = [k for k in info if k.startswith(f"{patch}|{b}|")]
            anc = [tuple(a) for a in info[keys[0]]["anc"]]
            C = sum(z[k.replace("|", "__")] for k in keys)
            N = sum(SHOTS * info[k]["n_int"] for k in keys)
            rate = C / N
            others = [rate[i] for i, a in enumerate(anc) if a not in ancillas]
            out[(s, b)] = dict({str(a): float(rate[anc.index(a)]) for a in ancillas},
                               others_median=float(np.median(others)), n_configs=len(keys))
    return out


# ----------------------------------------------------- capped decode (d) ----

def _capped(job):
    s, p, b, r = job
    rd = DATA / s / p / b / f"r{r:02d}"
    dem = stim.DetectorErrorModel.from_file(str(rd / RL_DEM))
    rebuilt, capped, n_cap = stim.DetectorErrorModel(), stim.DetectorErrorModel(), 0
    for inst in dem:
        rebuilt.append(inst)
        if inst.type == "error" and inst.args_copy()[0] > ANOM_P:
            capped.append(stim.DemInstruction("error", [CAP], inst.targets_copy()))
            n_cap += 1
        else:
            capped.append(inst)
    assert rebuilt == dem
    det = stim.read_shot_data_file(path=str(rd / "detection_events.b8"), format="b8", num_detectors=dem.num_detectors)
    obs = (np.fromfile(rd / "obs_flips_actual.b8", dtype=np.uint8) & 1).astype(bool)
    out = dict(sample=s, patch=p, basis=b, r=r, n_capped=n_cap)
    for tag, m in (("orig", dem), ("capped", capped)):
        mt = pymatching.Matching.from_detector_error_model(m, enable_correlations=True)
        out[tag] = int(np.sum(mt.decode_batch(det, enable_correlations=True)[:, 0].astype(bool) != obs))
    return out


# ------------------------------------------------------------------ main ----

def main():
    U, runs = load_units()
    out = {}

    # self-check: GEN on the summed matrices reproduces the registered output exactly
    reg = json.loads((RES / "confirm_main.json").read_text())
    check = {}
    for d in (3, 5):
        keys = [k for k in U if dist(k[0]) == d]
        g = gen_stats(summed(with_mask(U, keys)), step=300 + d)
        r_ = reg[f"d{d}"]
        pairs = dict(T_fresh=(g["T_fresh"], r_["T_fresh"]), p_H1=(g["p_H1"], r_["p_H1"]),
                     beta=(g["beta"], r_["beta"]), p_H2=(g["p_H2"], r_["p_H2"]),
                     rho_late=(g["rho_late"], r_["rho_late"]), D_cf=(g["D_cf"], r_["D_cf"]),
                     kappa=(g["kappa"], r_["kappa"]), rho_ci=(g["rho_late_ci95"], r_["rho_late_ci95"]),
                     D_ci=(g["D_cf_ci95"], r_["D_cf_ci95"]), kappa_ci=(g["kappa_ci95"], r_["kappa_ci95"]),
                     curve=(g["curve"], r_["staleness_curve"]), past=(g["past_curve"], r_["past_only_curve"]))
        check[f"d{d}"] = {k: bool(np.allclose(np.array(a, float), np.array(b, float), rtol=1e-12, atol=1e-12,
                                              equal_nan=True)) for k, (a, b) in pairs.items()}
    out["self_check_reproduces_confirm"] = check
    print("self-check", check, flush=True)

    # prior-quality rule
    scan, anom, r_inv = prior_scan()
    anom_series = sorted(k for k, v in anom.items() if v and k[0] in SERIES)
    out["anomalous_priors"] = dict(rule=f"any mechanism with p > {ANOM_P}", r_invariant=r_inv,
                                   series=[list(k) for k in anom_series],
                                   dev=[list(k) for k, v in anom.items() if v and k[0] in C3.DEV])
    print("anomalous series priors", len(anom_series), "r-invariant", r_inv, flush=True)

    def masks_for(keys, strict=False):
        m = {}
        bad_any = {s for (s, p, b) in anom_series if dist(p) == dist(keys[0][0])}
        for k in keys:
            bad = bad_any if strict else {s for (s, p, b) in anom_series if (p, b) == k}
            m[k] = np.array([s not in bad for s in SERIES])
        return m

    # variants
    variants = {}
    step = 500
    for d in (3, 5):
        keys = sorted(k for k in U if dist(k[0]) == d)
        sets = {"all": keys}
        if d == 3:
            for p in C3.PATCHES[:5]:
                sets[f"drop {p}"] = [k for k in keys if k[0] != p]
        else:
            for b in "XZ":
                sets[f"{b} only"] = [k for k in keys if k[1] == b]
        for name, ks in sets.items():
            step += 10
            units = with_mask(U, ks)
            # "all" with the registered stream (300 + d) reproduces confirm_main.json, CIs included
            variants[f"d{d} | {name}"] = dict(registered=gen_stats(summed(units), step=300 + d if name == "all" else step),
                                              stratified=gen_stats(units, step=step + 5))
            print("done", d, name, flush=True)
        for name, strict in (("anomalous priors masked", False), ("anomalous samples dropped everywhere", True)):
            step += 10
            units = with_mask(U, keys, masks_for(keys, strict))
            variants[f"d{d} | {name}"] = dict(stratified=gen_stats(units, step=step + 5))
            print("done", d, name, flush=True)
    out["variants"] = variants

    # where the 8+ h loss and D_cf come from: per unit (patch, basis), no masks
    br = {}
    for k, u in sorted(U.items()):
        late = np.array([u["E"][s, GAP[s] >= LATE].mean() for s in range(S)])
        fr = np.diag(u["E"])
        br[f"{k[0]}|{k[1]}"] = dict(G=float(np.sum(u["si"] - fr)), lost=float(np.sum(late - fr)),
                                    D_cf=float(np.sum(late - u["cf"])), fresh=float(fr.sum()))
    out["unit_breakdown"] = br

    # (a) the large q7_5 mechanism in all 21 samples (and the same physical ancilla in the d5 patch)
    mech = {}
    for x in scan:
        if x["patch"] in ("d3_at_q7_5", "d5_at_q5_5"):
            k = f"{x['patch']}|{x['basis']}|{x['sample']}"
            tp = x["target_p"] or [np.nan]
            mech.setdefault(k, dict(p_by_r={}, max_p=0.0, max_sig=None))
            mech[k]["p_by_r"][x["r"]] = [float(min(tp)), float(np.median(tp)), float(max(tp)), len(x["target_p"])]
            if x["max_p"] > mech[k]["max_p"]:
                mech[k]["max_p"], mech[k]["max_sig"] = x["max_p"], x["max_sig"]
    out["a_mechanism"] = dict(sig_X=str(SIG_X), sig_Z=str(SIG_Z), by_patch_basis_sample=mech,
                              all_anomalous_top=[dict(x, target_p=None) for x in scan
                                                 if x["max_p"] > ANOM_P and x["r"] == 10])

    # (b) C2 detection rates of ancillas (8,5) and (9,4), both patches that contain them
    rates = {p: c2_rates(p, [(8, 5), (9, 4)]) for p in ("d3_at_q7_5", "d5_at_q5_5")}
    corr = {}
    for p in rates:
        for b in "XZ":
            pm = [mech[f"{p}|{b}|{s}"]["p_by_r"][10][1] for s in ALL]
            ex = [rates[p][(s, b)]["(8, 5)"] / rates[p][(s, b)]["others_median"] for s in ALL]
            rr = sst.spearmanr(pm, ex)
            rs = sst.spearmanr(pm[5:], ex[5:])
            corr[f"{p}|{b}"] = dict(spearman_all21=[float(rr.statistic), float(rr.pvalue)],
                                    spearman_series16=[float(rs.statistic), float(rs.pvalue)])
    out["b_c2_rates"] = dict(rates={p: {f"{s}|{b}": v for (s, b), v in t.items()} for p, t in rates.items()},
                             spearman_prior_p_vs_excess_rate=corr)

    # (c) Google's fresh-prior LER vs our arms on q7_5, per sample and basis (from the cache)
    gl = {}
    for s in SERIES:
        for b in "XZ":
            rs_ = [runs[(s, "d3_at_q7_5", b, r)] for r in C3.EVAL_R]
            n = SHOTS * len(rs_)
            stale = [sum(x[f"RL:{t}"] for x in rs_) for t in SERIES if t != s]
            gl[f"{s}|{b}"] = dict(google_rl=sum(x["G_RL"] for x in rs_) / n, ours_fresh=sum(x[f"RL:{s}"] for x in rs_) / n,
                                  ours_stale_median=float(np.median(stale)) / n, ours_stale_best=min(stale) / n,
                                  google_si=sum(x["G_SI"] for x in rs_) / n, ours_si=sum(x["SI"] for x in rs_) / n,
                                  anomalous=(s, "d3_at_q7_5", b) in anom_series)
    out["c_google_q7_5"] = gl

    # (d) own-hour decode with the large mechanisms capped at CAP, every anomalous series prior
    jobs = [(s, p, b, r) for (s, p, b) in anom_series for r in C3.EVAL_R]
    jobs.sort(key=lambda j: -(j[3] * (9 if dist(j[1]) == 5 else 1)))
    with ProcessPoolExecutor(C3.N_WORKERS) as ex:
        dec = list(ex.map(_capped, jobs, chunksize=1))
    for x in dec:
        c = runs[(x["sample"], x["patch"], x["basis"], x["r"])]
        x["cache_fresh"], x["google_rl"] = c[f"RL:{x['sample']}"], c["G_RL"]
        x["reproduces_cache"] = x["orig"] == x["cache_fresh"]
    out["d_capped"] = dec
    print("capped decodes", len(dec), "all reproduce cache:", all(x["reproduces_cache"] for x in dec), flush=True)

    (RES / "posthoc.json").write_text(json.dumps(out, indent=1, default=float))
    print("wrote", RES / "posthoc.json")


if __name__ == "__main__":
    main()
