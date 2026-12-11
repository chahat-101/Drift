"""C3 analysis pipeline: logical cost of an old noise model on the 72Q 15-hour series (v3/prereg/c3_prereg.md).

Subcommands (results in v3/results/c3/, per-job decode caches in ~/data/google_qec/c3_cache/; finished
outputs and cached jobs are skipped, so every step is resumable):
  dev      section 6 check 3: full pipeline on dev samples 00-04 (5 x 5), all six CF settings; writes the
           chosen CF settings to results/c3/cf_settings.json
  check1   section 6 check 1: H1/H2 statistics on synthetic 16 x 16 error matrices (no decoding)
  check1x  SUPPLEMENTARY (not in the prereg): check 1 with extra cell noise at the dev residual SD
  smoke    section 6 check 2: end-to-end Stim simulation, 3 repeats with drift, 3 without
  confirm  step 4: the series 05-20. Refuses unless this file and cf_settings.json are committed.

Access rule: observable flips, Google predictions and detection events of samples 05-20 are only read when
`confirm` has passed its checks (guard()). Every other command touches dev samples or simulated data only.

Arms (prereg section 3); decoder for all: PyMatching 2.4.0 correlated matching on Google's DEM structure.
  RL(t)  Google's RL prior of sample t;  SI  the si1000 prior;
  CF     calibration-free: per run, leave-one-block-out (estimate from the other 9 blocks, decode the 10th).
         Estimator = v1 WindowDEM pairwise formula (baselines.py:101) on the matching-graph edges of the SI
         template. Target per graph element = estimate shrunk toward SI in log space with weight lambda.
         Mapped back onto every DEM mechanism ("residual" mapping, which keeps Google's hyperedge
         decomposition, so the arm runs in correlated mode): each hyperedge mechanism = SI probability x the
         smallest (1 - lambda)-shrunk factor estimate / SI among its component edges; each single-edge
         mechanism is then set so that every graph element's merged probability equals its target.
         The mapping was chosen on synthetic data with known truth (geometric-mean and min-factor mappings
         were worse), before any CF decoding of dev data. Settings chosen on dev: pool (average the
         estimates of bulk elements equivalent in time) and lambda.
  CF-r13 (exploratory): pooled estimate from the sample's own r = 13 detection events, transferred to the
         evaluation runs by edge class.
Seed: every random stream derives from np.random.SeedSequence([20261211, <step id>, ...]).
Run from ~/drift/v3:  OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/c3_analysis.py <cmd>
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pymatching
import stim
from scipy import stats as sst

SEED = 20261211
ROOT = Path.home() / "data/google_qec/72q/google_72Q_surface_code_d3_d5_set1"
CACHE = Path.home() / "data/google_qec/c3_cache"
OUT = Path(__file__).resolve().parents[1] / "results/c3"
PW_RL = "correlated_matching_decoder_with_rl_optimized_prior"
PW_SI = "correlated_matching_decoder_with_si1000_prior"
DEV = [f"sample_{i:02d}" for i in range(0, 5)]
SERIES = [f"sample_{i:02d}" for i in range(5, 21)]
PATCHES = ["d3_at_q3_5", "d3_at_q5_3", "d3_at_q5_5", "d3_at_q5_7", "d3_at_q7_5", "d5_at_q5_5"]
EVAL_R = [10, 30, 50, 70]          # 2 <= r <= 70, r = 13 excluded (prereg section 2)
NB, BS, SHOTS = 10, 5000, 50_000
CF_GRID = [(pool, lam) for pool in (False, True) for lam in (0.0, 0.25, 0.5)]
P_MIN, P_MAX = 1e-6, 0.45          # v1 WindowDEM clip for graph-edge estimates
PM_MIN = 1e-9                      # floor for mechanism probabilities
N_PERM, N_BOOT, ALPHA = 10_000, 2_000, 0.01
LATE_G = {"series": 8, "dev": 2}   # dev is 5 x 5: "late" scaled to half the largest gap (dev only)
N_WORKERS = 8
SMOKE_PATCHES = ["d3_at_q5_5", "d5_at_q5_5"]
# random-stream step ids
S_H1, S_H2, S_BOOT, S_CHECK1, S_SMOKE_WALK, S_SMOKE_PRIOR, S_SMOKE_SHOTS = 1, 2, 3, 10, 20, 21, 22

_CONFIRM = False


def seed_for(*ids):
    return int(np.random.SeedSequence([SEED, *ids]).generate_state(1)[0])


def rng_for(*ids):
    return np.random.default_rng([SEED, *ids])


def guard(sample):
    """Observable flips / predictions / detection events of a sample may be read for decoding only if it is a
    dev sample, or if `confirm` has passed its frozen-code checks."""
    if sample in DEV or (_CONFIRM and sample in SERIES):
        return
    raise PermissionError(f"refusing to read outcomes or decode {sample} outside the confirmatory run")


def run_dir(s, p, b, r):
    return ROOT / s / p / b / f"r{r:02d}"


def dist(patch):
    return int(patch[1])


# ------------------------------------------------------------- template ----

def _sig(c):
    """Spatial signature of a detector: its (x, y) pairs (time coordinates dropped)."""
    return tuple((c[i], c[i + 1]) for i in range(0, len(c), 3))


class Template:
    """Mechanism structure of one configuration (identical across samples and priors; feasibility note 2),
    SI probabilities, matching-graph elements (edges then boundary edges) and their time classes."""

    def __init__(self, patch, basis, r):
        path = run_dir("sample_00", patch, basis, r) / "decoding_results" / PW_SI / "error_model.dem"
        self.header, self.targets, p = [], [], []
        for line in path.read_text().splitlines():
            if line.startswith("error("):
                q, t = line[6:].split(")", 1)
                p.append(float(q))
                self.targets.append(t.strip())
            elif line.strip():
                self.header.append(line)
        self.p_si = np.array(p)
        dem = stim.DetectorErrorModel(self.text(self.p_si))
        self.n_det = dem.num_detectors
        m = pymatching.Matching.from_detector_error_model(dem)
        edges = m.edges()
        ed = [(u, v, a) for u, v, a in edges if v is not None]
        bd = [(u, a) for u, v, a in edges if v is None]
        self.eu = np.array([u for u, _, _ in ed], dtype=np.int64)
        self.ev = np.array([v for _, v, _ in ed], dtype=np.int64)
        self.bu = np.array([u for u, _ in bd], dtype=np.int64)
        self.n_e, self.n_b = len(ed), len(bd)
        self.p_elem_si = np.array([a["error_probability"] for *_, a in ed] + [a["error_probability"] for _, a in bd])
        eidx = {(min(u, v), max(u, v)): i for i, (u, v, _) in enumerate(ed)}
        bidx = {u: self.n_e + j for j, (u, _) in enumerate(bd)}
        ptr, comp = [0], []
        for t in self.targets:
            for part in t.split("^"):
                dets = [int(x[1:]) for x in part.split() if x[0] == "D"]
                if len(dets) == 2:
                    comp.append(eidx[(min(dets), max(dets))])
                elif len(dets) == 1:
                    comp.append(bidx[dets[0]])
                else:
                    assert not dets, t
            ptr.append(len(comp))
        self.ptr, self.comp = np.array(ptr), np.array(comp, dtype=np.int64)
        self.n_comp = np.diff(self.ptr)
        self.mech_of_comp = np.repeat(np.arange(len(self.targets)), self.n_comp)
        # time classes of graph elements
        co = dem.get_detector_coordinates()
        T = max(c[2] for c in co.values())
        layer = {k: ("F" if c[2] == 0 else "L" if c[2] == T else "I") for k, c in co.items()}
        tt = {k: c[2] for k, c in co.items()}
        sig = {k: _sig(c) for k, c in co.items()}
        keys, bulk = [], []
        for u, v in zip(self.eu, self.ev):
            a, b2 = sorted((int(u), int(v)), key=lambda k: (tt[k], sig[k]))
            ls = {layer[a], layer[b2]}
            if ls == {"I"}:
                keys.append(("E", "I", sig[a], sig[b2], tt[b2] - tt[a]))
                bulk.append(True)
            elif "F" in ls:
                keys.append(("E", "F", sig[a], sig[b2], tt[a], tt[b2]))
                bulk.append(False)
            else:
                keys.append(("E", "L", sig[a], sig[b2], T - tt[a], T - tt[b2]))
                bulk.append(False)
        for u in self.bu:
            u = int(u)
            if layer[u] == "I":
                keys.append(("B", "I", sig[u]))
                bulk.append(True)
            else:
                keys.append(("B", layer[u], sig[u], tt[u] if layer[u] == "F" else T - tt[u]))
                bulk.append(False)
        self.keys, self.bulk = keys, np.array(bulk)
        uk = {}
        self.cls = np.array([uk.setdefault(k, len(uk)) for k in keys])
        self.n_cls = len(uk)

    def text(self, probs):
        lines = [f"error({p:.9g}) {t}" for p, t in zip(probs, self.targets)]
        return "\n".join(self.header + lines)

    def matching(self, probs):
        dem = stim.DetectorErrorModel(self.text(probs))
        assert dem.num_detectors == self.n_det
        return pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)

    def mech_probs(self, p_elem, lam):
        """Residual mapping of graph-element estimates onto mechanisms, shrunk toward SI with weight lam
        (log space). Hyperedges: SI x smallest component factor; single-edge mechanisms: fill each element's
        merged probability up to its target (shared in proportion to SI's log(1 - 2p))."""
        n_el = self.n_e + self.n_b
        lf = (1 - lam) * np.log(np.clip(p_elem, 1e-12, None) / self.p_elem_si)
        target = np.clip(self.p_elem_si * np.exp(lf), 0.0, 0.499)
        mn = np.full(len(self.targets), np.inf)
        np.minimum.at(mn, self.mech_of_comp, lf[self.comp])
        pm = np.clip(self.p_si * np.exp(np.where(np.isfinite(mn), mn, 0.0)), PM_MIN, P_MAX)
        single = self.n_comp == 1
        multi_c = np.repeat(~single, self.n_comp)
        q_multi = np.zeros(n_el)
        np.add.at(q_multi, self.comp[multi_c], np.log1p(-2 * pm[self.mech_of_comp[multi_c]]))
        need = np.log1p(-2 * target) - q_multi            # log(1 - 2p) the single-edge mechanisms supply
        sc = np.repeat(single, self.n_comp)
        el, mi = self.comp[sc], self.mech_of_comp[sc]
        w = np.log1p(-2 * self.p_si[mi])
        wsum = np.zeros(n_el)
        np.add.at(wsum, el, w)
        share = np.minimum(need[el], -1e-12) * w / wsum[el]
        pm[mi] = np.clip(0.5 * (1 - np.exp(share)), PM_MIN, P_MAX)
        return pm

    def pooled(self, p_elem):
        """Average the estimates of bulk elements within each time class (non-bulk elements unchanged)."""
        out = p_elem.copy()
        m = self.bulk
        tot = np.bincount(self.cls[m], weights=p_elem[m], minlength=self.n_cls)
        cnt = np.bincount(self.cls[m], minlength=self.n_cls)
        out[m] = tot[self.cls[m]] / cnt[self.cls[m]]
        return out


# ------------------------------------------------------- CF estimator ----

def pairwise_estimate(mu, xy, eu, ev, bu, n_det, pool_fn=None):
    """v1 WindowDEM.estimate (baselines.py:101-118) written on moments: mu = detector rates, xy = joint
    rates at the graph edges. Optional pooling of edge estimates before the boundary step."""
    mu_u, mu_v = mu[eu], mu[ev]
    num = 4.0 * (xy - mu_u * mu_v)
    den = 1.0 - 2.0 * mu_u - 2.0 * mu_v + 4.0 * xy
    inside = np.clip(1.0 - num / np.where(np.abs(den) < 1e-12, 1e-12, den), 0.0, 1.0)
    p_edge = np.clip(0.5 - 0.5 * np.sqrt(inside), P_MIN, P_MAX)
    if pool_fn is not None:
        p_edge = pool_fn(p_edge)
    prod = np.ones(n_det)
    np.multiply.at(prod, eu, 1 - 2 * p_edge)
    np.multiply.at(prod, ev, 1 - 2 * p_edge)
    ratio = (1 - 2 * mu[bu]) / np.maximum(prod[bu], 1e-12)
    p_bound = np.clip(0.5 * (1 - ratio), P_MIN, P_MAX)
    return p_edge, p_bound


def block_moments(tpl, det):
    """Per block: detector counts [NB, n_det] and edge co-occurrence counts [NB, n_e]."""
    c1 = np.zeros((NB, tpl.n_det))
    c2 = np.zeros((NB, tpl.n_e))
    for b in range(NB):
        X = det[b * BS:(b + 1) * BS]
        c1[b] = X.sum(0)
        c2[b] = (X[:, tpl.eu] & X[:, tpl.ev]).sum(0)
    return c1, c2


def cf_elem_probs(tpl, c1, c2, n, pool):
    """Graph-element probabilities from summed moments (n shots)."""
    mu, xy = c1 / n, c2 / n
    if pool:
        pe, pb = pairwise_estimate(mu, xy, tpl.eu, tpl.ev, tpl.bu, tpl.n_det,
                                   pool_fn=lambda pe: tpl.pooled(np.concatenate([pe, np.ones(tpl.n_b)]))[:tpl.n_e])
        full = tpl.pooled(np.concatenate([pe, pb]))
    else:
        pe, pb = pairwise_estimate(mu, xy, tpl.eu, tpl.ev, tpl.bu, tpl.n_det)
        full = np.concatenate([pe, pb])
    return full


def decode_cf(tpl, det, settings):
    """Leave-one-block-out CF decode. Returns {setting: predictions [SHOTS] bool}."""
    c1, c2 = block_moments(tpl, det)
    T1, T2 = c1.sum(0), c2.sum(0)
    out = {s: np.zeros(len(det), bool) for s in settings}
    for b in range(NB):
        sl = slice(b * BS, (b + 1) * BS)
        for pool in sorted({p for p, _ in settings}):
            pel = cf_elem_probs(tpl, T1 - c1[b], T2 - c2[b], SHOTS - BS, pool)
            for (pp, lam) in settings:
                if pp != pool:
                    continue
                m = tpl.matching(tpl.mech_probs(pel, lam))
                out[(pp, lam)][sl] = m.decode_batch(det[sl], enable_correlations=True)[:, 0]
    return out


def class_estimates(tpl, det):
    """Pooled class -> probability map from all shots of a run (for CF-r13)."""
    c1, c2 = block_moments(tpl, det)
    full = cf_elem_probs(tpl, c1.sum(0), c2.sum(0), len(det), pool=True)
    return {k: full[i] for i, k in enumerate(tpl.keys)}


def transfer(tpl, cmap):
    """Element probabilities for tpl from a class map; classes missing in the source keep SI."""
    return np.array([cmap.get(k, p) for k, p in zip(tpl.keys, tpl.p_elem_si)])


# ------------------------------------------------------------- decode jobs ----

def load_prior(tpl, path):
    """Probabilities of a prior DEM, asserting it has exactly the template's mechanism list."""
    probs, targets = [], []
    for line in path.read_text().splitlines():
        if line.startswith("error("):
            q, t = line[6:].split(")", 1)
            probs.append(float(q))
            targets.append(t.strip())
    assert targets == tpl.targets, f"mechanism list differs: {path}"
    return np.array(probs)


def _packed(err):
    return np.packbits(err)


def decode_job(job):
    """One run: decode its 50,000 shots with every arm. Real data (job['src'] == 'real') or simulated."""
    key = job["key"]
    f = CACHE / job["cache"] / f"{key}.npz"
    if f.exists():
        return key
    s, p, b, r = job["sample"], job["patch"], job["basis"], job["rounds"]
    tpl = Template(p, b, r)
    if job["src"] == "real":
        guard(s)
        rd = run_dir(s, p, b, r)
        det = stim.read_shot_data_file(path=str(rd / "detection_events.b8"), format="b8",
                                       num_detectors=tpl.n_det)
        obs = stim.read_shot_data_file(path=str(rd / "obs_flips_actual.b8"), format="b8",
                                       num_detectors=1)[:, 0]
        priors = {t: load_prior(tpl, run_dir(t, p, b, r) / "decoding_results" / PW_RL / "error_model.dem")
                  for t in job["priors"]}
    else:
        det, obs, priors = simulate(job, tpl)
    errs = {}
    for t, pr in priors.items():
        m = tpl.matching(pr)
        errs[f"RL:{t}"] = m.decode_batch(det, enable_correlations=True)[:, 0] != obs
    errs["SI"] = tpl.matching(tpl.p_si).decode_batch(det, enable_correlations=True)[:, 0] != obs
    settings = [tuple(x) for x in job["cf"]]
    for st, pred in decode_cf(tpl, det, settings).items():
        errs[f"CF:{int(st[0])}:{st[1]}"] = pred != obs
    if job.get("cf_r13"):
        rd13 = run_dir(s, p, b, 13)
        tpl13 = Template(p, b, 13)
        guard(s)
        det13 = stim.read_shot_data_file(path=str(rd13 / "detection_events.b8"), format="b8",
                                         num_detectors=tpl13.n_det)
        pel = transfer(tpl, class_estimates(tpl13, det13))
        for lam in job["cf_r13"]:
            errs[f"CFr13:{lam}"] = tpl.matching(tpl.mech_probs(pel, lam)).decode_batch(
                det, enable_correlations=True)[:, 0] != obs
    if job.get("google"):
        for tag, pw in (("G_RL", PW_RL), ("G_SI", PW_SI)):
            g = stim.read_shot_data_file(path=str(run_dir(s, p, b, r) / "decoding_results" / pw /
                                                  "obs_flips_predicted.b8"), format="b8", num_detectors=1)[:, 0]
            errs[tag] = g != obs
    names = sorted(errs)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez(tmp, names=np.array(names), counts=np.array([int(errs[n].sum()) for n in names]),
             bits=np.stack([_packed(errs[n]) for n in names]))
    tmp.replace(f)
    return key


def run_jobs(jobs):
    todo = [j for j in jobs if not (CACHE / j["cache"] / f"{j['key']}.npz").exists()]
    todo.sort(key=lambda j: -(j["rounds"] * (9 if dist(j["patch"]) == 5 else 1)))   # big first
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(N_WORKERS) as ex:
            for i, _ in enumerate(ex.map(decode_job, todo, chunksize=1)):
                if (i + 1) % 25 == 0 or i + 1 == len(todo):
                    print(f"  {i + 1}/{len(todo)} jobs, {time.time() - t0:.0f}s", flush=True)
    res = {}
    for j in jobs:
        z = np.load(CACHE / j["cache"] / f"{j['key']}.npz")
        res[j["key"]] = dict(job=j, counts=dict(zip(z["names"].tolist(), z["counts"].tolist())),
                             bits=dict(zip(z["names"].tolist(), z["bits"])))
    return res


def jobs_for(samples, priors, cache, cf, cf_r13=None, google=False, src="real", patches=PATCHES, extra=None):
    out = []
    for s in samples:
        for p in patches:
            for b in ("X", "Z"):
                for r in EVAL_R:
                    j = dict(key=f"{s}__{p}__{b}__r{r:02d}", cache=cache, sample=s, patch=p, basis=b, rounds=r,
                             priors=list(priors), cf=[list(x) for x in cf], cf_r13=cf_r13, google=google, src=src)
                    if extra:
                        j.update(extra)
                    out.append(j)
    return out


# --------------------------------------------------------------- statistics ----

def assemble(res, samples, d):
    """E [S, S] (rows: decoded sample, cols: prior sample), per-arm row totals, McNemar counts SI vs fresh."""
    S = len(samples)
    E = np.zeros((S, S))
    arms = {}
    b_si_fresh = c_si_fresh = 0
    for v in res.values():
        j = v["job"]
        if dist(j["patch"]) != d:
            continue
        i = samples.index(j["sample"])
        for k, n in v["counts"].items():
            if k.startswith("RL:"):
                E[i, samples.index(k[3:])] += n
            else:
                arms.setdefault(k, np.zeros(S))[i] += n
        si = np.unpackbits(v["bits"]["SI"])[:SHOTS].astype(bool)
        fr = np.unpackbits(v["bits"][f"RL:{j['sample']}"])[:SHOTS].astype(bool)
        b_si_fresh += int(np.sum(si & ~fr))
        c_si_fresh += int(np.sum(~si & fr))
    return E, arms, (b_si_fresh, c_si_fresh)


def h1_test(E, rng, n_perm=N_PERM):
    S = len(E)
    rows = E.sum(1)
    T = float(np.sum((rows - np.diag(E)) / (S - 1) - np.diag(E)))
    perms = np.argsort(rng.random((n_perm, S)), axis=1)
    diag_p = E[np.arange(S)[None, :], perms].sum(1)
    Tp = rows.sum() / (S - 1) - S / (S - 1) * diag_p
    return T, float((1 + np.sum(Tp >= T)) / (n_perm + 1))


def _h2_design(S):
    """Off-diagonal cells and the residual-maker of row + column dummies (Frisch-Waugh for beta)."""
    ii, jj = np.where(~np.eye(S, dtype=bool))
    X = np.zeros((len(ii), 2 * S - 1))
    X[np.arange(len(ii)), ii] = 1
    sel = jj > 0
    X[np.arange(len(ii))[sel], S + jj[sel] - 1] = 1
    M = np.eye(len(ii)) - X @ np.linalg.pinv(X)
    return ii, jj, M


_DESIGN = {}


def h2_test(E, rng, n_perm=N_PERM):
    S = len(E)
    if S not in _DESIGN:
        _DESIGN[S] = _h2_design(S)
    ii, jj, M = _DESIGN[S]
    y = np.log(E[ii, jj])
    g = np.abs(ii - jj).astype(float)
    My = M @ y
    beta = float(g @ My / (g @ M @ g))
    perms = np.argsort(rng.random((n_perm, S)), axis=1)
    pos = np.argsort(perms, axis=1)                    # pos[k, s] = permuted time index of sample s
    G = np.abs(pos[:, ii] - pos[:, jj]).astype(float)  # [P, K]
    MG = G @ M
    bp = (MG @ y) / np.einsum("pk,pk->p", MG, G)
    return beta, float((1 + np.sum(bp >= beta)) / (n_perm + 1))


def mcnemar(b, c):
    n = b + c
    p = sst.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue if n else 1.0
    return dict(si_wrong_fresh_right=b, si_right_fresh_wrong=c, p=float(p), fresh_fewer=b > c)


def row_parts(E, si, cf, late_g):
    S = len(E)
    fresh = np.diag(E).copy()
    g = np.abs(np.arange(S)[:, None] - np.arange(S)[None, :])
    late = np.array([E[s, g[s] >= late_g].mean() for s in range(S)])
    ratio = E / fresh[:, None] - 1
    curve_sum = np.array([[ratio[s, g[s] == k].sum() for k in range(S)] for s in range(S)])
    curve_cnt = np.array([[np.sum(g[s] == k) for k in range(S)] for s in range(S)])
    past = np.tril(np.ones((S, S), bool), -1)
    past_sum = np.array([[ratio[s, (g[s] == k) & past[s]].sum() for k in range(S)] for s in range(S)])
    past_cnt = np.array([[np.sum((g[s] == k) & past[s]) for k in range(S)] for s in range(S)])
    return dict(fresh=fresh, late=late, si=si, cf=cf, cs=curve_sum, cc=curve_cnt, ps=past_sum, pc=past_cnt)


def summaries(rp, idx, c0):
    f, l, si, cf = rp["fresh"][idx], rp["late"][idx], rp["si"][idx], rp["cf"][idx]
    G = float(np.sum(si - f))
    lost = float(np.sum(l - f))
    D = float(np.sum(l - cf))
    cs, cc = rp["cs"][idx].sum(0), rp["cc"][idx].sum(0)
    ps, pc = rp["ps"][idx].sum(0), rp["pc"][idx].sum(0)
    return dict(G=G, lost_late=lost, rho_late=lost / G if (c0 and G != 0) else None, D_cf=D,
                kappa=D / lost if lost != 0 else None,
                curve=np.where(cc > 0, cs / np.maximum(cc, 1), np.nan),
                past_curve=np.where(pc > 0, ps / np.maximum(pc, 1), np.nan))


def matrix_stats(E, si, cf, mc, late_g, step, n_perm=N_PERM, n_boot=N_BOOT):
    """Sections 4-5 for one distance. E [S, S]; si, cf [S]; mc = (b, c) McNemar counts SI vs fresh."""
    S = len(E)
    T, p1 = h1_test(E, rng_for(S_H1, step), n_perm)
    beta, p2 = h2_test(E, rng_for(S_H2, step), n_perm)
    c0 = mcnemar(*mc)
    c0_ok = c0["p"] < ALPHA and c0["fresh_fewer"]
    rp = row_parts(E, si, cf, late_g)
    point = summaries(rp, np.arange(S), c0_ok)
    rng = rng_for(S_BOOT, step)
    boots = [summaries(rp, rng.integers(0, S, S), c0_ok) for _ in range(n_boot)]

    def ci(k):
        v = np.array([b[k] for b in boots if b[k] is not None], float)
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None

    curve_b = np.array([b["curve"] for b in boots])
    past_b = np.array([b["past_curve"] for b in boots])
    rho_ci, dcf_ci = ci("rho_late"), ci("D_cf")
    h1, h2 = p1 < ALPHA, p2 < ALPHA
    h3 = bool((h1 or h2) and c0_ok and rho_ci is not None and rho_ci[0] > 0.20)
    h4 = bool(dcf_ci[0] > 0)
    label = None
    if not (h1 or h2) and rho_ci is not None:
        label = "negligible" if rho_ci[1] < 0.10 else "inconclusive"
    return dict(
        S=S, late_g=late_g, E=E.tolist(), E_SI=si.tolist(), E_CF=cf.tolist(),
        T_fresh=T, p_H1=p1, beta=beta, p_H2=p2, C0=c0,
        G=point["G"], lost_late=point["lost_late"], rho_late=point["rho_late"], rho_late_ci95=rho_ci,
        D_cf=point["D_cf"], D_cf_ci95=dcf_ci, kappa=point["kappa"], kappa_ci95=ci("kappa"),
        staleness_curve=[None if np.isnan(x) else float(x) for x in point["curve"]],
        staleness_curve_ci95=[[float(np.nanpercentile(curve_b[:, k], 2.5)), float(np.nanpercentile(curve_b[:, k], 97.5))]
                              if np.isfinite(curve_b[:, k]).any() else None for k in range(S)],
        past_only_curve=[None if np.isnan(x) else float(x) for x in point["past_curve"]],
        past_only_curve_ci95=[[float(np.nanpercentile(past_b[:, k], 2.5)), float(np.nanpercentile(past_b[:, k], 97.5))]
                              if np.isfinite(past_b[:, k]).any() else None for k in range(S)],
        decision=dict(C0=bool(c0_ok), H1=bool(h1), H2=bool(h2), H3=h3, H4=h4, null_label=label))


def split_curves(res, samples, d, by):
    """Exploratory: staleness curve (point estimates) by patch, basis or round count."""
    groups = {}
    for v in res.values():
        j = v["job"]
        if dist(j["patch"]) == d:
            groups.setdefault(j[by], []).append(v)
    out = {}
    S = len(samples)
    g = np.abs(np.arange(S)[:, None] - np.arange(S)[None, :])
    for key, vs in groups.items():
        E = np.zeros((S, S))
        for v in vs:
            i = samples.index(v["job"]["sample"])
            for k, n in v["counts"].items():
                if k.startswith("RL:"):
                    E[i, samples.index(k[3:])] += n
        ratio = E / np.diag(E)[:, None] - 1
        out[str(key)] = [float(ratio[g == k].mean()) for k in range(S)]
    return out


# ----------------------------------------------------------- commands ----

def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1))
    print(f"wrote {OUT / name}", flush=True)


def done(name):
    if (OUT / name).exists():
        print(f"skip: {OUT / name} exists")
        return True
    return False


def cmd_dev():
    """Check 3: dev 5 x 5, all CF settings, CF-r13 for each lambda; choose CF settings per distance."""
    if done("dev_main.json"):
        return
    t0 = time.time()
    res = run_jobs(jobs_for(DEV, DEV, "dev", CF_GRID, cf_r13=[0.0, 0.25, 0.5], google=True))
    out = dict(samples=DEV, seconds=None, cf_grid=[list(x) for x in CF_GRID])
    chosen = {}
    for d in (3, 5):
        E, arms, mc = assemble(res, DEV, d)
        tot = {f"{int(p)}:{l}": float(arms[f"CF:{int(p)}:{l}"].sum()) for p, l in CF_GRID}
        best = min(tot, key=tot.get)
        chosen[d] = dict(pool=bool(int(best.split(":")[0])), lam=float(best.split(":")[1]))
        cf = arms[f"CF:{best}"]
        st = matrix_stats(E, arms["SI"], cf, mc, LATE_G["dev"], step=100 + d)
        st["cf_totals"] = tot
        st["other_arms"] = {k: v.tolist() for k, v in arms.items()}
        st["chosen_cf"] = chosen[d]
        out[f"d{d}"] = st
    out["seconds"] = time.time() - t0
    save("dev_main.json", out)
    save("cf_settings.json", dict(chosen={f"d{d}": v for d, v in chosen.items()},
                                  rule="lowest total dev logical errors (samples 00-04, all evaluation runs), per distance",
                                  grid=[list(x) for x in CF_GRID]))


def dev_spreads():
    """Row/column effect SDs, residual SD and mean error level of the dev 5 x 5 matrices (for check 1)."""
    dm = json.loads((OUT / "dev_main.json").read_text())
    out = {}
    for d in (3, 5):
        E = np.array(dm[f"d{d}"]["E"])
        L = np.log(E)
        a = L.mean(1) - L.mean()
        b = L.mean(0) - L.mean()
        resid = L - L.mean(1, keepdims=True) - L.mean(0, keepdims=True) + L.mean()
        out[d] = dict(level=float(E.mean()), sd_row=float(a.std(ddof=1)), sd_col=float(b.std(ddof=1)),
                      sd_resid=float(np.sqrt((resid ** 2).sum() / 16)), poisson_sd_log=float(1 / np.sqrt(E.mean())))
    return out


def synth_matrix(rng, S, prm, own=0.0, slope=0.0, inter=0.0):
    a = rng.normal(0, prm["sd_row"], S)
    b = rng.normal(0, prm["sd_col"], S)
    g = np.abs(np.arange(S)[:, None] - np.arange(S)[None, :])
    logmu = np.log(prm["level"]) + a[:, None] + b[None, :] + slope * g + np.log(1 - own) * np.eye(S)
    if inter > 0:                     # supplementary only (check1x); no extra draws when inter == 0
        logmu = logmu + rng.normal(0, inter, (S, S))
    return rng.poisson(np.exp(logmu)).astype(float)


def _check1_part(args):
    d, prm, kind, size, n_mat, inter = args
    rng = rng_for(S_CHECK1 + (1 if inter else 0), d, ["null", "own", "slope"].index(kind), int(round(size * 10000)))
    p1s, p2s = [], []
    for k in range(n_mat):
        E = synth_matrix(rng, 16, prm, own=size if kind == "own" else 0.0, slope=size if kind == "slope" else 0.0,
                         inter=prm["sd_resid"] if inter else 0.0)
        p1s.append(h1_test(E, rng)[1])
        p2s.append(h2_test(E, rng)[1])
    return d, kind, size, p1s, p2s


def cmd_check1(inter=False):
    """Check 1. inter=True: SUPPLEMENTARY variant (not in the prereg) adding independent log-normal cell
    noise at the dev residual SD, to show power when the matrices are noisier than Poisson."""
    name = "check1_supp_interaction.json" if inter else "check1.json"
    if done(name):
        return
    t0 = time.time()
    prm = dev_spreads()
    parts = []
    for d in (3, 5):
        parts.append((d, prm[d], "null", 0.0, 1000, inter))
        for own in (0.01, 0.02, 0.05, 0.10):
            parts.append((d, prm[d], "own", own, 200, inter))
        for sl in (0.001, 0.003, 0.01):
            parts.append((d, prm[d], "slope", sl, 200, inter))
    with ProcessPoolExecutor(N_WORKERS) as ex:
        outs = list(ex.map(_check1_part, parts))
    res = dict(params={f"d{d}": v for d, v in prm.items()}, n_perm=N_PERM,
               supplementary_interaction_noise=bool(inter))
    for d, kind, size, p1s, p2s in outs:
        p1, p2 = np.array(p1s), np.array(p2s)
        e = dict(n=len(p1), rej_H1=float(np.mean(p1 < ALPHA)), rej_H2=float(np.mean(p2 < ALPHA)))
        if kind == "null":
            e.update(ks_p_H1=float(sst.kstest(p1, "uniform").pvalue), ks_p_H2=float(sst.kstest(p2, "uniform").pvalue))
            e["pass"] = bool(e["ks_p_H1"] > 0.01 and e["ks_p_H2"] > 0.01 and
                             0.003 <= e["rej_H1"] <= 0.02 and 0.003 <= e["rej_H2"] <= 0.02)
        res.setdefault(f"d{d}", {})[f"{kind}={size}"] = e
    for d in (3, 5):
        r = res[f"d{d}"]
        r["pass_large_effects"] = bool(r["own=0.1"]["rej_H1"] >= 0.95 and r["slope=0.01"]["rej_H2"] >= 0.95)
        r["pass"] = bool(r["null=0.0"]["pass"] and r["pass_large_effects"])
    res["seconds"] = time.time() - t0
    save(name, res)


# --------------------------------------------------------------- smoke ----

def _rl_dev_probs(tpl, p, b, r):
    return load_prior(tpl, run_dir("sample_00", p, b, r) / "decoding_results" / PW_RL / "error_model.dem")


def simulate(job, tpl):
    """Check 2: true model of sample s = dev RL prior (sample_00) x exp(log random walk); fitted priors of
    every sample t = true_t x lognormal(0, 0.35); shots sampled from true_s with Stim."""
    rep, drift = job["rep"], job["drift"]
    p, b, r = job["patch"], job["basis"], job["rounds"]
    cfg = PATCHES.index(p) * 100 + (0 if b == "X" else 50) + r
    base = _rl_dev_probs(tpl, p, b, r)
    K = len(base)
    rw = rng_for(S_SMOKE_WALK, rep, cfg)
    steps = rw.normal(0.0, 0.20 / np.sqrt(15), (15, K)) if drift else np.zeros((15, K))
    walk = np.vstack([np.zeros(K), np.cumsum(steps, axis=0)])          # [16, K]
    true = np.clip(base[None, :] * np.exp(walk), PM_MIN, P_MAX)
    priors = {}
    for ti, t in enumerate(job["priors"]):
        rp = rng_for(S_SMOKE_PRIOR, rep, cfg, ti)
        priors[t] = np.clip(true[ti] * np.exp(rp.normal(0.0, 0.35, K)), PM_MIN, P_MAX)
    si_ = SERIES.index(job["sample"])
    dem = stim.DetectorErrorModel(tpl.text(true[si_]))
    det, obs, _ = dem.compile_sampler(seed=seed_for(S_SMOKE_SHOTS, rep, cfg, si_)).sample(SHOTS)
    return det, obs[:, 0], priors


def cmd_smoke():
    chosen = json.loads((OUT / "cf_settings.json").read_text())["chosen"]
    cf = sorted({(v["pool"], v["lam"]) for v in chosen.values()})
    for rep in range(6):
        drift = rep < 3
        name = f"smoke_rep{rep}.json"
        if done(name):
            continue
        t0 = time.time()
        print(f"smoke repeat {rep} (drift={drift})", flush=True)
        # sample labels follow SERIES only as 16 time-point names; no series file is read (src = 'sim')
        res = run_jobs(jobs_for(SERIES, SERIES, f"smoke{rep}", cf, src="sim", patches=SMOKE_PATCHES,
                                extra=dict(rep=rep, drift=drift)))
        out = dict(rep=rep, drift=drift, patches=SMOKE_PATCHES)
        for d in (3, 5):
            E, arms, mc = assemble(res, SERIES, d)
            c = chosen[f"d{d}"]
            st = matrix_stats(E, arms["SI"], arms[f"CF:{int(c['pool'])}:{c['lam']}"], mc, LATE_G["series"],
                              step=200 + 10 * rep + d)
            out[f"d{d}"] = st
        out["seconds"] = time.time() - t0
        save(name, out)


# ------------------------------------------------------------- confirm ----

def cmd_confirm():
    global _CONFIRM
    here = Path(__file__).resolve()
    files = [here, OUT / "cf_settings.json"]
    dirty = subprocess.run(["git", "status", "--porcelain", *map(str, files)], capture_output=True, text=True,
                           cwd=here.parent).stdout.strip()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", *map(str, files)], capture_output=True,
                             text=True, cwd=here.parent).returncode == 0
    if dirty or not tracked:
        sys.exit(f"refusing: pipeline code and cf_settings.json must be committed and unchanged\n{dirty}")
    _CONFIRM = True
    if done("confirm_main.json"):
        return
    t0 = time.time()
    chosen = json.loads((OUT / "cf_settings.json").read_text())["chosen"]
    cf = sorted({(v["pool"], v["lam"]) for v in chosen.values()})
    lam_r13 = sorted({v["lam"] for v in chosen.values()})
    res = run_jobs(jobs_for(SERIES, SERIES, "confirm", cf, cf_r13=lam_r13, google=True))
    out = dict(samples=SERIES, cf_settings=chosen)
    for d in (3, 5):
        E, arms, mc = assemble(res, SERIES, d)
        c = chosen[f"d{d}"]
        st = matrix_stats(E, arms["SI"], arms[f"CF:{int(c['pool'])}:{c['lam']}"], mc, LATE_G["series"],
                          step=300 + d)
        st["exploratory"] = dict(
            curve_by_patch=split_curves(res, SERIES, d, "patch"),
            curve_by_basis=split_curves(res, SERIES, d, "basis"),
            curve_by_rounds=split_curves(res, SERIES, d, "rounds"),
            other_arms={k: v.tolist() for k, v in arms.items()})
        c2 = json.loads((OUT.parent / "c2/confirm_main.json").read_text())[f"d{d}"]["exploratory"]["staleness"]
        st["exploratory"]["c2_rate_staleness_R"] = {x["L"]: x["R"] for x in c2}
        out[f"d{d}"] = st
    out["seconds"] = time.time() - t0
    save("confirm_main.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "check1", "check1x", "smoke", "confirm"])
    {"dev": cmd_dev, "check1": cmd_check1, "check1x": lambda: cmd_check1(inter=True), "smoke": cmd_smoke,
     "confirm": cmd_confirm}[ap.parse_args().cmd]()
