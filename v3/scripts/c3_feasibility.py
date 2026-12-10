"""C3 feasibility checks on 72Q set1 (decoding priors and logical outcomes). No decoding of the series.

  dems       inventory of obs_flips_actual.b8 + both DEM pathways for all 3,780 runs (sizes only for the
             series), DEM structure and probability comparison across samples, detector counts, hyperedges.
             NO decoding, NO observable flips read for samples 05-20.
  devdecode  dev samples 00-04 only: PyMatching with each run's own DEMs vs Google's obs_flips_predicted
             (sanity check), decode timing, and v1 WindowDEM reweighting of the real DEM.
             Refuses any non-dev sample.

  .venv/bin/python -I scripts/c3_feasibility.py dems|devdecode
Outputs: v3/results/c3/feas_dems.json, feas_devdecode.json
"""
import hashlib
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pymatching
import stim

ROOT = Path.home() / "data/google_qec/72q/google_72Q_surface_code_d3_d5_set1"
OUT = Path(__file__).resolve().parents[1] / "results/c3"
REPO = Path(__file__).resolve().parents[2]
PW = {"rl": "correlated_matching_decoder_with_rl_optimized_prior",
      "si": "correlated_matching_decoder_with_si1000_prior"}
SAMPLES = [f"sample_{i:02d}" for i in range(21)]
DEV = SAMPLES[:5]
SERIES = SAMPLES[5:]
PATCHES = ["d3_at_q3_5", "d3_at_q5_3", "d3_at_q5_5", "d3_at_q5_7", "d3_at_q7_5", "d5_at_q5_5"]
ROUNDS = [1, 10, 13, 30, 50, 70, 90, 110, 130, 150, 170, 190, 210, 230, 250]
LINE = re.compile(r"^error\(([^)]*)\)(.*)$")


def run_dir(s, p, b, r):
    return ROOT / s / p / b / f"r{r:02d}"


def parse_dem(path):
    """(probabilities, structure strings, sha1, n non-error lines) of a flat DEM text file."""
    raw = path.read_bytes()
    probs, struct, other = [], [], 0
    for line in raw.decode().splitlines():
        m = LINE.match(line)
        if m:
            probs.append(float(m.group(1)))
            struct.append(m.group(2).strip())
        elif line.strip():
            other += 1
    return np.array(probs), struct, hashlib.sha1(raw).hexdigest(), other


def struct_info(struct):
    """Detector / observable usage and hyperedge counts from structure strings."""
    max_det, obs, n_dec, n_gt2, max_comp = -1, set(), 0, 0, 0
    for st in struct:
        toks = st.split()
        dets = [int(t[1:]) for t in toks if t[0] == "D"]
        obs.update(t for t in toks if t[0] == "L")
        if dets:
            max_det = max(max_det, max(dets))
        if "^" in toks:
            n_dec += 1
        if len(dets) > 2:
            n_gt2 += 1
        comps = st.split("^")
        max_comp = max(max_comp, max(sum(t[0] == "D" for t in c.split()) for c in comps))
    return dict(n_det_dem=max_det + 1, observables=sorted(obs), n_decomposed=n_dec,
                n_more_than_2_dets=n_gt2, max_dets_per_component=max_comp)


def _config(args):
    p, b, r = args
    d = int(p[1])
    rl, si = {}, {}
    for s in SAMPLES:
        rd = run_dir(s, p, b, r) / "decoding_results"
        rl[s] = parse_dem(rd / PW["rl"] / "error_model.dem")
        si[s] = parse_dem(rd / PW["si"] / "error_model.dem")
    ref_struct = si["sample_00"][1]
    out = dict(patch=p, basis=b, rounds=r, distance=d, n_mech=len(ref_struct),
               si_identical=len({si[s][2] for s in SAMPLES}) == 1,
               rl_distinct_files=len({rl[s][2] for s in SAMPLES}),
               rl_struct_same_all=all(rl[s][1] == rl["sample_00"][1] for s in SAMPLES),
               rl_struct_eq_si=rl["sample_00"][1] == ref_struct,
               si_struct_same_all=all(si[s][1] == ref_struct for s in SAMPLES),
               non_error_lines=max(max(v[3] for v in rl.values()), max(v[3] for v in si.values())),
               expected_n_det=(8 if d == 3 else 24) * r, **struct_info(ref_struct))
    if not (out["rl_struct_same_all"] and out["rl_struct_eq_si"]):
        return out
    L = np.log(np.stack([rl[s][0] for s in SAMPLES]))                # [21, K]
    Lsi = np.log(si["sample_00"][0])
    ser = L[5:]
    out["p_range_rl"] = [float(np.exp(L.min())), float(np.exp(L.max()))]
    out["frac_rl_at_1e-5"] = float(np.mean(np.isclose(np.exp(L), 1e-5, rtol=1e-6)))
    out["med_abs_dlnp_rl_vs_si"] = float(np.median(np.abs(L - Lsi)))
    out["med_sd_lnp_over_series"] = float(np.median(ser.std(0, ddof=1)))
    lag = []
    for g in range(1, 16):
        lag.append(float(np.median(np.abs(ser[g:] - ser[:-g]))))      # pooled over pairs and mechanisms
    out["med_abs_dlnp_by_lag"] = lag
    out["med_abs_dlnp_vs_sample05"] = [float(np.median(np.abs(ser[k] - ser[0]))) for k in range(1, 16)]
    out["med_abs_dlnp_dev_adjacent"] = float(np.median(np.abs(L[1:5] - L[:4])))
    return out


def cmd_dems():
    t0 = time.time()
    # inventory (sizes only; observable flips are not read for any sample here)
    inv = Counter()
    for s in SAMPLES:
        for p in PATCHES:
            for b in ("X", "Z"):
                for r in ROUNDS:
                    rd = run_dir(s, p, b, r)
                    inv["runs"] += 1
                    f = rd / "obs_flips_actual.b8"
                    inv["obs_ok"] += f.is_file() and f.stat().st_size == 50000
                    for k, pw in PW.items():
                        dd = rd / "decoding_results" / pw
                        inv[f"{k}_ok"] += (dd / "error_model.dem").is_file() and \
                            (dd / "obs_flips_predicted.b8").is_file() and \
                            (dd / "obs_flips_predicted.b8").stat().st_size == 50000
                    extra = {x.name for x in (rd / "decoding_results").iterdir()} - set(PW.values())
                    inv["extra_pathways"] += len(extra)
    print("inventory:", dict(inv), flush=True)
    jobs = [(p, b, r) for p in PATCHES for b in ("X", "Z") for r in ROUNDS]
    with ProcessPoolExecutor(8) as ex:
        cfg = list(ex.map(_config, jobs))
    res = dict(inventory=dict(inv), configs=cfg, seconds=time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "feas_dems.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT / 'feas_dems.json'} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------- dev decoding ----

def read_b8(path, width):
    return stim.read_shot_data_file(path=str(path), format="b8", num_detectors=width)


def window_matcher(dem, X):
    """v1 baselines.WindowDEM reweighting, unchanged, with its base graph built from a real DEM instead of
    a circuit (the only change needed). X: detection events used for the estimate."""
    sys.path.insert(0, str(REPO))
    from baselines import ShotWindow, WindowDEM                     # v1 code, not modified
    wd = WindowDEM.__new__(WindowDEM)
    wd.n = dem.num_detectors
    wd.base = pymatching.Matching.from_detector_error_model(dem)
    wd.matching, wd.buf, wd.min_shots = wd.base, ShotWindow(len(X)), 1
    edges = wd.base.edges()
    wd.eu = np.array([u for u, v, _ in edges if v is not None], dtype=int)
    wd.ev = np.array([v for u, v, _ in edges if v is not None], dtype=int)
    wd.efid = [tuple(a.get("fault_ids", ())) for u, v, a in edges if v is not None]
    wd.bu = np.array([u for u, v, _ in edges if v is None], dtype=int)
    wd.bfid = [tuple(a.get("fault_ids", ())) for u, v, a in edges if v is None]
    p_edge, p_bound = wd.estimate(X)
    base_p = np.array([a["error_probability"] for u, v, a in edges if v is not None])
    m = wd._reweighted(X)
    return m, dict(n_edges=int(len(p_edge)), n_boundary=int(len(p_bound)),
                   corr_log_p_edge_vs_dem=float(np.corrcoef(np.log(p_edge), np.log(base_p))[0, 1]),
                   median_ratio_edge=float(np.median(p_edge / base_p)))


def decode_run(s, p, b, r, n_cal=10000):
    assert s in DEV, f"refusing to decode non-dev sample {s}"
    rd = run_dir(s, p, b, r)
    c = stim.Circuit.from_file(str(rd / "circuit_ideal.stim"))
    det = read_b8(rd / "detection_events.b8", c.num_detectors)
    obs = read_b8(rd / "obs_flips_actual.b8", 1)[:, 0]
    out = dict(sample=s, patch=p, basis=b, rounds=r, n_det=c.num_detectors, shots=int(len(det)))
    for k, pw in PW.items():
        dem = stim.DetectorErrorModel.from_file(str(rd / "decoding_results" / pw / "error_model.dem"))
        assert dem.num_detectors == c.num_detectors and dem.num_observables == 1
        g = read_b8(rd / "decoding_results" / pw / "obs_flips_predicted.b8", 1)[:, 0]
        out[f"google_{k}_ler"] = float(np.mean(g != obs))
        for corr in (False, True):
            t = time.time()
            m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=corr)
            tb = time.time() - t
            t = time.time()
            pred = m.decode_batch(det, enable_correlations=corr)[:, 0]
            td = time.time() - t
            tag = f"pm_{k}_{'corr' if corr else 'uncorr'}"
            out[f"{tag}_ler"] = float(np.mean(pred != obs))
            out[f"{tag}_agree_google"] = float(np.mean(pred == g))
            out[f"{tag}_build_s"], out[f"{tag}_decode_s"] = tb, td
    # v1 WindowDEM: estimate from the first n_cal shots (detection events only), decode the rest
    dem = stim.DetectorErrorModel.from_file(str(rd / "decoding_results" / PW["rl"] / "error_model.dem"))
    t = time.time()
    m, info = window_matcher(dem, det[:n_cal])
    tw = time.time() - t
    pred_w = m.decode_batch(det[n_cal:])[:, 0]
    pred_rl = pymatching.Matching.from_detector_error_model(dem).decode_batch(det[n_cal:])[:, 0]
    out["window"] = dict(n_cal=n_cal, ler_window=float(np.mean(pred_w != obs[n_cal:])),
                         ler_rl_uncorr_same_shots=float(np.mean(pred_rl != obs[n_cal:])),
                         reweight_s=tw, **info)
    return out


def cmd_devdecode():
    t0 = time.time()
    runs = [(s, p, "Z", r) for s in ("sample_00", "sample_04") for p in ("d3_at_q5_5", "d5_at_q5_5")
            for r in (13, 50, 150, 250)]
    res = []
    for job in runs:
        o = decode_run(*job)
        res.append(o)
        print(f"{o['sample']} {o['patch']} Z r{o['rounds']}: google rl {o['google_rl_ler']:.4f} | "
              f"pm rl uncorr {o['pm_rl_uncorr_ler']:.4f} corr {o['pm_rl_corr_ler']:.4f} "
              f"(agree {o['pm_rl_corr_agree_google']:.4f}) | google si {o['google_si_ler']:.4f} "
              f"pm si corr {o['pm_si_corr_ler']:.4f} | window {o['window']['ler_window']:.4f} vs rl "
              f"{o['window']['ler_rl_uncorr_same_shots']:.4f} | t uncorr {o['pm_rl_uncorr_decode_s']:.1f}s "
              f"corr {o['pm_rl_corr_decode_s']:.1f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "feas_devdecode.json").write_text(json.dumps(dict(runs=res, seconds=time.time() - t0), indent=1))
    print(f"wrote {OUT / 'feas_devdecode.json'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    {"dems": cmd_dems, "devdecode": cmd_devdecode}[sys.argv[1]]()
