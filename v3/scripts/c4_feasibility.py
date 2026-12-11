"""C4 feasibility measurements on DEV data only (samples 00-04). No decoding, no training.

Measures, for d3_at_q5_5 and d5_at_q5_5, both bases, r in {10, 30, 50, 70}:
1. detection events per shot in real dev runs (= GNN nodes per graph);
2. Stim DEM sampling speed for the calibration-candidate prior (sample_04 RL DEM), and events per
   shot in those simulated shots;
3. fingerprint consistency sim vs real at the calibration point: per-ancilla interior detection rate
   (pooled over interior rounds) in real sample_04 shots vs shots simulated from sample_04's RL DEM
   and from the SI1000 DEM;
4. within-run stability of the pooled fingerprint: per-ancilla rate in each of the 10 blocks of
   5,000 shots (alternating init patterns), spread across blocks vs binomial noise, and the
   difference between even and odd blocks.

  .venv/bin/python -I scripts/c4_feasibility.py   ->   results/c4/feasibility.json
"""
import json
import time
from pathlib import Path

import numpy as np
import stim

ROOT = Path.home() / "data/google_qec/72q/google_72Q_surface_code_d3_d5_set1"
OUT = Path(__file__).resolve().parents[1] / "results/c4"
DEV = [f"sample_{i:02d}" for i in range(5)]
CAL = "sample_04"
PATCHES = ["d3_at_q5_5", "d5_at_q5_5"]
ROUNDS = [10, 30, 50, 70]
SHOTS, NB = 50_000, 10
PW = "decoding_results/{}/error_model.dem"
RL, SI = "correlated_matching_decoder_with_rl_optimized_prior", "correlated_matching_decoder_with_si1000_prior"
W = 2000
SEED = 20261211


def layout(dem):
    """Per detector: kind (first / interior / last) and ancilla (x, y) for interior detectors."""
    kinds, anc = [], []
    for c in dem.get_detector_coordinates().values():
        if len(c) == 6:
            kinds.append("interior")
            anc.append((int(c[0]), int(c[1])))
        elif len(c) == 3 and c[2] == 0:
            kinds.append("first")
            anc.append((int(c[0]), int(c[1])))
        else:
            kinds.append("last")
            anc.append(None)
    return np.array(kinds), anc


def pooled_rates(det, kinds, anc):
    """Per-ancilla interior rate (pooled over interior rounds) for a [shots, n_det] bool array."""
    idx = np.flatnonzero(kinds == "interior")
    keys = sorted({anc[i] for i in idx})
    col = np.array([keys.index(anc[i]) for i in idx])
    per_det = det[:, idx].mean(axis=0)
    n_per = np.bincount(col)
    return keys, np.bincount(col, weights=per_det) / n_per, n_per


def main():
    out = {}
    for p in PATCHES:
        for b in "XZ":
            for r in ROUNDS:
                key = f"{p}|{b}|r{r}"
                rd = ROOT / CAL / p / b / f"r{r:02d}"
                dem_rl = stim.DetectorErrorModel.from_file(str(rd / PW.format(RL)))
                dem_si = stim.DetectorErrorModel.from_file(str(rd / PW.format(SI)))
                kinds, anc = layout(dem_rl)
                n_det = dem_rl.num_detectors
                rec = dict(n_det=int(n_det), n_interior=int(np.sum(kinds == "interior")))
                # 1. events per shot in real dev runs
                ev = {}
                real_cal = None
                for s in DEV:
                    det = stim.read_shot_data_file(path=str(ROOT / s / p / b / f"r{r:02d}" / "detection_events.b8"),
                                                   format="b8", num_detectors=n_det)
                    ev[s] = float(det.sum(1).mean())
                    if s == CAL:
                        real_cal = det
                rec["events_per_shot_real"] = ev
                # 2. sampling speed and simulated events per shot
                t0 = time.perf_counter()
                sim, _, _ = dem_rl.compile_sampler(seed=SEED).sample(SHOTS)
                dt = time.perf_counter() - t0
                rec["stim_dem_shots_per_s_1thread"] = SHOTS / dt
                rec["events_per_shot_sim_rl"] = float(sim.sum(1).mean())
                sim_si, _, _ = dem_si.compile_sampler(seed=SEED + 1).sample(SHOTS)
                rec["events_per_shot_sim_si"] = float(sim_si.sum(1).mean())
                # 3. fingerprint sim vs real (pooled per ancilla, all 50,000 shots)
                keys, f_real, n_per = pooled_rates(real_cal, kinds, anc)
                _, f_rl, _ = pooled_rates(sim, kinds, anc)
                _, f_si, _ = pooled_rates(sim_si, kinds, anc)
                rec["fingerprint"] = dict(
                    ancillas=[list(k) for k in keys], real=f_real.tolist(), sim_rl=f_rl.tolist(), sim_si=f_si.tolist(),
                    ratio_rl_real=dict(median=float(np.median(f_rl / f_real)), min=float(np.min(f_rl / f_real)),
                                       max=float(np.max(f_rl / f_real))),
                    ratio_si_real=dict(median=float(np.median(f_si / f_real)), min=float(np.min(f_si / f_real)),
                                       max=float(np.max(f_si / f_real))),
                    se_W2000=float(np.median(np.sqrt(f_real * (1 - f_real) / (W * n_per)))),
                    se_W2000_unpooled=float(np.median(np.sqrt(f_real * (1 - f_real) / W))))
                # 4. within-run: per-block pooled rates
                blocks = np.array([pooled_rates(real_cal[k * 5000:(k + 1) * 5000], kinds, anc)[1] for k in range(NB)])
                se_block = np.sqrt(f_real * (1 - f_real) / (5000 * n_per))
                z_sd = blocks.std(axis=0, ddof=1) / se_block           # ~1 if blocks differ by noise only
                even_odd = (blocks[0::2].mean(0) - blocks[1::2].mean(0)) / (se_block * np.sqrt(2 / 5))
                rec["within_run"] = dict(block_sd_over_binomial_median=float(np.median(z_sd)),
                                         block_sd_over_binomial_max=float(np.max(z_sd)),
                                         even_minus_odd_z_median_abs=float(np.median(np.abs(even_odd))),
                                         even_minus_odd_z_max_abs=float(np.max(np.abs(even_odd))))
                out[key] = rec
                print(key, f"events real {ev[CAL]:.1f} sim {rec['events_per_shot_sim_rl']:.1f}",
                      f"stim {rec['stim_dem_shots_per_s_1thread']:.0f}/s",
                      f"fp RL/real {rec['fingerprint']['ratio_rl_real']['median']:.3f}",
                      f"SI/real {rec['fingerprint']['ratio_si_real']['median']:.3f}",
                      f"blockSD/bin {rec['within_run']['block_sd_over_binomial_median']:.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "feasibility.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / "feasibility.json")


if __name__ == "__main__":
    main()
