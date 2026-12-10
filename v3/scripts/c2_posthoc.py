"""C2 POST HOC (not pre-registered): R_hours CI from a bootstrap over whole patches (d = 3), per-patch table.

Uses the frozen pipeline functions (c2_analysis.py at 954f6df) on the series, observed data only:
per unit sig2 = (MS_sample - MS_inter) / J, SE_fp = frozen C1 se_fp over (run, ancilla) cells.
First checks that it reproduces the confirmatory R_hours and per-patch R_hours exactly.
Bootstrap: resample the 5 d=3 patches with replacement; R = sqrt(max(0, mean sig2 over all units of
the drawn patches)) / SE_fp(cells of the drawn patches); 95% percentile CI. Stream [20261210, 40].
No decision rule; does not change H1-H3.

  .venv/bin/python -I scripts/c2_posthoc.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import c1_analysis as C1
import c2_analysis as C2

S_POSTHOC = 40
N_BOOT = 2000


def patch_parts(d):
    tables = C2.load_tables(C2.SERIES, d)
    Y = C2.rates(tables)
    out = {}
    for p, y in Y.items():
        ms_s, ms_i, _, _ = C2.two_way(y)
        out[p] = dict(sig2=(ms_s - ms_i) / y.shape[-1], cells=[row.ravel() for row in y])
    return out


def R_of(parts, patches):
    sig2 = np.concatenate([parts[p]["sig2"] for p in patches]).mean()
    se = C1.se_fp([c for p in patches for c in parts[p]["cells"]])
    return float(np.sqrt(max(0.0, sig2)) / se), float(np.sqrt(max(0.0, sig2))), se


def main():
    conf = json.loads((C2.OUT / "confirm_main.json").read_text())
    res = {}
    for d in (3, 5):
        parts = patch_parts(d)
        names = list(parts)
        R, sig, se = R_of(parts, names)
        ref = conf[f"d{d}"]
        assert np.isclose(R, ref["R_hours"], rtol=0, atol=1e-12), (R, ref["R_hours"])
        per = {}
        for p in names:
            Rp, sp, sep = R_of(parts, [p])
            refp = ref["exploratory"]["per_patch"][p]
            assert np.isclose(Rp, refp["R_hours"], rtol=0, atol=1e-12), (p, Rp, refp["R_hours"])
            per[p] = dict(R_hours=Rp, sigma_hours=sp, SE_fp=sep, S_hours=refp["S_hours"],
                          p_hours=refp["p_hours"], S_trend=refp["S_trend"], p_trend=refp["p_trend"],
                          n_units=len(parts[p]["sig2"]))
        entry = dict(R_hours=R, reproduced_confirmatory=True, unit_bootstrap_ci95=ref["R_hours_ci95"],
                     per_patch=per)
        if len(names) > 1:
            rng = np.random.default_rng([C2.SEED, S_POSTHOC, d])
            Rs = np.empty(N_BOOT)
            draws = set()
            for k in range(N_BOOT):
                pick = rng.integers(0, len(names), len(names))
                draws.add(tuple(sorted(pick.tolist())))
                Rs[k] = R_of(parts, [names[i] for i in pick])[0]
            lo, hi = np.percentile(Rs, [2.5, 97.5])
            entry.update(patch_bootstrap_ci95=[float(lo), float(hi)], n_boot=N_BOOT,
                         distinct_patch_multisets_drawn=len(draws),
                         frac_resamples_R_gt_1=float(np.mean(Rs > 1)),
                         bootstrap_median=float(np.median(Rs)))
        else:
            entry.update(patch_bootstrap_ci95=None, note="one patch: a bootstrap over patches is not defined")
        res[f"d{d}"] = entry
        print(json.dumps({k: v for k, v in entry.items() if k != "per_patch"}))
    (C2.OUT / "posthoc_patch_bootstrap.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {C2.OUT / 'posthoc_patch_bootstrap.json'}")


if __name__ == "__main__":
    main()
