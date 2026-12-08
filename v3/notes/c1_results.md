# C1 results: fast within-run detector-rate drift in Google's 105Q surface-code data

Run 2026-12-08, 18:21–18:33 UTC, once (prereg section 9 step 4).

- **Pre-registration:** `v3/prereg/c1_prereg.md`, commit **`92b11622c40647c57a26005ce2a3ca1661196381`** (92b1162),
  unchanged since then.
- **Frozen code:** `v3/scripts/c1_analysis.py`, commit **`4887daae8669bc69be8bc5a3a9a067c6cb8a4b35`** (4887daa).
  The file was byte-identical to that commit before and after the run.
  `confirm` refuses to run on uncommitted code.
- **Command:** `OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/c1_analysis.py confirm`,
  log in `v3/results/c1/logs/confirm.log`.
- **Outputs:** `v3/results/c1/confirm_d3.json` (384 s) and `confirm_d5.json` (305 s).
- **Data:** Zenodo 13273331, `google_105Q_surface_code_d3_d5_d7.zip` (md5 21fa6ad3…364a12).
  - d=3: 224 confirmatory runs (8 patches, dev patch `d3_at_q6_7` excluded).
  - d=5: 112 runs (4 patches).
  - `r01` runs dropped (D4). 1,000 permutations and 2,000 bootstrap resamples per distance.

## Answer

**Detector rates do change within a run, at both distances, but by less than a W = 2,000 fingerprint
can resolve.**
- H1 (fast fluctuation) and H2 (within-run trend) are present at d=3 and d=5.
- H3 (trackable) fails at both: R ≈ 0.30 and 0.37, with upper CI bounds of 0.42 and 0.41.

This holds under the stated assumption that shot index is acquisition order (prereg section 2).

## Confirmatory statistics (sections 4–5)

| | d = 3 (224 runs) | d = 5 (112 runs) |
|---|---|---|
| S_fluct (permutation null mean) | **4.51** (1.000) | **9.70** (1.000) |
| p (S_fluct) | **0.001** | **0.001** |
| S_trend (null mean) | **4.25** (1.002) | **9.97** (0.998) |
| p (S_trend) | **0.001** | **0.001** |
| mean dp², observed / null | 6.93e-6 / 1.44e-6 | 1.09e-5 / 1.64e-6 |
| sigma_drift (per-round rate) | 0.00234 | 0.00304 |
| SE_fp | 0.00545 | 0.00588 |
| **R** = sigma_drift / (√2 · SE_fp) | **0.304** | **0.366** |
| R 95% bootstrap CI (runs) | **[0.203, 0.419]** | **[0.326, 0.410]** |
| **H1** (p_fluct < 0.01) | **present** | **present** |
| **H2** (p_trend < 0.01) | **present** | **present** |
| **H3** (H1 or H2, and R CI lower bound > 1) | **fails** | **fails** |

- p = 0.001 is the smallest attainable value with 1,000 permutations (1/1001): no permuted value
  reached the observed one.
- **Section 8 outcome: "H1 or H2 present, H3 fails"**, which means drift exists but is below what
  W = 2,000 can see. Following the plan:
  - Treat as the first row: a faster fingerprint (C3) stays a simulation question for burst regimes,
    and the Granath update (C5) should say so.
  - **C2 (72Q, hours-scale) is next.**
  - Note that a larger W or pooled rates would be needed to track this drift.

### Context (derived, not pre-registered)

- **Drift relative to the rate:** SE_fp corresponds to a median per-round rate of about 6.4% (d=3)
  and 7.5% (d=5). So sigma_drift is roughly a 4% change of the rate between half-blocks.
  A single fingerprint entry's noise is about 2.3× that at d=3 and 1.9× at d=5.
- **Window size:** naive scaling R ∝ √W would need W ≈ 2,000 / R², i.e. about 22,000 shots (d=3)
  or 15,000 (d=5), to reach R = 1. This analysis does **not** support that extrapolation:
  sigma_drift was measured only between half-blocks (2,500-shot halves), and drift at longer lags
  was not measured.
- **Dev set was atypical.** On `d3_at_q6_7` (dev, excluded) S_fluct was 22.0 and R 0.56.
  On the other 8 d=3 patches together, S_fluct is 4.5 and R 0.30.

## Section 6 checks (from `v3/notes/c1_checks.md`, run before the confirmatory set, frozen in 4887daa)

| check | power (need ≥ 40/50) | false alarm S_fluct / S_trend (need ≥ 45/50) | result |
|---|---|---|---|
| d=5, 30 runs shuffled inside blocks | 50/50 | 50/50 / 49/50 | **pass** |
| d=3, dev shuffled inside blocks (counted, D1) | 50/50 | 49/50 / 49/50 | **pass** |
| d=3, dev unshuffled (as originally written) | 50/50 (uninformative) | **0/50 / 0/50** | **fail**: real structure in dev data, not a pipeline bug (D1) |

Both distances passed power at 1 × SE_fp, so the null-result rows of section 8 never applied.
The positive H1 and H2 findings do not depend on power.

## Exploratory (section 7; no decision rules)

**Splits by basis.**

| | d=3 S_fluct | d=3 S_trend | d=3 R | d=5 S_fluct | d=5 S_trend | d=5 R |
|---|---|---|---|---|---|---|
| X | 4.61 | 4.31 | 0.27 | 9.15 | 9.05 | 0.34 |
| Z | 4.41 | 4.19 | 0.33 | 10.26 | 10.88 | 0.39 |

All four basis splits have p = 0.001 for both statistics.

**Splits by round count** (16 d=3 runs / 8 d=5 runs per round count).

| rounds | d=3 S_fluct (p) | d=3 S_trend (p) | d=3 R | d=5 S_fluct (p) | d=5 S_trend (p) | d=5 R |
|---|---|---|---|---|---|---|
| 10 | 1.06 (0.089) | 0.93 (0.687) | 0.08 | 1.62 (0.001) | 1.42 (0.002) | 0.32 |
| 13 | 1.11 (0.005) | 1.07 (0.282) | 0.11 | 1.09 (0.009) | 0.92 (0.785) | 0.10 |
| 30 | 7.76 (0.001) | 7.61 (0.001) | **0.87** | 5.48 (0.001) | 6.73 (0.001) | 0.57 |
| 50 | 1.57 (0.001) | 2.10 (0.001) | 0.12 | 4.19 (0.001) | 2.29 (0.001) | 0.30 |
| 70 | 4.80 (0.001) | 4.31 (0.001) | 0.32 | 5.46 (0.001) | 5.97 (0.001) | 0.31 |
| 90 | 6.47 (0.001) | 4.70 (0.001) | 0.32 | 10.86 (0.001) | 9.88 (0.001) | 0.49 |
| 110 | 3.17 (0.001) | 3.06 (0.001) | 0.20 | 5.79 (0.001) | 5.37 (0.001) | 0.29 |
| 130 | 3.64 (0.001) | 1.79 (0.001) | 0.18 | 6.75 (0.001) | 3.45 (0.001) | 0.29 |
| 150 | 5.04 (0.001) | 6.12 (0.001) | 0.19 | 11.71 (0.001) | 17.28 (0.001) | 0.35 |
| 170 | 7.56 (0.001) | 13.28 (0.001) | 0.26 | 8.52 (0.001) | 5.48 (0.001) | 0.28 |
| 190 | 4.42 (0.001) | 2.49 (0.001) | 0.15 | 12.01 (0.001) | 10.09 (0.001) | 0.32 |
| 210 | 4.30 (0.001) | 4.14 (0.001) | 0.15 | 16.92 (0.001) | 19.76 (0.001) | 0.34 |
| 230 | 8.15 (0.001) | 5.42 (0.001) | 0.23 | 28.18 (0.001) | 29.59 (0.001) | 0.56 |
| 250 | 4.04 (0.001) | 2.47 (0.001) | 0.13 | 17.26 (0.001) | 21.30 (0.001) | 0.34 |

- **Short runs:** the structure is weak or absent at r = 10 and 13, which are the shortest runs
  (about 0.55–0.7 s of device time each).
- **Longer runs:** at r ≥ 30 the structure is present at every round count.
  - No split reaches R = 1. The largest are d=3 r30 (0.87) and d=5 r30 / r230 (0.57 / 0.56).
- **Caveats:** split R values are point estimates without CIs. Per the paper's acquisition loop
  (`for n in num_cycles: for basis: for code`, feasibility note, d), all runs of one round count were
  taken together. So a round-count split shares one stretch of device conditions, and differences
  between round counts can reflect when they were taken, not run length.

**Pattern effect (A vs ~A, per-round rate).**

| | RMS difference | noise RMS | excess RMS | mean abs z |
|---|---|---|---|---|
| d=3 | 0.0037 | 0.0009 | 0.0036 | 1.76 |
| d=5 | 0.0042 | 0.0009 | 0.0041 | 2.25 |

The complement pairs differ in rate by more than the within-block drift (sigma_drift 0.0023 / 0.0030).
So the half-block design was necessary: comparing across blocks would have mixed in pattern effects.

**First-block effect (block 0 minus blocks 1–9).**

| | mean | RMS | noise RMS | mean z | fraction positive |
|---|---|---|---|---|---|
| d=3 | +0.00015 | 0.0055 | 0.0006 | +0.29 | 0.51 |
| d=5 | +0.00006 | 0.0046 | 0.0007 | +0.03 | 0.50 |

There is no consistent warm-up sign. The large RMS is expected, because block 0 holds a single init
pattern while blocks 1–9 average over patterns, so it includes the pattern effect above.

**Bursts (6-SE rule on 500-shot windows inside blocks).**

| | flagged windows | runs with a flag | est. device time | rate |
|---|---|---|---|---|
| d=3 | 126 / 22,400 | 36 / 224 | 1,499 s | 0.084 per s |
| d=5 | 298 / 11,200 | 76 / 112 | 749 s | 0.40 per s |

- **Caveat (noted before the run, c1_checks.md):** the rule's noise scale assumes i.i.d. shots
  inside a block. The slow within-block drift found above also triggers it.
  - d=5 flags concentrate in long runs (r210–r250 give 157 of 298), where a block spans the most
    device time.
  - So these counts are an upper bound on isolated bursts, not a burst rate.
- **C3 test cases:** per section 7, the 76 flagged d=5 runs are saved as real-data test cases for C3,
  listed under `exploratory.bursts.d5_test_cases` in `confirm_d5.json`.
  - Before using them as burst examples, C3 should check that a flagged window is a localized
    excursion rather than part of a slow change.

## Deviations from the pre-registration

All were decided on 8 Dec 2026 before any confirmatory statistic, and recorded in `c1_checks.md`
(committed in 4887daa).
- **D1.** The d=3 section 6 checks are counted on the dev set shuffled inside blocks, as for d=5.
  - As written, they ran on unshuffled dev data, which has real within-run structure: 0/50
    false-alarm passes.
  - Shuffled-dev results: power 50/50, false alarm 49/50 / 49/50.
  - Sections 4–5 are unchanged.
- **D2.** "10% of ancillas" (section 6) means 10% of (run, ancilla) pairs: 22 of 224 for d=3,
  72 of 720 for d=5.
- **D3.** The 30 d=5 power-check runs were drawn from the 112 runs with at least 3 interior rounds.
- **D4.** Only the `r01` runs fail the interior-round rule (n_int = rounds − 1). That leaves 224 d=3
  and 112 d=5 confirmatory runs, plus 28 dev runs.
- **Burst rule:** kept as written, reported with the i.i.d. caveat above.

No other deviations. The confirmatory analysis ran once, with no reruns or parameter changes.
The implementation clarifications (injection on counts, SE_fp as the median over (run, ancilla),
interior-layer mapping, seeds, mask-based permutations) are listed in `c1_checks.md` and are
unchanged in the frozen code.

## Limits

- **Shot order:** shot index is assumed to be acquisition order (prereg section 2). Google does not
  document it. If the file order within a block is not time order, these results describe structure
  "in file order".
- **Time scale:** this covers only seconds-scale, within-run changes. Minutes-to-hours drift needs C2.
- **Statistical power:** the results are cleanly positive, so lack of power is not a factor in them.
