# C2 results: hours-scale detector-rate drift in Google's 72Q 15-hour series

Run once (prereg section 10 step 4) on 2026-12-09, 21:19–21:36 UTC (10 Dec, 02:49–03:06 IST).

- **Pre-registration:** `v3/prereg/c2_prereg.md`, commit **`c4f8d7237486c5d4778c605844f36e9c7078063e`**
  (c4f8d72), unchanged since then.
- **Frozen code:** `v3/scripts/c2_analysis.py`, commit **`954f6df47cddcb9fee4bcc5f6e3205bf5d112855`**
  (954f6df).
  - The file was identical to that commit before and after the run.
  - It imports `c1_analysis.py`, which is identical to its C1 freeze 4887daa, and `google_qec.py`.
  - `confirm` refuses to run if any of the three files has uncommitted changes.
- **Command:** `OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/c2_analysis.py confirm`,
  log in `v3/results/c2/logs/confirm.log`.
- **Outputs:** `v3/results/c2/confirm_main.json` (sections 4–5 and 7) and
  `confirm_seconds_d3.json` / `confirm_seconds_d5.json` (section 7, same-device seconds scale).
- **Data:** `google_72Q_surface_code_d3_d5_set1`, series `sample_05` … `sample_20` (16 time points).
  - 5 d=3 patches (40 units) and 1 d=5 patch (24 units).
  - J = 28 configurations per patch (X/Z × 14 round counts; `r01` dropped).
  - 50,000 shots per run.
  - 1,000 permutations and 2,000 bootstrap resamples per distance.

## Answer

**Detector rates change between time points over the 15 hours at both distances, mostly as a
monotone trend.**

- **Size:** the change across time points is about 1.7 times the noise of a single
  W = 2,000 fingerprint entry at both distances (R_hours 1.69 and 1.65).
- **d=3:** H3 holds; the CI lower bound is 1.02, just above 1.
- **d=5:** H3 fails; the CI is [0.83, 2.36]. It rests on one patch, so its CI is wider, although the
  point estimate matches d=3.
- **Compared with seconds:** on the same device, the within-run (seconds-scale) changes are about
  4–5 times smaller (R 0.39 and 0.33), close to C1's 105Q values.

## Confirmatory statistics (sections 4–5)

| | d = 3 (40 units, 5 patches) | d = 5 (24 units, 1 patch) |
|---|---|---|
| S_hours (permutation null mean) | **76.65** (1.005) | **74.46** (1.014) |
| p (S_hours) | **0.001** | **0.001** |
| S_trend (null mean; 1/15 = 0.067) | **0.363** (0.067) | **0.415** (0.068) |
| p (S_trend) | **0.001** | **0.001** |
| sigma_hours (per-round rate) | 0.00919 | 0.00957 |
| SE_fp (frozen C1 definition) | 0.00544 | 0.00582 |
| **R_hours** = sigma_hours / SE_fp | **1.691** | **1.645** |
| R_hours 95% bootstrap CI (units) | **[1.024, 2.326]** | **[0.831, 2.362]** |
| **H1** (p_hours < 0.01) | **present** | **present** |
| **H2** (p_trend < 0.01) | **present** | **present** |
| **H3** (H1 or H2, and CI lower bound > 1) | **holds** | **fails** |

- p = 0.001 is the smallest value attainable with 1,000 permutations: no permuted value reached
  the observed one, for either statistic, at either distance.
- **Section 9 outcomes, decided separately per distance:**
  - **d = 3 is in the row "H3 holds":** hours-scale drift a fingerprint can track.
    The plan's next step: C3 becomes a real-data replay on this series, comparing
    fingerprint-conditioned decoding with a noise model calibrated once at `sample_05`, using the
    staleness profile.
  - **d = 5 is in the row "H1 or H2 present, H3 fails":** drift exists but is below per-entry
    fingerprint noise. The plan's next step: C3 becomes a "pooled fingerprint" (averaging over
    rounds or neighbouring ancillas, or a larger W).
  - The two rows point C3 in different directions. Choosing between them, or combining them, is a
    planning decision this note does not make.

### Context (derived, not pre-registered)

- **Relative size:** sigma_hours ≈ 0.009 per round, against median per-round rates of about 6.3%
  (d=3) and 7.3% (d=5) implied by SE_fp. That is roughly a 13–15% spread of the rate across the
  16 time points.
- **Monotone shape:** S_trend is 5–6 times its null value, so most of the change follows a monotone
  trend in sample order. The direction of the trend is not stored in the frozen outputs
  (they keep ρ², not ρ).

## Section 6 checks (from `v3/notes/c2_checks.md`, run before the series, frozen in 954f6df)

| check (label-shuffled series) | d = 3 | d = 5 | need |
|---|---|---|---|
| false alarm, S_hours p ≥ 0.01 | 50/50 | 50/50 | ≥ 45/50 |
| false alarm, S_trend p ≥ 0.01 | 50/50 | 50/50 | ≥ 45/50 |
| power H1 (+2 SE_fp in 8 of 16 samples, 25% of units) | 50/50 | 50/50 | ≥ 40/50 |
| power H2 (ramp 0 → 3.25 SE_fp, 25% of units) | 50/50 | 50/50 | ≥ 40/50 |

All passed and none failed. SE_fp follows the frozen C1 definition (median over (run, ancilla)).
The unused per-unit pooled alternative is 0.4% (d=3) and 1.3% (d=5) larger; it is on record in
`c2_checks.md`.

## Exploratory (section 7; no decision rules)

**Staleness profile:** how fast a noise model calibrated at one time point goes stale. R(L) is the
rate change over a lag of L samples, in fingerprint-noise units (C1 scale). Assuming about 56 min per
sample, L ≈ L hours.

| L (samples) | 1 | 2 | 3 | 4 | 6 | 8 | 10 | 12 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|
| d=3 R(L) | 0.68 | 1.09 | 1.27 | 1.39 | 1.61 | 1.85 | 2.12 | 2.49 | 3.24 | 3.03 |
| d=5 R(L) | 0.67 | 1.04 | 1.22 | 1.35 | 1.57 | 1.81 | 2.08 | 2.41 | 3.11 | 2.92 |

- Adjacent time points differ by less than fingerprint noise (R(1) ≈ 0.67).
- From a lag of 2 samples (about 2 h) on, the change exceeds it, and it keeps growing with lag.
- L = 14 and 15 rest on only 2 and 1 sample pairs per unit, so they are noisy.

**Recalibration steps** at the assumed boundaries 08|09, 12|13 and 16|17, against the 12 other
adjacent boundaries:

| | mean squared adjacent change of e, at assumed boundaries | at other boundaries | ratio (null mean) | permutation p (ratio larger) |
|---|---|---|---|---|
| d=3 | 1.15e-5 | 4.28e-5 | 0.27 (1.04) | 0.999 |
| d=5 | 1.07e-5 | 4.53e-5 | 0.24 (1.10) | 0.988 |

There is no sign of rate steps at the assumed positions; the changes there are smaller than average.
Either recalibration did not reset the rates, or the boundaries are elsewhere: the prereg flagged
the positions as an assumption.

**Same-device seconds scale** (frozen C1 code, half-block within-run statistics on the 2,688 series runs):

| | d = 3 (2,240 runs) | d = 5 (448 runs) | C1, 105Q, for comparison |
|---|---|---|---|
| S_fluct (null ≈ 1), p | 7.37, 0.001 | 8.61, 0.001 | 4.51 / 9.70 |
| S_trend (null ≈ 1), p | 6.48, 0.001 | 7.91, 0.001 | 4.25 / 9.97 |
| R (95% CI) | 0.395 [0.341, 0.455] | 0.331 [0.313, 0.351] | 0.30 / 0.37 |
| R_hours (this checkpoint) | 1.69 | 1.65 | n/a |

On the 72Q device, hours-scale changes (R ≈ 1.7) are about 4–5 times the within-run seconds-scale
changes (R ≈ 0.35). The seconds-scale values are close to those on the 105Q device in C1.

**Per patch** (d=3; 8 units each):

| patch | S_hours | S_trend (p) | sigma_hours | R_hours |
|---|---|---|---|---|
| d3_at_q3_5 | 46.3 | 0.313 (0.001) | 0.00346 | 0.65 |
| d3_at_q5_3 | 101.3 | 0.471 (0.001) | 0.01487 | **2.81** |
| d3_at_q5_5 (centre) | 88.7 | 0.262 (0.003) | 0.00666 | 1.23 |
| d3_at_q5_7 | 40.3 | 0.270 (0.002) | 0.00395 | 0.69 |
| d3_at_q7_5 | 106.6 | 0.498 (0.001) | 0.01138 | **1.96** |
| d5_at_q5_5 | 74.5 | 0.415 (0.001) | 0.00957 | 1.65 |

- Every patch shows significant hours-scale change (all S_hours p = 0.001).
- The size varies by patch: R_hours ranges from 0.65 to 2.81, and two of the five d=3 patches are
  below 1.
- This matches the paper's remark that one d=3 quadrant "appears to fluctuate due to a transient TLS".

**Shared qubits.** The 8 ancillas of `d3_at_q5_5` are also ancillas of `d5_at_q5_5`. Their sample
effects agree with mean Pearson r = **0.88** over the 16 time points (null mean 0.00, p = 0.001).
So the hours-scale changes belong to the physical qubits, not to a particular code patch or run.

**Splits.**
- By basis: d=3 R_hours is 1.69 (X) and 1.69 (Z); d=5 is 1.64 and 1.64. All p = 0.001.
- By round count (J = 2 each): all 14 round counts have p = 0.001 for both statistics.
  R_hours ranges from 1.64 to 2.27 (d=3) and from 1.43 to 2.01 (d=5).
- So the effect does not depend on basis or experiment length, as expected for drift shared by all
  runs of a sample.

## Deviations from the pre-registration

**None in the confirmatory analysis.**
- The run used the frozen code once, with no reruns or parameter changes.
- The date discrepancy (prereg text "10 Dec", commit timestamp 9 Dec) is the IST/UTC clock
  difference. It is not a deviation (`c2_checks.md`).

**Implementation clarifications**, recorded before the run in `c2_checks.md` (frozen in 954f6df):
1. **Injection on totals:** section 6 injection is applied to run totals as Binomial(N − C, q). This is
   exactly equivalent in distribution to the shot-level injection described, because the statistics
   use only y = C / N.
2. **25% of units** = 10 of 40 (d=3) and 6 of 24 (d=5).
3. **Shuffles:** the power checks use the fixed base shuffle; each false-alarm repeat draws a new one.
4. **SE_fp** comes from the frozen C1 function (median over (run, ancilla) cells).
5. **MS_sample** uses ddof = 1.
6. **J = 28** (`r01` dropped).
7. **Splits** reuse the main permutations.
8. **Added permutation p-values** for the exploratory recalibration ratio and shared-qubit agreement.
9. **Seconds scale** uses the frozen C1 functions with C2 random streams.
10. **Mapping:** the frozen C1 interior-layer mapping.

## Limitations

**Stated in advance (prereg section 8):**
- **No collection times:** only sample order, and an assumed average spacing of about 56 min.
- **Recalibration:** the device was recalibrated during the series, so this measures drift as
  operated.
- **Different processor:** 72Q is not C1's 105Q chip.
- **Sample size:** 16 time points; d = 5 rests on one patch.

**Observed in the results, without changing any decision:**
- **Patch clustering in the CI.** The R_hours CI bootstraps over units (prereg section 4). But units
  cluster by patch (8 per patch), and the effect size differs strongly between patches
  (R 0.65–2.81). A bootstrap over patches would give a much wider d=3 interval.
  - So the d=3 H3 result (lower bound 1.024) depends on treating units as independent, and on two of
    the five patches (`q5_3`, `q7_5`) carrying most of the drift.
  - It holds as pre-registered, but is not robust to that choice. A patch-level bootstrap was not
    pre-registered; it was computed afterwards, see "POST HOC" below.
- **d = 5 versus d = 3.** The d=5 H3 failure comes from CI width (one patch), not from a smaller
  effect: the point estimates are 1.65 against 1.69.

---

## POST HOC (not pre-registered): bootstrap over whole patches

**Not pre-registered. Computed on 2026-12-10, after the confirmatory results above were written and
committed (2df982c). It does not change any H1–H3 decision: those stay exactly as decided above under
the pre-registered rules.**

- **Script:** `v3/scripts/c2_posthoc.py`, output `v3/results/c2/posthoc_patch_bootstrap.json`.
- **Inputs:** it uses the frozen pipeline functions of 954f6df (`load_tables`, `rates`, `two_way`)
  and the frozen C1 `se_fp`.
  - It first reproduces the confirmatory R_hours and every per-patch R_hours exactly
    (asserted to 1e-12).
- **Method:**
  1. Resample the 5 d=3 patches with replacement, 2,000 times.
  2. In each resample, compute R = √(max(0, mean σ²_u over all units of the drawn patches)) /
     SE_fp (frozen C1 definition over the drawn patches' (run, ancilla) cells).
  3. Take the 95% percentile CI.
  - Random stream [20261210, 40].
- **Why:** units cluster by patch (8 ancillas per patch), and the effect differs strongly between
  patches. The pre-registered unit bootstrap treats the 40 units as independent.

### R_hours CI: units vs whole patches

| | R_hours | unit bootstrap 95% CI (pre-registered) | **patch bootstrap 95% CI (post hoc)** | resamples with R > 1 |
|---|---|---|---|---|
| d = 3 (5 patches, 40 units) | 1.691 | [1.024, 2.326] | **[0.818, 2.357]** | 93.9% |
| d = 5 (1 patch, 24 units) | 1.645 | [0.831, 2.362] | not defined (one patch) | n/a |

- **Coarse distribution:** with 5 patches there are only 126 distinct patch multisets, and 123 of
  them were drawn. Bootstrap median: 1.665.
- **What changes:** clustered by patch, the d=3 lower bound drops below 1. If H3 had been tested this
  way, it would fail at d=3 as it does at d=5.
- **What that means:** the d=3 "H3 holds" result depends on treating ancillas as independent. Across
  the patches sampled, hours-scale drift above fingerprint resolution is likely (93.9% of resamples)
  but not established at 95%.

### Per-patch R_hours (series, frozen pipeline; from the confirmatory exploratory output)

| patch | units | sigma_hours | SE_fp | **R_hours** | S_hours (p) | S_trend (p) |
|---|---|---|---|---|---|---|
| d3_at_q3_5 | 8 | 0.00346 | 0.00536 | **0.65** | 46.3 (0.001) | 0.313 (0.001) |
| d3_at_q5_3 | 8 | 0.01487 | 0.00529 | **2.81** | 101.3 (0.001) | 0.471 (0.001) |
| d3_at_q5_5 (centre) | 8 | 0.00666 | 0.00543 | **1.23** | 88.7 (0.001) | 0.262 (0.003) |
| d3_at_q5_7 | 8 | 0.00395 | 0.00577 | **0.69** | 40.3 (0.001) | 0.270 (0.002) |
| d3_at_q7_5 | 8 | 0.01138 | 0.00581 | **1.96** | 106.6 (0.001) | 0.498 (0.001) |
| d5_at_q5_5 | 24 | 0.00957 | 0.00582 | **1.65** | 74.5 (0.001) | 0.415 (0.001) |

- **Significant everywhere:** every patch shows significant hours-scale change (S_hours p = 0.001)
  and a significant trend (S_trend p ≤ 0.003).
- **Size above fingerprint noise in four of six patches:** three of the five d=3 patches and the
  d=5 patch have R_hours > 1. The quadrants `q3_5` and `q5_7` sit at about 0.65–0.69.
- **Per-patch p-values:** they use the main permutations and are exploratory (no correction across
  patches).
