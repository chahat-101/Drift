# C3 results: what an old noise model costs in logical errors (Google 72Q 15-hour series)

Run once (prereg section 10 step 4) on 2026-12-11, 10:21–12:01 UTC (15:51–17:31 IST).

- **Pre-registration:** `v3/prereg/c3_prereg.md`, commit **`4ca7471797c5dd96642759ab0ec3029b045208ef`**
  (4ca7471, 10 Dec 18:21 UTC), unchanged since then.
- **Frozen code:** `v3/scripts/c3_analysis.py` and `v3/results/c3/cf_settings.json`, commit
  **`b209be3ed45aad283cffd468226dfad8735a3d93`** (b209be3, 11 Dec 10:20 UTC).
  - Both files were identical to that commit before and after the run.
  - `confirm` refuses to run if either file is untracked or has uncommitted changes.
- **Command:** `OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/c3_analysis.py confirm`, started
  detached (`setsid nohup`). Log: `v3/results/c3/logs/confirm.log`.
- **Output:** `v3/results/c3/confirm_main.json` (sections 4–5 and 7).
  - Per-run error bits: `~/data/google_qec/c3_cache/confirm/` (768 files, outside the repo).
- **Runtime:** 6,033 s on 8 workers, no errors. It ran in one go; nothing was rerun or resumed.
- **Data:** `google_72Q_surface_code_d3_d5_set1`, series `sample_05` … `sample_20` (16 time points, about
  56 min apart).
  - **Patches:** the 5 d=3 patches and the 1 d=5 patch.
  - **Runs:** both bases and r ∈ {10, 30, 50, 70}, which are all the round counts in the set with
    2 ≤ r ≤ 70 except r = 13. That makes 768 runs of 50,000 shots.
  - **Shots per arm:** 32.0 M at d=3 and 6.4 M at d=5.
- **Arms:** every shot was decoded with all 16 RL priors, SI, CF and CF-r13. Each run was decoded with
  both pooled CF settings and with CF-r13 at λ 0 and 0.5. Google's predictions were read as a
  reference.
- **Resampling:** 10,000 permutations and 2,000 bootstrap resamples per distance.
- **When samples 05–20 were read:** this run was the first time their observable flips or Google
  predictions were read, or any of their detection events decoded.

## Answer

**At both distances, a noise model that is hours old costs a material share of what calibration buys,
and the cost grows steadily with age. The calibration-free (CF) model, estimated from each run's own
detection events, beats an 8+-hour-old calibrated prior at both distances. It is still behind a fresh
prior.**

- **d=3:**
  - A prior 8 or more samples (about 8 h) old makes **3.4% more logical errors** than the
    same-hour prior.
  - That is **61% [53%, 69%] of the 5.5% that calibration buys** over the uncalibrated SI model.
- **d=5:**
  - An 8+-hour-old prior makes **5.5% more errors**: **114% [95%, 136%] of the 4.9% calibration
    gain**.
  - So at d=5, after about 8 h, the calibrated prior is no better than never calibrating.
- **Growth with age** (more errors than the fresh prior, d=3 / d=5):

  | prior age | about 1 h | 8 h | 15 h |
  |---|---|---|---|
  | d=3 | +0.4% | +2.4% | +4.6% |
  | d=5 | +0.7% | +4.5% | +7.1% |

  - β = 0.0024 (d=3) and 0.0046 (d=5) in log errors per sample: about 0.24% and 0.47% more errors
    per sample (about 1 h) of age.
- **CF:**
  - It makes 1.7% (d=3) and 1.6% (d=5) more errors than the fresh prior.
  - It wins back **49% [31%, 67%]** (d=3) and **72% [63%, 79%]** (d=5) of what an 8+-hour-old prior
    loses.
  - It is roughly as good as a prior about 6 h old (d=3) or about 2 h old (d=5) (descriptive).
- **Every pre-registered test holds at both distances:** C0, H1, H2, H3 and H4.
  - All four permutation p-values are at their floor (1e-4).
  - The McNemar p-values are far below 0.01.

## Confirmatory statistics (sections 4–5)

| | d = 3 (5 patches) | d = 5 (1 patch) |
|---|---|---|
| Errors with the fresh prior, Σ_s E(s, s) (pooled LER) | 6,672,122 (20.9%) | 788,628 (12.3%) |
| SI, Σ_s E(s, SI) (vs fresh) | 7,040,893 (+5.53%) | 827,033 (+4.87%) |
| Late stale, Σ_s E_late(s) (g ≥ 8) | 6,897,407 (+3.38%) | 832,391 (+5.55%) |
| CF, Σ_s E(s, CF) | 6,787,728 (+1.73%) | 800,931 (+1.56%) |
| **C0:** McNemar SI vs fresh, shots SI wrong only / fresh wrong only | 2,479,807 / 2,111,036 | 284,846 / 246,441 |
| C0 exact p (fresh fewer) | < 1e-300 (z ≈ 172) | < 1e-300 (z ≈ 53) |
| **C0** | **holds** | **holds** |
| T_fresh | 119,477 | 25,847 |
| p_H1 | **1.0e-4** | **1.0e-4** |
| **H1** (fresh beats stale) | **present** | **present** |
| β (log errors per sample of age) | 0.00240 | 0.00465 |
| p_H2 | **1.0e-4** | **1.0e-4** |
| **H2** (cost grows with age) | **present** | **present** |
| Calibration gain G = Σ_s [E(s, SI) − E_fresh(s)] | 368,771 | 38,405 |
| Lost after 8+ h, Σ_s [E_late(s) − E_fresh(s)] | 225,285 | 43,763 |
| **rho_late** [95% CI] | **0.611 [0.527, 0.691]** | **1.140 [0.954, 1.356]** |
| **H3** (H1 or H2, C0, CI lower bound > 0.20) | **holds** | **holds** |
| **D_cf** = Σ_s [E_late(s) − E(s, CF)] [95% CI] | **109,679 [61,788, 170,313]** | **31,460 [24,204, 39,434]** |
| **H4** (CI lower bound > 0) | **holds** | **holds** |
| kappa = D_cf / lost [95% CI] | 0.487 [0.311, 0.669] | 0.719 [0.632, 0.794] |

- **p-values:** 1.0e-4 (1/10,001) is the smallest attainable with 10,000 permutations; no permuted value
  reached the observed one.
  - The McNemar p underflows to 0 in double precision; z is the normal-approximation value.
  - The null labels of section 5 do not apply, because H1 and H2 are present at both distances.
- **CF settings used** (chosen on dev, frozen in `cf_settings.json`): **d=3 pooled, λ = 0; d=5 pooled,
  λ = 0.5.**
- **Per-sample consistency** (descriptive):
  - The late-stale prior is worse than the fresh one in **16/16** samples at both distances.
  - CF beats the late-stale prior in **15/16** samples (d=3) and **16/16** (d=5).
  - At d=5 the uncalibrated SI model beats the late-stale prior in 10/16 samples; at d=3, in 1/16.

### Staleness curve (section 4): mean of E(s, t) / E_fresh(s) − 1 by gap g, with 95% bootstrap CI

| g | pairs | d=3 | d=5 |
|---|---|---|---|
| 1 | 30 | +0.44% [0.05, 0.84] | +0.70% [0.26, 1.12] |
| 2 | 28 | +0.83% [0.37, 1.38] | +1.56% [0.69, 2.49] |
| 3 | 26 | +1.04% [0.41, 1.69] | +2.13% [1.40, 2.90] |
| 4 | 24 | +1.26% [0.38, 2.13] | +2.58% [1.56, 3.58] |
| 5 | 22 | +1.44% [0.48, 2.39] | +2.79% [1.62, 4.05] |
| 6 | 20 | +1.81% [0.76, 2.79] | +3.39% [2.37, 4.39] |
| 7 | 18 | +2.16% [1.00, 3.18] | +4.03% [2.70, 5.21] |
| 8 | 16 | +2.37% [1.30, 3.47] | +4.53% [3.45, 5.53] |
| 9 | 14 | +2.65% [1.42, 3.83] | +4.98% [3.66, 6.33] |
| 10 | 12 | +2.87% [1.43, 4.31] | +5.22% [3.50, 6.91] |
| 11 | 10 | +3.28% [1.74, 4.72] | +5.58% [3.75, 7.61] |
| 12 | 8 | +3.59% [1.94, 5.15] | +6.11% [3.77, 8.27] |
| 13 | 6 | +4.26% [2.90, 5.57] | +6.63% [4.62, 8.58] |
| 14 | 4 | +5.36% [3.02, 7.00] | +7.87% [5.60, 10.35] |
| 15 | 2 | +4.57% [3.24, 5.90] | +7.12% [4.82, 9.42] |

- Every CI excludes 0.
- At large g the curve rests on few (s, t) pairs; g = 15 is one pair in each direction.

## Section 9: what the outcome means

Both distances fall in two rows of the section 9 table:

- **"H3 holds":** an hours-old prior costs a material share of calibration's benefit. Per the table,
  this is the core message of the Granath update (C5).
  - Because H4 also holds, the table continues: Drift's idea (calibration-free, from the run's own
    syndromes) works on real hardware in MWPM form, and C4 (GNN + fingerprint) is the natural next
    step.
- **"H4 holds regardless of H3":** calibration-free estimation is at least as good as an old
  calibrated prior. A strong, independent result for C5.

**Scope:**
- CF beats an *old* prior, not a fresh one: it still makes 1.6–1.7% more errors than the
  same-hour prior.
- All arms use PyMatching correlated matching. Google's own correlated-matching predictions with the
  fresh RL prior make 5.4% (d=3) and 2.7% (d=5) fewer errors than our fresh arm (section 7 below).

## Exploratory (section 7; no decision rules)

**Past-only staleness** (t < s, how calibration is used in practice): it is larger than the
two-sided curve at every gap.

| | g = 1 | g = 4 | g = 8 | g = 12 |
|---|---|---|---|---|
| d=3 | +0.72% [0.10, 1.35] | +1.54% [0.82, 2.36] | +3.49% [2.72, 4.28] | +4.47% [3.95, 5.46] |
| d=5 | +1.18% [0.49, 1.95] | +3.01% [1.41, 4.55] | +5.31% [3.68, 6.74] |  +7.48% [5.78, 9.30] |

- Past-only has 16 − g pairs per gap. At g = 15 it is a single pair, so its CI is degenerate.

**Staleness curve split** (point estimates: g = 1, mean over g = 2–7, mean over g ≥ 8):

| | g = 1 | g 2–7 | g ≥ 8 |
|---|---|---|---|
| d3 `q3_5` | +0.20% | +0.67% | +0.95% |
| d3 `q5_3` | +0.65% | +1.83% | +4.87% |
| d3 `q5_5` | +0.54% | +1.62% | +4.92% |
| d3 `q5_7` | +0.24% | +0.56% | +1.39% |
| d3 `q7_5` | +0.63% | +2.40% | +6.24% |
| d3 X / Z | +0.28% / +0.63% | +0.98% / +1.92% | +2.40% / +4.92% |
| d3 r10 / r30 / r50 / r70 | +1.11 / 0.72 / 0.63 / 0.00% | +2.35 / 1.92 / 1.60 / 0.80% | +5.69 / 5.15 / 3.90 / 2.04% |
| d5 X / Z | +0.66% / +0.74% | +2.14% / +3.39% | +4.64% / +7.39% |
| d5 r10 / r30 / r50 / r70 | +0.92 / 1.27 / 1.18 / 0.03% | +2.73 / 3.95 / 3.28 / 1.71% | +6.77 / 8.13 / 6.83 / 4.11% |

- **Patches:** two d=3 patches (`q3_5`, `q5_7`) age much less than the other three.
- **Basis:** Z ages faster than X at both distances.
- **Round count:** the relative cost is smallest at r = 70 at both distances, and at d=3 it falls
  steadily with r. This fits long runs approaching LER 0.5 (section 8).

**Comparison with C2's rate staleness profile R(L):**

| gap | 1 | 2 | 4 | 8 | 12 | 15 |
|---|---|---|---|---|---|---|
| d=3 curve | +0.44% | +0.83% | +1.26% | +2.37% | +3.59% | +4.57% |
| d=3 C2 R(L) | 0.68 | 1.09 | 1.39 | 1.85 | 2.49 | 3.03 |
| d=5 curve | +0.70% | +1.56% | +2.58% | +4.53% | +6.11% | +7.12% |
| d=5 C2 R(L) | 0.67 | 1.04 | 1.35 | 1.81 | 2.41 | 2.92 |

- The Pearson correlation over g = 1–15 is 0.994 (d=3) and 0.993 (d=5).
  - Both curves rise monotonically, so this mostly says they have the same shape.
  - Both even dip from g = 14 to g = 15.
- The error cost grows faster than linearly in R: from g = 1 to 15, R rises about 4.5× while the error
  cost rises about 10×.

**CF-r13** (the CF estimator on the sample's own r = 13 detection events, used for the other runs):

| | d=3, chosen λ = 0 | d=5, chosen λ = 0.5 |
|---|---|---|
| CF-r13 errors (vs fresh) | 6,798,552 (+1.89%) | 803,084 (+1.83%) |
| Σ_s [E_late(s) − E(s, CF-r13)] | 98,855 | 29,307 |

- A label-free model estimated once per hour from a separate run is nearly as good as leave-one-block-out
  CF (+1.73%, +1.56%), and also beats the late-stale prior.
- With the other λ: d=3 λ = 0.5 gives +2.86%; d=5 λ = 0 gives +2.51%.

**Google's predictions** (reference only), compared with our arms:

| | d=3 | d=5 |
|---|---|---|
| Google, RL prior (`G_RL`) | 6,309,525 (our fresh arm +5.75%) | 767,544 (our fresh arm +2.75%) |
| Google, SI prior (`G_SI`) | 6,864,727 (our SI arm +2.57%) | 830,009 (our SI arm −0.36%) |

- The fresh-arm gap matches the 2–7% seen on dev in the feasibility check.

## Other observations (descriptive, not pre-registered; no new statistics)

- **The CF choice carried over from dev:** the setting chosen for the other distance would have been
  worse at both distances.
  - d=3 with λ = 0.5: +2.74% against +1.73%.
  - d=5 with λ = 0: +1.88% against +1.56%.
  - With the single joint setting (pooled, λ = 0), d=5 would give D_cf = 28,918 (point estimate), and
    CF would still beat the late-stale prior in 16/16 samples. Its CI was not computed.
- **Prior quality varies between hours:**
  - `sample_19`'s prior is the worst prior for the other samples at both distances: +6.6% (d=3) and
    +7.2% (d=5) over their fresh priors, averaged over the off-diagonal.
  - `sample_19` is also the hardest sample (most fresh errors at both distances).
  - At d=3 it is the one sample where CF beats the fresh prior (−0.7%).
  - H2's row and column effects absorb such prior-quality and sample-difficulty differences; H1
    compares each row with its own off-diagonal mean.
- **The smoke test (check 2) understated real staleness by a wide margin:**
  - rho_late was 0.01–0.02 (d=3) and 0.12–0.13 (d=5) in the simulated drift repeats, against 0.61 and
    1.14 here.
  - In that simulated world CF lost to an old prior at d=3; on the real series it wins.
  - The registered 20% log random walk is much weaker drift, in error terms, than the device's.
    Check 2 was not a power claim.

## Limitations (prereg section 8, with what this run adds)

- **RL fitting noise:** RL priors carry large fitting noise (about 1.4× between fits an hour apart).
  - The design keeps it equal for every g ≥ 1.
  - The step at g = 1 mixes a different fit with 1 h of drift. The steady growth after g = 1 is what
    the age reflects.
- **The fresh prior is the best case:** it was trained with outcome labels on the same sample's r = 13
  run, so "fresh" means calibration done in the same hour. r = 13 itself is never decoded.
- **Round counts:** only up to 70; relative costs shrink with r (above).
- **Decoder:** correlated matching only, about 3–6% behind Google's own matching decoder; not Google's
  neural or harmony decoders.
- **Recalibration:** the device was recalibrated during the series; this is staleness as operated.
- **Sample size:**
  - 16 time points, with bootstrap CIs over 16 rows.
  - d=5 rests on one patch.
  - Large gaps rest on few pairs.

## Section 6 checks (all before the freeze; details in `v3/notes/c3_checks.md`, committed in b209be3)

No check failed.

1. **Check 1: synthetic 16 × 16 matrices. PASS at both distances.**

   | | null rejection at 0.01, H1 / H2 (need 0.3–2%) | KS p, H1 / H2 (need > 0.01) | large effects detected (need ≥ 95%) |
   |---|---|---|---|
   | d=3 | 1.5% / 0.8% | 0.54 / 0.13 | 100% / 100% |
   | d=5 | 0.5% / 1.5% | 0.46 / 0.74 | 100% / 100% |

   - Own-prior advantages of 1–5% and slopes of 0.001–0.01 were detected by the matching test in 100%
     of matrices.
   - **Supplementary, not pre-registered** (`check1x`, with dev-level extra cell noise):
     - The nulls stay calibrated (0.8–1.1%).
     - Detection drops only at d=5: 94% for H1 at a 1% own advantage, and 39% for H1 at slope 0.001
       (where H2 still detects 99.5%).
2. **Check 2: Stim smoke test. Behaved as expected.**
   - **Drift repeats:** H1 and H2 rejected in 6/6 (3 repeats × 2 distances), with positive β and
     T_fresh.
   - **No-drift repeats:** H1 and H2 rejected in 0/6; all were labelled "negligible". The lowest
     no-drift p was p_H2 = 0.022 (d=3, repeat 5).
3. **Check 3: dev decoding (samples 00–04, 5 × 5). Ran end to end** (240 runs, no errors). The CF
   settings were chosen here:

   | | chosen | spread over the 6 settings (dev errors above the best) |
   |---|---|---|
   | d=3 | pooled, λ = 0 | 0.15–0.86% |
   | d=5 | pooled, λ = 0.5 | 0.05–1.23% |

   - A joint choice would have been pooled, λ = 0.
   - Dev numbers are not reported as results.

**Pipeline tests:**
- The CF pairwise estimator reproduces v1 `WindowDEM.estimate` exactly on dev shots.
- The CF mapping (clarification 2) was chosen on synthetic data with a known true model, before any CF
  decoding of dev data.

## Deviations and clarifications

**Deviations: none.** The registered data, arms, quantities, tests, thresholds, seed and procedure
were followed as written.

The 12 points below fill in details the prereg left open. They were fixed before the freeze and are
recorded in `c3_checks.md` (b209be3). Point 6 is the only one that touches a decided quantity (D_cf
at d=5), and the sensitivity is given above.

1. **CF template = the si1000 DEM** (mechanism list and base probabilities), so no calibration enters
   CF. CF decodes with the same correlated matching as every other arm.
2. **CF mapping = "residual" mapping.**
   - It sets each hyperedge mechanism to SI × the smallest factor among its component edges.
   - It then sets single-edge mechanisms so that every graph edge's merged probability equals its
     estimate exactly.
   - It replaced a geometric-mean mapping that made correlated matching collapse toward SI at small λ.
   - It was chosen on synthetic data with known truth, before any dev CF decoding. The prereg's
     "extended to keep Google's hyperedge decomposition" leaves the mapping open.
3. **λ shrinks in log space:** edge targets and hyperedge factors are multiplied by
   (estimate / SI)^(1−λ). λ = 1 returns SI exactly.
4. **Pooling** averages the estimates of bulk graph elements (both detectors in interior layers) within
   one time class: the same spatial detectors and the same time offset. Elements touching the first or
   last detector layer are not pooled.
5. **Leave-one-block-out blocks** are the run's 10 init-pattern blocks of 5,000 shots.
6. **CF settings are chosen per distance**, because every decision is per distance. The joint choice
   (pooled, λ = 0) is reported, with its d=5 sensitivity.
7. **CF-r13** (exploratory) is always pooled, because transferring estimates between round counts
   needs the time classes.
   - Elements of the evaluation run with no counterpart in r = 13 keep SI.
   - The primary λ is the chosen setting; both λ values are reported.
8. **Dev only:** the 5 × 5 dev matrix uses "late" = gap ≥ 2 (half the largest gap), because gap ≥ 8
   does not exist there. The series uses gap ≥ 8 as registered.
9. **Check 1 parameters:**
   - Spreads are the SDs (ddof = 1) of the row and column means of log E on the dev 5 × 5 matrix.
   - The level is the mean of E.
   - Both are taken per distance.
10. **Check 2:**
    - **Base model:** sample_00's RL prior for each configuration.
    - **Drift:** an independent log random walk per (configuration, mechanism) with step SD 0.20/√15,
      for a total SD of about 0.20 over 16 steps.
    - **Fitted priors:** true × log-normal(0, 0.35), independently per (time point, configuration,
      mechanism).
    - **Arms:** SI = si1000; CF with the chosen settings.
    - **Shots:** drawn with Stim's DEM sampler from the true DEM.
    - **Runs:** patches `d3_at_q5_5` and `d5_at_q5_5`, both bases, r ∈ {10, 30, 50, 70}.
11. **H2:**
    - The least-squares fit with row and column fixed effects uses the residual-maker matrix
      (Frisch–Waugh).
    - Permutations relabel rows and columns together and recompute g.
    - The one-sided p uses the same (1 + #{β_perm ≥ β}) / 10,001 form as H1.
12. **Random streams:** `np.random.SeedSequence([20261211, step, ...])`, with the step ids fixed in the
    code. Every random step uses seed 20261211 as registered.
