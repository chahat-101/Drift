# Drift v3, checkpoint C3: pre-registration
## What does an old noise model cost in logical errors? (Google 72Q 15-hour series)

Author: Chahat Patel. Written 10 Dec 2026 (IST), before any decoding of samples 05-20.
Commit this file before running the analysis; record its commit hash in the results note.

### 0. What was already looked at
- C2 (done): detector rates drift over the 15-hour series, R_hours about 1.7 (d = 3 and d = 5);
  a rate model is stale after about 2 samples.
- C3 feasibility (`v3/notes/c3_feasibility.md`): file inventory of all runs; DEM comparisons
  without decoding (si1000 DEMs byte-identical across samples; RL DEMs differ per sample but have
  the same mechanisms; two RL fits an hour apart differ by a median factor of about 1.4 per
  mechanism); decoding of dev samples 00 and 04 only. The observable flips of samples 05-20 have
  never been read. No decoding of samples 05-20 has been done.

### 1. Question
On real hardware, how many extra logical errors does a decoder make when its noise model is hours
old, compared with one fitted in the same hour? And does a noise model estimated from the run's own
detection events, with no calibration and no outcome labels, avoid that cost?

The paper reports stable performance over this series with a prior refreshed every experiment. It
does not measure the cost of an old prior. That is what C3 adds.

### 2. Data (fixed)
- Zenodo 13273331, `google_72Q_surface_code_d3_d5_set1.zip`, md5 checked.
- **Series (confirmatory):** sample_05 to sample_20 (16 samples, about 1 h apart, in order).
- **Dev set:** sample_00 to sample_04. Used only to build, test and tune. Never reported as a result.
- **Evaluation runs:** every patch and basis, round counts 2 <= r <= 70, except r = 13.
  r = 13 is excluded everywhere because each sample's RL prior was trained on its own r = 13 run
  with outcome labels, so decoding it would be in-sample.
  d = 3: five patches pooled. d = 5: one patch.
- All 50,000 shots of each evaluation run are decoded by every arm. Same shots for every arm.
- Random seed for every random step: 20261211.

### 3. Decoder and arms
Decoder for every arm: PyMatching 2.4.0, correlated matching (`enable_correlations=True`), using the
mechanism structure of Google's DEMs (identical across all arms; only probabilities change).

- **RL(t):** Google's RL-optimised prior of sample t (`correlated_matching_decoder_with_rl_optimized_prior/error_model.dem`).
  Every series sample s is decoded with RL(t) for all 16 series samples t.
  Gap g = |s - t| in samples (about hours). g = 0 is "fresh", g >= 1 is "stale".
- **SI:** the si1000 prior (never calibrated, identical in every sample).
- **CF (calibration-free):** probabilities estimated from the run's own detection events only, no
  outcomes. Leave-one-block-out: for each of the 10 blocks, the model is estimated from the other 9
  blocks of the same run (45,000 shots) and used to decode the held-out block. Estimator: the v1
  WindowDEM pairwise (Spitz-style) estimator, extended to keep Google's hyperedge decomposition so
  it runs in correlated mode. Its free settings (pooling equivalent mechanisms across bulk rounds:
  yes / no; shrinkage toward SI with weight lambda in {0, 0.25, 0.5}) are chosen on the dev set only,
  by lowest dev logical error count, and frozen before the confirmatory run.

### 4. Quantities
For distance d, series sample s and arm M: E(s, M) = total logical errors over all evaluation runs
of sample s at that distance (all shots). E(s, t) is short for E(s, RL(t)).

- **Fresh:** E_fresh(s) = E(s, s).
- **Late stale:** E_late(s) = mean of E(s, t) over all t with g >= 8 (every s has at least one).
- **Calibration gain:** G = sum_s [E(s, SI) - E_fresh(s)].
- **Fraction of the calibration gain lost after 8+ hours:**
  rho_late = sum_s [E_late(s) - E_fresh(s)] / G. Computed only if the calibration gain is real
  (section 5, condition C0); otherwise only absolute numbers are reported.
- **CF recovery:** D_cf = sum_s [E_late(s) - E(s, CF)] (positive = CF makes fewer errors than a
  late-stale prior). Recovery fraction kappa = D_cf / sum_s [E_late(s) - E_fresh(s)].
- **Staleness curve:** for g = 0..15, the mean over available (s, t) pairs of E(s, t) / E_fresh(s) - 1.
- 95% CIs: bootstrap over series samples (rows s, with all their runs), 2,000 resamples.

### 5. Hypotheses and decision rules
Each is decided separately for d = 3 and d = 5, at alpha = 0.01, no further correction.

- **C0 (calibration helps; precondition for rho):** over all evaluation shots, McNemar of SI vs
  RL(s) (fresh), exact two-sided, p < 0.01 with fresh having fewer errors.
- **H1 (fresh beats stale):** T_fresh = sum_s [mean over t != s of E(s, t) - E(s, s)].
  Null: the "own" prior is not special. 10,000 permutations, each assigning every row s a random
  pseudo-own column pi(s) (pi a random permutation of the 16 samples) and recomputing T with
  E(s, pi(s)) in place of E(s, s). One-sided p = (1 + #{T_perm >= T}) / 10001.
- **H2 (cost grows with age):** fit log E(s, t) = a_s + b_t + beta x g over off-diagonal cells (t != s)
  by least squares (a_s: how hard sample s is; b_t: how good prior t is). Statistic beta.
  Null: 10,000 random relabellings of the time order, the same permutation applied to rows and
  columns, recomputing g from the permuted order. One-sided p for beta > 0.
- **H3 (material cost):** (H1 or H2) AND C0 AND the lower 95% CI bound of rho_late > 0.20,
  i.e. after 8+ hours an old prior loses more than a fifth of what calibration buys.
- **H4 (calibration-free beats an old prior):** lower 95% CI bound of D_cf > 0.

Interpretation of nulls, fixed now:
- If H1 and H2 are null and the upper 95% CI bound of rho_late < 0.10: "staleness cost is
  negligible over 15 h".
- If H1 and H2 are null and the CI of rho_late reaches 0.10 or more: "inconclusive at this sample size".

Point estimates and CIs of rho_late, kappa, D_cf and the staleness curve are reported in every case.

### 6. Pipeline checks (before the confirmatory run)
1. **Test statistics on synthetic error matrices** (no decoding): 16 x 16 matrices built with
   random row effects, column effects (spreads taken from the dev 5 x 5 matrices) and Poisson noise
   at the dev error levels, one set per distance.
   - Pass/fail: over 1,000 null matrices, H1 and H2 p-values look uniform (KS p > 0.01) and reject at
     alpha = 0.01 in 0.3%-2% of cases. With a large injected effect (own-prior advantage of 10%
     fewer errors; age slope of 0.01 in log errors per sample), the matching test rejects in at
     least 95% of 200 matrices.
   - Reported, no pass/fail: rejection rates (200 matrices each) at own-prior advantages of 1%, 2%
     and 5% and age slopes of 0.001, 0.003 and 0.01. This shows what size of effect C3 can detect.
2. **End-to-end simulation smoke test** (Stim sampling, no real outcomes): for one d = 3 patch and
   the d = 5 patch, build 16 "true" models from a dev RL prior with a per-mechanism log random walk
   (total drift about 20% over 16 steps), draw "fitted priors" from them with log-normal fitting
   noise (sd 0.35, matching the observed factor 1.4 between fits), sample shots with the real run
   sizes, and run the full pipeline. 3 repeats with drift, 3 without. Reported as a smoke test:
   the drift repeats should give positive beta and T_fresh, the no-drift repeats should not.
   Not a power claim.
3. **Dev decoding:** the full pipeline runs end to end on dev samples 00-04 (a 5 x 5 version);
   CF settings chosen here. Dev numbers are never reported as results.

If check 1 fails, the pipeline has a bug: fix it and repeat section 6. Check 2 is reported as it is.

### 7. Exploratory (reported, no decision rule)
- Past-only staleness (t < s only), which is how calibration is used in practice.
- Staleness curve split by patch, basis and round count.
- Comparison with C2: the staleness curve against C2's rate staleness profile R(L).
- CF-r13: the CF estimator applied to the sample's own r = 13 detection events (no outcomes),
  used as a label-free "fresh calibration" for the other runs.
- Google's own predictions (`obs_flips_predicted.b8`) on the evaluation runs, as a reference only.

### 8. Limitations (stated in advance)
- RL priors carry large fitting noise (about 1.4x between fits an hour apart); C3 measures staleness
  on top of it, which the design keeps equal for every gap g >= 1.
- Only round counts up to 70; long d = 3 runs are near-random and carry little information.
- Correlated matching only; not Google's neural or harmony decoders.
- The device was recalibrated during the series; this is staleness as operated.
- 16 time points; d = 5 rests on one patch.

### 9. What each outcome means for later checkpoints
| Outcome | Meaning | Next |
| --- | --- | --- |
| H3 holds | An hours-old prior costs a material share of calibration's benefit | Core message of the Granath update (C5). If H4 also holds: Drift's idea (calibration-free, from own syndromes) works on real hardware in MWPM form; C4 (GNN + fingerprint) is the natural next step. |
| H1 or H2 present, H3 fails | Staleness costs errors, but a small share of the calibration gain | Report the size; C5 says drift is real but cheap over 15 h for MWPM. |
| Negligible (see section 5) | Old priors are fine over 15 h on this device | Fingerprint adaptation has little to offer here; C5 says so plainly; rethink C4 scope. |
| Inconclusive | Not enough data to say | Report CIs; consider set2 or longer-round runs. |
| H4 holds regardless of H3 | Calibration-free estimation is at least as good as an old calibrated prior | Strong, independent result for C5. |

### 10. Fixed procedure
1. Commit this file.
2. Build the pipeline on dev samples and synthetic data only; choose CF settings on dev.
3. Run the section 6 checks.
4. Freeze the code (commit), then run once on samples 05-20.
5. Report everything in `v3/notes/c3_results.md`: this file's commit hash, the frozen code's hash,
   all check results (including failures), the chosen CF settings, and any deviation, with reasons.
