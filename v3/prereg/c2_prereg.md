# Drift v3, checkpoint C2: pre-registration
## Hours-scale detector-rate drift in Google's 72Q 15-hour series

Author: Chahat Patel. Written 10 Dec 2026, before any rate statistic was computed on this data.
Commit this file before running the analysis; record its commit hash in the results note.

### 0. What was already looked at
Structure only, no rates: file listings, READMEs and metadata of set1; the sample / patch / basis /
round-count layout of all 3,780 runs; shot counts; sweep-bit block structure of every run; detection
event array shapes against each run's circuit; the frozen C1 ancilla / round mapping on all 180
configurations. Notes: `v3/notes/c2_feasibility.md`, `v3/notes/c2_structure_set1.txt`.
No firing rate, difference or trend has been computed on any run.

C1 (105Q, within-run, seconds scale) is already done: drift present at d = 3 and d = 5, R = 0.30 and
0.37, below what a W = 2,000 fingerprint resolves.

### 1. Question
Over about 15 hours of normal operation (with the device's periodic recalibration), do detector
firing rates change between time points by more than a W = 2,000-shot fingerprint can resolve?
If yes, a fingerprint carries information that a noise model calibrated once does not.

### 2. Data (fixed)
- Zenodo 13273331, `google_72Q_surface_code_d3_d5_set1.zip` (md5 checked). Subset on the VM:
  detection events, sweep bits, circuits, metadata, README.
- 21 samples (sample_00 to sample_20), each with the same 180 runs: 6 patches (five d = 3, one d = 5)
  x 2 bases x 15 round counts, 50,000 shots per run.
- **Series (confirmatory):** sample_05 to sample_20, 16 time points, run consecutively over about
  15 hours (set1 README; paper SI). Sample index is the time order. Spacing is known only on average
  (about 56 min). Times of runs inside a sample are unknown.
- **Dev set:** sample_00 to sample_04. Used only to build and debug the pipeline. Never reported as a
  result and never used as a no-drift control (it may contain real drift).
- All six patches are used, including `d3_at_q5_5`, which sits inside the d = 5 patch. d = 3 results
  pool the five d = 3 patches; d = 5 results come from the one d = 5 patch.
- Runs with fewer than 3 interior detector layers are dropped (same rule as C1).
- Random seed for every random step: 20261210.

### 3. Unit of analysis
- Detectors are mapped to (ancilla, round) with the frozen C1 mapping. Interior layers only
  (first and last detector layers excluded), as in C1.
- y(u, s, j) = per-round detection rate of unit u = (patch, ancilla) in sample s and configuration
  j = (basis, round count), averaged over all 50,000 shots and all interior rounds.
- Using all 10 blocks balances the initial-pattern effect: each pattern appears with its complement,
  so every data qubit starts in 0 and in 1 equally often.
- Units: d = 3 has 5 x 8 = 40, d = 5 has 24. J = number of configurations kept per patch.

### 4. Statistics
For each unit u, the 16 x J table y(u, s, j) is a two-way layout (sample x configuration):
- MS_sample(u): mean square of the sample means (J x variance of the 16 sample means).
- MS_inter(u): residual mean square after removing sample and configuration effects. It holds
  shot noise, pattern noise and run-specific seconds-scale drift, so the test asks for changes
  shared by all runs of a sample, i.e. hours-scale.
- F(u) = MS_sample(u) / MS_inter(u).
- Sample effect e(u, s) = sample mean minus grand mean.

Pooled statistics (separately for d = 3 and d = 5):
- **S_hours** = mean over units of F(u). Detects any change between time points.
- **S_trend** = mean over units of rho(u)^2, where rho(u) is the Spearman correlation between
  sample index (1-16) and e(u, s). Detects a monotone trend over the 15 hours.
- **Null:** 1,000 permutations. In each, for every (patch, configuration), the 16 sample labels are
  shuffled; the same shuffle is used for all ancillas of that patch and configuration. One-sided
  p = (1 + number of permuted values >= observed) / 1001.
- **Size vs fingerprint noise:**
  - sigma_hours^2 = mean over units of (MS_sample(u) - MS_inter(u)) / J;
    sigma_hours = sqrt(max(0, sigma_hours^2)). This is the SD of the true rate across time points.
  - SE_fp = median over detectors of sqrt(p(1-p)/2000), as in C1.
  - The rate difference between two time points has SD sqrt(2) x sigma_hours; the difference of two
    independent fingerprints has noise sqrt(2) x SE_fp. So **R_hours = sigma_hours / SE_fp**,
    on the same scale as C1's R.
  - 95% CI: bootstrap over units, 2,000 resamples.

### 5. Hypotheses and decision rules
Each decided separately for d = 3 and d = 5, at alpha = 0.01, no further correction.
- **H1 (hours-scale change):** S_hours p < 0.01.
- **H2 (15-hour trend):** S_trend p < 0.01.
- **H3 (trackable):** H1 or H2 present AND the lower 95% CI bound of R_hours > 1.
Point estimates and CIs of R_hours are reported in every case. Negative results are reported as they are.

### 6. Pipeline checks (before the confirmatory run)
Base data for the checks: the series with its sample labels shuffled inside every (patch,
configuration), using a fixed shuffle drawn with the seed. This destroys any real time structure,
so the checks reveal nothing about the confirmatory answer.
- **False alarm:** 50 repeats (a new base shuffle each), 200 permutations each. S_hours and
  S_trend must each give p >= 0.01 in at least 45 of 50.
- **Power (H1):** 50 repeats. In each, pick 25% of units at random and a random 8 of the 16 samples;
  in every run of those samples, add detection events at shot level (as in C1) for an expected
  per-round rate increase of 2 x SE_fp. This gives a sample-level SD of 1 x SE_fp. Pass: S_hours
  p < 0.01 in at least 40 of 50.
- **Power (H2):** 50 repeats. Pick 25% of units; add a linear ramp over the 16 samples from 0 to
  3.25 x SE_fp (sample-level SD 1.0 x SE_fp). Pass: S_trend p < 0.01 in at least 40 of 50.
- If a power check fails at a distance, the confirmatory run is still done once, and a null there
  is reported as "underpowered at 1 x SE_fp".
- If a false-alarm check fails, the pipeline has a bug: fix it on dev data and repeat section 6.
  The dev set (samples 00-04) is never used for the false-alarm check.

### 7. Exploratory (reported, no decision rule)
- **Staleness profile:** for lag L = 1..15 samples, D(L) = mean over units and sample pairs
  (s, s+L) of (e(u,s) - e(u,s+L))^2, minus its permutation-null mean. R(L) = sqrt(max(0, D(L))) /
  (sqrt(2) x SE_fp). How fast a noise model calibrated at one time point goes stale.
- **Recalibration steps:** the paper says the device was recalibrated between every four runs, but
  not where. Compare mean squared adjacent differences of e at the boundaries 08|09, 12|13, 16|17
  (groups of four from sample_05; an assumption) against the other 12 adjacent boundaries.
- **Same-device seconds scale:** the frozen C1 code (half-block S_fluct, S_trend, R) on the series
  runs, so hours and seconds can be compared on one device.
- **Per patch:** S_hours and R_hours for each patch; agreement of sample effects between
  `d3_at_q5_5` and the d = 5 patch on shared qubits.
- **Splits:** by basis and by round count.

### 8. Limitations (stated in advance)
- No collection times: only sample order and an average spacing of about 56 min.
- The device was recalibrated during the series, so this measures drift as operated, not
  uncontrolled drift.
- 72Q is a different processor from C1's 105Q.
- 16 time points; d = 5 rests on one patch.

### 9. What each outcome means for later checkpoints
| Outcome | Meaning | Next |
| --- | --- | --- |
| H1 and H2 null (checks passed) | Rates stable over 15 h at fingerprint resolution | On Google hardware, per-detector adaptation has little to track at seconds or hours scale. C5 says so plainly. C3 narrows to large bursts (simulation); C4 (GNN) next. |
| H1 or H2 present, H3 fails | Hours-scale drift exists but below per-entry fingerprint noise | C3 becomes "pooled fingerprint": average over rounds / neighbouring ancillas or a larger W, and test whether that resolves it. |
| H3 holds | Hours-scale drift a fingerprint can track | C3 becomes a real-data replay on this series: fingerprint-conditioned decoding vs a noise model calibrated once at sample_05, using the staleness profile. |

### 10. Fixed procedure
1. Commit this file.
2. Build the pipeline on the dev set (samples 00-04) and on label-shuffled series data only.
3. Run the checks in section 6.
4. Freeze the code (commit), then run once on the series.
5. Report everything in `v3/notes/c2_results.md`: this file's commit hash, the frozen code's hash,
   all check results (including failures), and any deviation from this file, with reasons.
