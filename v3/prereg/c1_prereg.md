# Drift v3, checkpoint C1: pre-registration
## Fast detector-rate drift in Google's 105Q surface-code data

Author: Chahat Patel. Written 8 Dec 2026, before any drift statistic was computed on this data.
Commit this file before running the analysis; record its commit hash in the results note.

### 0. What was already looked at (C0)
Only data structure, no rate statistics: detection-event shapes of `d3_at_q6_7/Z/r13` and
`d5_at_q6_5/Z/r13`, a check that detection events recompute exactly from measurements and sweep
bits, and the sweep-bit block structure of all 420 runs. No firing rate, half-to-half change or
burst statistic has been computed on any run.

### 1. Question
On real hardware (Willow, 105Q), do detector firing rates change within a run by more than a
W = 2,000-shot fingerprint can resolve? If not, the fingerprint has nothing to track at this timescale.

Scope: within-run only. One run is roughly 1-14 s of device time, so this tests sub-second to
few-second changes (bursts, fast TLS). Minutes-to-hours drift is out of scope; it needs the 72Q
"16 runs over 15 hours" series and gets its own pre-registration (C2).

### 2. Data (fixed)
- Zenodo 13273331, `google_105Q_surface_code_d3_d5_d7.zip` (md5 checked, 420 runs, 50,000 shots each).
- d = 3 (270 runs) and d = 5 (120 runs), both bases, all round counts. d = 7 is not used.
- Shot index is taken as acquisition order. This is an assumption: Google does not document it.
  If it is wrong, a null result means "no drift visible in file order", not "no drift".
- Each run has 10 contiguous blocks of 5,000 shots with initial patterns A, ~A, ..., E, ~E.
- **Dev set:** all runs of patch `d3_at_q6_7` (both bases, 30 runs). Used only to build and test the
  pipeline. Excluded from every confirmatory result.
- **Confirmatory set:** all other d = 3 runs (240) and all d = 5 runs (120).
- Random seed for every random step in this file: 20261208.

### 3. Unit of analysis
- Detectors are mapped to (ancilla, round) using the detector coordinates in each run's circuit.
- For each run, ancilla a and shot s: c(a, s) = number of detection events of ancilla a in the
  interior rounds (first and last detector layers excluded). Per-round rate p(a) = mean of c / number
  of interior rounds.
- Runs with fewer than 3 interior rounds are dropped (rule fixed now, whatever their count).
- Windows never cross a block boundary: each 5,000-shot block is split into a first half and a
  second half of 2,500 shots. This removes the initial-pattern confound.

### 4. Statistics
For run r, ancilla a, block b: z(r,a,b) = Welch z of the mean of c, second half minus first half,
using the empirical per-shot variances (shots are i.i.d. under the null).

- **S_fluct** = mean of z^2 over all (r, a, b). Detects any half-to-half change.
- **S_trend** = mean over (r, a) of (sum_b z(r,a,b) / sqrt(10))^2. Detects a change with the same
  sign in every block, i.e. a trend across the run.
- **Null:** 1,000 permutations that shuffle shot order inside each block (keeps pattern effects,
  destroys time order). One-sided p = (1 + number of permuted values >= observed) / 1001.
  Computed separately for d = 3 and d = 5.
- **Drift size vs fingerprint noise:**
  - dp(r,a,b) = per-round rate of the second half minus the first half.
  - sigma_drift^2 = mean(dp^2) over all (r,a,b) minus the mean of the same quantity over the
    permutations (the noise part). sigma_drift = sqrt(max(0, sigma_drift^2)).
  - SE_fp = median over detectors of sqrt(p(1-p)/2000): the noise of one fingerprint entry.
  - A change between two independent fingerprints has noise sqrt(2) x SE_fp, so
    **R = sigma_drift / (sqrt(2) x SE_fp)**. R > 1 means real changes exceed what two fingerprints
    would differ by from noise alone.
  - 95% CI for R: bootstrap over runs, 2,000 resamples (per-run permutation means resampled with
    their runs).

### 5. Hypotheses and decision rules
Each is decided separately for d = 3 and d = 5, at alpha = 0.01, with no further correction.
- **H1 (fast fluctuation):** S_fluct permutation p < 0.01 → fast drift preset.
- **H2 (within-run trend):** S_trend permutation p < 0.01 → trend present.
- **H3 (trackable):** H1 or H2 present AND the lower 95% CI bound of R > 1 → drift is larger than
  the fingerprint can resolve at W = 2,000 ("trackable").
Point estimates of R and its CI are reported in every case. Negative results are reported as they are.

### 6. Power check (before touching the confirmatory set)
Injected drift: in the second half of every block, for 10% of ancillas (chosen at random per
repeat), set extra detection events to 1 with the probability needed for an expected per-round
rate increase of 1 x SE_fp.
- **d = 3:** on the dev set.
- **d = 5:** on 30 randomly chosen d = 5 runs, each first shuffled inside every block (this
  destroys any real time-order signal, so nothing is learned about the confirmatory answer).
- 50 repeats each, 200 permutations per repeat.
- Pass: S_fluct p < 0.01 in at least 40 of 50 repeats (80% power).
- If a distance fails, its confirmatory analysis is still run once, and a null result there is
  reported as "underpowered at 1 x SE_fp", not as "no drift". No tuning on confirmatory data.

Also, on the same shuffled / dev data with no injection, S_fluct and S_trend must give p >= 0.01 in
at least 45 of 50 repeats (false-alarm check). If not, the pipeline has a bug: fix it on dev data
and repeat section 6.

### 7. Exploratory (reported, no decision rule)
- **Bursts:** per run, total detection events per shot, in non-overlapping 500-shot windows inside
  blocks (10 per block). Flag a window if its mean exceeds the block mean by more than 6 standard
  errors (block SD / sqrt(500)). Report count and rate per second of estimated device time. Any
  d = 5 run with a flagged window is saved as a real-data burst test case for C3.
- **Pattern effect:** size of the A vs ~A rate difference per ancilla (descriptive; it is the
  confound the half-block design avoids).
- **First-block effect:** block 1 vs the rest.
- **Splits:** H1-H3 statistics by basis (X / Z) and by round count.

### 8. What each outcome means for later checkpoints
| Outcome | Meaning | Next |
| --- | --- | --- |
| H1 and H2 null (power check passed) | Rates are stationary within seconds on Willow | Faster fingerprint (C3) stays a simulation question for burst regimes; say so in the Granath update (C5). Do C2 (72Q hours-scale) next. |
| H1 and H2 null (power check failed) | Underpowered at 1 x SE_fp | Report as such; C2 next. |
| H1 or H2 present, H3 fails | Drift exists but is below what W = 2,000 can see | Same as the first row; note that a larger W or pooled rates would be needed. |
| H3 holds | Real drift a fingerprint could track | C3 as planned, and add the real runs as a replay test. |
| Bursts found (exploratory) | Real burst examples exist | Use them in C3 alongside the v2 cosmic regime. |

### 9. Fixed procedure
1. Commit this file.
2. Build the pipeline on the dev set only.
3. Power and false-alarm checks (section 6).
4. Freeze code (commit), then run once on the confirmatory set.
5. Report everything in `v3/notes/c1_results.md`: this file's commit hash, the frozen code's
   commit hash, all check results (including failures), and any deviation from this file, with reasons.n
