# C3 audit: independent recomputation and provenance checks

Date 2026-12-11. This audits `v3/notes/c3_results.md` (commit 2630e48) against the pre-registration
`v3/prereg/c3_prereg.md` (4ca7471).

- **Script:** `v3/scripts/c3_audit.py`. It does **not** import or run `c3_analysis.py`.
- **What it reads:**
  - the per-run error-bit cache `~/data/google_qec/c3_cache/confirm/` (768 files);
  - the raw data (for check c);
  - `cf_settings.json`, `confirm_main.json` and `logs/confirm.log`;
  - git metadata;
  - the reported numbers, parsed from the tables and text of `c3_results.md`.
- **Output:** `v3/results/c3/audit.json`.
- **Command:** `OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/c3_audit.py` (about 80 s).
- **Flag rule:** any relative difference above 0.5% from the reported number is flagged. Counts must
  match exactly.

## Verdict

| item | result |
|---|---|
| Cache integrity: 768 files; stored counts = popcount of the stored error bits for every arm; no stray or temporary files | **PASS** |
| Recomputed E_fresh, E_late, G, rho_late, D_cf, kappa and the staleness curve at g = 1, 8, 15, both distances (also E_SI, E_CF and the 8+ h loss) | **PASS**: 0 of 28 numbers flagged; largest difference 0.20% |
| Samples where CF beats the 8+ h prior (and where the 8+ h prior is worse than fresh) | **PASS**: 15/16 (d=3), 16/16 (d=5), as reported |
| (a) One confirm run on commit b209be3, with no restart that changed code | **PASS** (see the caveat below: the log does not print a hash) |
| (b) No r = 13 run in the evaluation set | **PASS** |
| (c) Each RL prior used comes from the sample named | **PASS**: bit-exact for all 768 prior files |

**One additional finding (not requested, post hoc):** the d=3 H4 result rests almost entirely on one
patch. See the last section. It does not change any registered decision, but it should be recorded as
a caveat in `c3_results.md`.

## Recomputation from the cache (prereg section 4 definitions)

E(s, t) is the sum of errors over a sample's evaluation runs. The CF arm is the one in
`cf_settings.json`: `CF:1:0.0` at d=3 and `CF:1:0.5` at d=5.

| quantity | d=3 audit | d=3 reported | d=5 audit | d=5 reported |
|---|---|---|---|---|
| Σ E_fresh | 6,672,122 | 6,672,122 | 788,628 | 788,628 |
| Σ E(s, SI) | 7,040,893 | 7,040,893 | 827,033 | 827,033 |
| Σ E_late (g ≥ 8) | 6,897,407.0 | 6,897,407 | 832,391.2 | 832,391 |
| Σ E(s, CF) | 6,787,728 | 6,787,728 | 800,931 | 800,931 |
| G | 368,771 | 368,771 | 38,405 | 38,405 |
| lost after 8+ h | 225,285.0 | 225,285 | 43,763.2 | 43,763 |
| rho_late | 0.61091 | 0.611 | 1.13952 | 1.140 |
| D_cf | 109,679.0 | 109,679 | 31,460.2 | 31,460 |
| kappa | 0.48685 | 0.487 | 0.71887 | 0.719 |
| curve g = 1 | +0.4398% | +0.44% | +0.6989% | +0.70% |
| curve g = 8 | +2.3652% | +2.37% | +4.5293% | +4.53% |
| curve g = 15 | +4.5708% | +4.57% | +7.1199% | +7.12% |
| CF beats the 8+ h prior | 15/16 | 15/16 | 16/16 | 16/16 |
| 8+ h prior worse than fresh | 16/16 | 16/16 | 16/16 | 16/16 |

- All differences come from rounding in the note. The largest is 0.20% (d=3, g = 8).
- The same numbers recomputed from the cache equal the pipeline's `confirm_main.json` exactly.
- Confidence intervals and the H1/H2 permutation p-values were not recomputed. They need the pipeline's
  random streams, and the task did not ask for them.

## (a) One run on b209be3: PASS

The confirm log does not print a commit hash, so this is established from three kinds of evidence.

- **The log shows one uninterrupted pass from an empty cache:**
  - 31 progress lines, every one of the form `k/768 jobs`.
  - k rises from 25 to 768, and the elapsed time from 1,394 s to 6,032 s.
  - There is exactly one `wrote …/confirm_main.json` line and no other line: no traceback, no `skip`,
    no refusal.
  - Finished runs are skipped on a restart, so a resumed run would show a denominator below 768.
    Every line shows 768.
- **The code is the frozen code:**
  - `c3_analysis.py` and `cf_settings.json` were last changed in commit b209be3.
  - Both files on disk are byte-identical to b209be3's blobs (`git hash-object` against
    `git rev-parse b209be3:<file>`).
  - Their modification times (10 Dec 19:00:40 and 18:57:04 UTC) are earlier than the freeze commit, so
    neither was edited during the run.
- **The timeline (11 Dec, UTC) is consistent:**

  | event | time |
  |---|---|
  | Freeze commit | 10:20:50 |
  | Log file created | 10:21:08 |
  | First cache file | 10:26:50 |
  | Last cache file | 12:01:41 |
  | `confirm_main.json` written | 12:01:42 |

  - All 768 cache files fall inside the run, and none is a temporary file.
- **Caveat:** file times can in principle be altered, and the log does not record what code the process
  loaded. All the evidence is consistent with one run on b209be3, and none points to a restart.

## (b) No r = 13 in the evaluation set: PASS

- **Round counts in the cache:** {10, 30, 50, 70}.
- **Round counts in the data:** 1, 10, 13, 30, 50, 70, 90, …, 250. The prereg rule (2 ≤ r ≤ 70,
  r ≠ 13) gives exactly {10, 30, 50, 70}.
- **The cache is the full grid:** 16 series samples × 6 patches × 2 bases × 4 round counts = 768 runs.
  It contains no other samples.
- **CF-r13 still reads r = 13:** the exploratory arm reads r = 13 *detection events* (no outcomes), as
  section 7 registers. Its r = 13 runs are never evaluated.

## (c) Each RL prior comes from the sample named: PASS

**Method:**
- For each of the 48 (patch, basis, r) configurations, one series sample was drawn at random
  (seed 20261211).
- The first 10,000 shots of that run were re-decoded with each of the 16 RL prior files, read directly
  from `sample_t/<patch>/<basis>/rNN/decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem`.
- The decoder is PyMatching 2.4.0 correlated matching, built with
  `Matching.from_detector_error_model(dem, enable_correlations=True)`.
- Each result was compared with **every** cached RL arm of that run.
- This covers all 768 prior files used (16 samples × 48 configurations), because a prior file is the
  same whichever run it decodes.

**Result:**
- Every prior file reproduces the arm named after its own sample **bit-for-bit**: agreement 1.0 in all
  768 cases.
- The best agreement with any other arm is 99.25% (median 92.6%).
- In every configuration the 16 prior files are all different (sha256), so the test can tell them apart.

**Supplementary check, Google's own predictions:** Google's RL-pathway predictions
(`obs_flips_predicted.b8`) agree best with our arm for the run's own sample in 399 of 768 runs (52%,
against 6% by chance).
- Otherwise the best match is usually a nearby sample: gap 1 in 90 runs, gap 2 in 80.
- Our decoder is not Google's (prereg section 8), so this does not contradict (c). The largest
  mismatches point to the finding below.

## Additional finding (post hoc, not requested): d=3 H4 rests on one patch

The large Google mismatches cluster in `d3_at_q7_5`. That led to these point-estimate sensitivities
(no CIs), computed from the same cache:

| d=3, patch left out | rho_late | D_cf | kappa | CF beats the 8+ h prior |
|---|---|---|---|---|
| none (as reported) | 0.611 | 109,679 | 0.487 | 15/16 |
| `q3_5` | 0.759 | 130,896 | 0.609 | 16/16 |
| `q5_3` | 0.629 | 71,154 | 0.402 | 13/16 |
| `q5_5` | 0.594 | 93,971 | 0.555 | 14/16 |
| `q5_7` | 0.680 | 140,798 | 0.678 | 16/16 |
| **`q7_5`** | **0.413** | **1,898** | **0.014** | **7/16** |

- **`d3_at_q7_5` alone gives D_cf = 107,781, which is 98% of the d=3 total.** Without that patch, CF
  and the 8+ h prior are level at d=3.
  - rho_late stays at 0.41 without it, above H3's 0.20 threshold as a point estimate.
- **The patch's early-hour priors are unusual:**
  - Across all 768 prior files, the median of the largest mechanism probability is 0.054.
  - 19 (sample, patch, basis) priors have a mechanism above 0.1. That is 76 files across the 4 round
    counts.
  - 11 of the 19 are in `d3_at_q7_5`, all from samples 05–11 (largest 0.305, `sample_08` X).
  - 5 are in the d=5 patch (samples 05, 06, 08, 10, 11) and 3 in `d3_at_q5_3` (samples 19, 20).
- **These priors decode badly with PyMatching, even on their own hour:**
  - Our fresh arm makes 7.4% more errors than Google's own predictions on `q7_5`, against 4.8–5.8% on
    the other d=3 patches and 2.7% at d=5.
  - Example (one-off diagnostic, first 10,000 shots of `sample_06` `q7_5` Z r70):
    - Google: LER 0.383.
    - PyMatching with `sample_06`'s own prior (largest p 0.19): 0.430.
    - With `sample_07`'s prior: 0.388; with `sample_12`'s: 0.387.
  - So these priors also inflate the 8+ h stale cost for the late samples that use them, and that is
    what CF is compared against.
- **d=5 does not depend on one basis:**
  - X: rho_late 0.893, D_cf 10,862, kappa 0.69.
  - Z: rho_late 1.349, D_cf 20,598, kappa 0.74.
  - CF beats the 8+ h prior in 16/16 samples in each basis.
- **What this audit does not settle:** whether the large mechanisms are real device drift (for example
  a transient defect the fit captured) or a mismatch between these RL priors and PyMatching. Google's
  decoder is much better with the same files.

**Recommendation:**
- Keep the registered decisions; this is post hoc.
- Add a labelled post hoc caveat to `c3_results.md`: the d=3 H4 result is carried by `d3_at_q7_5`,
  whose early-hour priors contain unusually large mechanisms. d=5 holds in both bases.
