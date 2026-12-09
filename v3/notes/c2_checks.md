# C2: pipeline build and section 6 checks

Date 2026-12-10 IST. Pre-registration: `v3/prereg/c2_prereg.md` (commit c4f8d72).
- The prereg was written on 10 Dec 2026 IST.
- The commit shows 9 Dec (2026-12-09 20:22 +0000) because the VM clock is UTC. That is 10 Dec,
  01:52 IST.
- No deviation.
Section 10 steps 2–3 only.

- **Nothing was computed on the unshuffled series.** The series was used only after shuffling its
  sample labels inside every (patch, configuration), as section 6 specifies.
- The dev set (samples 00–04) was used only to run and debug the pipeline. Per section 2 its numbers
  are not reported.
- Code: `v3/scripts/c2_analysis.py`, uncommitted. Freeze it at step 4.
- Outputs: `v3/results/c2/{check_d3, check_d5, shuffled_series_main, dev_main, dev_seconds_d3, dev_seconds_d5}.json`.
- Logs: `v3/results/c2/logs/`.

## Section 6 results (label-shuffled series, 16 samples × 28 configurations)

| | d = 3 | d = 5 |
|---|---|---|
| units / injected per repeat (25%) | 40 / 10 | 24 / 6 |
| SE_fp (frozen C1 definition, see clarification 4) | 0.005437 | 0.005818 |
| **False alarm**, S_hours p ≥ 0.01 (need ≥ 45/50) | **50/50** | **50/50** |
| **False alarm**, S_trend p ≥ 0.01 (need ≥ 45/50) | **50/50** | **50/50** |
| null p range, S_hours / S_trend | 0.030–1.00 / 0.020–0.99 | 0.015–1.00 / 0.030–1.00 |
| median S_hours / S_trend, no injection | 1.015 / 0.059 | 1.021 / 0.063 |
| **Power H1**, +2 SE_fp in 8 of 16 samples, S_hours p < 0.01 (need ≥ 40/50) | **50/50** | **50/50** |
| median S_hours, H1 injection | 27.7 | 21.1 |
| **Power H2**, ramp 0 → 3.25 SE_fp, S_trend p < 0.01 (need ≥ 40/50) | **50/50** | **50/50** |
| median S_trend, H2 injection | 0.279 | 0.279 |

**All checks pass at both distances.**
- 200 permutations per repeat, so the smallest attainable p is 0.005.
- Every H1 repeat reached that minimum, and so did every H2 repeat except one d=5 repeat at
  p = 0.010 (2/201).
- Null references: E[S_hours] ≈ 1, and E[S_trend] = E[ρ²] = 1/15 = 0.067 for 16 samples.
- S_trend is insensitive to the H1 step (H1-repeat p_trend median 0.56), which is the intended
  difference between the two tests. The H2 ramp raises S_hours too, as expected for any change.

Under section 9, both power checks passing means a confirmatory null would read as "rates stable
over 15 h at fingerprint resolution", not "underpowered".

## Pipeline tests (not results)

- **Synthetic** (no real data):
  - Each permutation shuffles every configuration's sample axis, with one shuffle shared by a
    patch's ancillas and different shuffles across configurations.
  - **Null calibration over 300 repeats:** p < 0.05 in 5.0% (S_hours) and 3.3% (S_trend) of repeats,
    with mean p 0.51 and 0.51. E[S_trend] = 0.069 against the theoretical 0.067.
  - σ_hours recovers an injected sample-level SD (0.00305 against 0.0029–0.0030).
  - Injection on totals adds the target per-round rate (0.00499 against 0.005) and touches only the
    chosen cells.
  - A ramp is caught by S_trend; a step is caught by the staleness profile and the recalibration
    comparison.
- **Shuffled series, full sections 4–5 and 7 run** (`shuffled_series_main.json`, fixed shuffle):
  null-like as it should be.
  - d=3: S_hours 0.975 (p 0.61), S_trend 0.067 (p 0.46).
  - d=5: S_hours 1.05 (p 0.32), S_trend 0.059 (p 0.51).
  - R_hours = 0 at both.
  - All exploratory parts produced finite output: staleness L = 1–15, recalibration boundaries
    08|09, 12|13, 16|17 against the 12 others, per-patch results, shared-qubit agreement, 16 splits.
- **Dev set** (`dev_main.json`, `dev_seconds_d*.json`): the pipeline runs end to end with finite
  output. Its numbers are not reported (prereg section 2).
- **Not run:** the seconds-scale exploratory part on the series. It would use real within-run shot
  order on series data, so it runs only at step 4.

## Implementation clarifications (to record as deviations or clarifications at step 5)

1. **Rates and injection.** y = C / N, where C is the interior detection events of the ancilla over
   all 50,000 shots and N = 50,000 × n_int.
   - Section 6 asks for shot-level injection "as in C1": each non-firing interior detector is set to
     1 with probability q = δ / (1 − y).
   - That adds exactly Binomial(N − C, q) events to the run total. Only y enters the C2 statistics,
     so injection is applied to totals; this is exact in distribution.
   - This needs per-run totals only, cached in `~/data/google_qec/c2_cache/` (3 MB, outside the
     repo).
2. **"25% of units"** means round(0.25 × U), drawn without replacement each repeat:
   10 of 40 units (d=3), 6 of 24 (d=5).
3. **Base shuffles.**
   - The power checks use the prereg's "fixed shuffle drawn with the seed", stream [20261210, 10, d].
     Each repeat varies only the injected units, samples and Binomial draws.
   - The false-alarm repeats draw a new base shuffle each time ("a new base shuffle each").
   - "8 of the 16 samples" and the ramp's sample order refer to positions in the shuffled series.
4. **SE_fp is computed by the frozen C1 function** `c1_analysis.se_fp` (commit 4887daa), as section 4
   requires: the median over (run, ancilla) of √(p(1−p)/2000), with p the per-round rate of that
   ancilla in that run.
   - In C2 a run is (patch, sample, configuration), so one (run, ancilla) pair is one (unit, sample,
     configuration) cell. Its rate y is passed to the frozen function unchanged.
   - The bootstrap calls the same function on the cells of each resample of units.
   - **Record of the two candidate definitions**, on the label-shuffled series (both are
     shuffle-invariant):

     | | d = 3 | d = 5 |
     |---|---|---|
     | median over (run, ancilla) cells: frozen C1 definition, **used** | 0.005437 | 0.005818 |
     | median over units (patch, ancilla) of the unit's pooled rate: not used | 0.005458 (+0.4%) | 0.005894 (+1.3%) |

   - The first version of this pipeline computed the same cell median with its own code. Switching to
     the frozen function changed no number: after the switch, `check_d3`, `check_d5`,
     `shuffled_series_main` and `dev_main` were rerun, and all are identical to the earlier outputs
     apart from runtime and logging fields.
   - The earlier outputs are archived in `v3/results/c2/superseded_pre_C1se/`.
5. **MS_sample** uses ddof = 1: J × Σ_s (sample mean − grand mean)² / (S − 1). MS_inter has
   (S − 1)(J − 1) degrees of freedom.
6. **Configurations:** J = 28 per patch (2 bases × 14 round counts). The `r01` runs are dropped
   (0 interior layers, section 2 rule).
7. **Splits** (by basis: J = 14; by round count: J = 2) reuse the main analysis's permutations
   restricted to those configurations. This is valid because permutations are drawn independently
   per configuration.
8. **Exploratory additions.** I added a permutation p for the recalibration-boundary ratio, and for
   the shared-qubit agreement (mean Pearson r of e over samples across the 8 shared ancillas of
   `d3_at_q5_5` and `d5_at_q5_5`). These are descriptive extras with no decision rule.
9. **Seconds scale** (section 7) runs the frozen C1 `run_stats`, `group_tests`, `drift_ratio` and
   `bootstrap_R` per run (1,000 permutations, 2,000 bootstrap resamples). It uses C2 random streams
   [20261210, 30, sample, run index].
10. **Mapping** is the frozen C1 `interior_index` (imported from `c1_analysis.py`).
    `confirm` refuses to run unless `c2_analysis.py`, `c1_analysis.py` and `google_qec.py` are all
    committed and unchanged.

## Step 4 (when frozen)

`.venv/bin/python -I scripts/c2_analysis.py confirm`
- The main analysis takes seconds.
- The seconds-scale part over 2,688 series runs takes about 17 minutes with 8 workers. That is
  scaled from the dev run: 840 runs in 318 s.
