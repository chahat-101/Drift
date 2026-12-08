# C1: pipeline build (dev set) and section 6 checks

Date 2026-12-08. Pre-registration: `v3/prereg/c1_prereg.md` (commit 92b1162).
Section 9 steps 2–3 only. **The confirmatory set was not analysed.** Its d=5 runs were read
only for the section 6 check, and only after shuffling inside blocks, as the prereg specifies.
Code: `v3/scripts/c1_analysis.py` (uncommitted; freeze it at step 4).
Outputs: `v3/results/c1/{dev_main, check_d3_dev, check_d5_shuffled, check_d3_dev_shuffled}.json`, logs in `v3/results/c1/logs/`.

## Section 6 results

| check | data | power (S_fluct p < 0.01, need ≥ 40/50) | false alarm S_fluct (p ≥ 0.01, need ≥ 45/50) | false alarm S_trend (need ≥ 45/50) | verdict |
|---|---|---|---|---|---|
| d=3, as written | dev, 28 runs, unshuffled | 50/50 | **0/50** | **0/50** | power passes trivially; false alarm **fails** (see below) |
| d=5, as written | 30 random d=5 runs, reshuffled inside blocks each repeat | **50/50** | **50/50** | **49/50** | **pass** |
| d=3, counted per D1 | dev, 28 runs, reshuffled inside blocks each repeat | **50/50** | **49/50** | **49/50** | **pass** |

Details:

| | SE_fp (= injected per-round rise) | units injected per repeat | median S_fluct, injected | median S_fluct, no injection | median S_trend, no injection |
|---|---|---|---|---|---|
| d=3 dev | 0.00577 | 22 of 224 (run, ancilla) | 27.7 | 22.0 | 19.8 |
| d=5 shuffled | 0.00587 | 72 of 720 | 6.70 (min 5.59) | 1.004 | 1.000 |
| d=3 dev shuffled | 0.00577 | 22 of 224 | 6.49 | 0.997 | 1.002 |

200 permutations per repeat, so the smallest possible p is 1/201 = 0.005.
- In the unshuffled d=3 check, every repeat (injected or not) gave that minimum for both statistics.
- Power had a wide margin at 1 × SE_fp: every injected repeat in both distances gave p = 0.005.

### Why the d=3 false-alarm check "fails", and the decision it needs

Section 6 runs the d=3 checks on the dev set as it is, so the no-injection repeats are the real dev
data with only the permutation draws changing. The dev data carry strong within-run structure:
S_fluct = 22.0 and S_trend = 19.8 against a null of ≈ 1 (see below). So the d=3 false-alarm check
measures the data, not the pipeline. For the same reason, the d=3 power check cannot fail.

Evidence that this is not a pipeline bug:
- The same pipeline on the same dev runs, shuffled inside blocks, gives 49/50 and 49/50 with null
  medians 0.997 and 1.002. It also detects the injection 50/50.
- d=5 shuffled gives 50/50 and 49/50.
- Synthetic tests:
  - The mask-based permutation equals an explicit split, max diff 4e-13.
  - i.i.d. data give S_fluct ≈ 0.99 with roughly uniform p.
  - Injection gives the target per-round rise: 0.00575 vs 0.00571.
  - Injection touches only second halves and exactly 10% of units.

Section 6 says a failed false-alarm check means "the pipeline has a bug: fix it on dev data and
repeat section 6". No bug was found, so I changed nothing.
This was resolved by deviation D1 below.

## Deviations (decided 8 Dec 2026, before any confirmatory statistic)

**D1. d=3 section 6 checks use the dev set shuffled inside blocks.**
The section 6 d=3 power and false-alarm checks are counted on the dev set shuffled inside blocks,
the same as for d=5.
- **Reason:** as written, the checks ran on unshuffled dev data, which contains real within-run
  structure. So they measured the data, not the pipeline (0/50 false-alarm passes).
- **Results on shuffled dev:** power 50/50; false alarm 49/50 (S_fluct) and 49/50 (S_trend).
  Both pass.
- **Scope:** the confirmatory tests (sections 4–5) are unchanged.

**D2. "10% of ancillas" (section 6).** This means 10% of all (run, ancilla) pairs in the check set,
rounded and drawn without replacement each repeat: 22 of 224 pairs for d=3 and 72 of 720 for d=5.
10% of the 8 ancillas of a single d=3 run would be 0.8.

**D3. d=5 power-check runs (section 6).** The 30 d=5 runs are drawn from the 112 d=5 runs with at
least 3 interior rounds, using random stream [20261208, 3], so all 30 are usable.

**D4. r01 runs dropped (section 3).** n_int = rounds − 1, so the rule "fewer than 3 interior rounds
are dropped" removes exactly the `r01` runs (0 interior rounds). That leaves 28 dev runs,
**224 d=3 confirmatory runs** (from 240) and **112 d=5 confirmatory runs** (from 120).

**Note on the burst rule (section 7, unchanged).** The rule's noise scale is block SD / √500, which
assumes i.i.d. shots inside a block. So slow within-block drift will also trigger it, not only
isolated bursts. The rule stays as written, and burst results are reported with this caveat.

## Pipeline output on the dev set (sections 4, 5, 7; excluded from confirmatory results)

28 runs (`d3_at_q6_7`, X and Z, r10–r250; both `r01` runs dropped, 0 interior layers), 1,000 permutations, 2,000 bootstrap resamples.

| | value | permutation null mean | p |
|---|---|---|---|
| S_fluct | **22.04** | 1.002 | 0.001 (minimum) |
| S_trend | **19.79** | 1.000 | 0.001 (minimum) |
| sigma_drift (per-round rate) | 0.00454 | | |
| SE_fp | 0.00577 | | |
| **R** | **0.556**, 95% CI [0.478, 0.637] | | |

The dev decision rules would give H1 and H2 present and H3 failing. That matches the third row of
section 8: drift exists, but it is below what W = 2,000 resolves. This is the dev set, so it is not a
C1 result, but it strongly hints at what the confirmatory run will show.

Splits (exploratory):
- Basis X: S_fluct 28.3, R 0.63. Basis Z: S_fluct 15.8, R 0.47.
- By round count, S_fluct is near null only at r13 (1.08, p = 0.25) and r10 (2.7). Every other
  round count is between 10.9 and 75.8, and R is between 0.39 and 0.90 for each.
  Each round count has only 2 runs.

Exploratory section 7:
- **Pattern effect (A vs ~A):** RMS per-round difference 0.0039 against a noise RMS of 0.0009
  (mean |z| 2.9). The complement pairs really differ in rate, so splitting at half-blocks was needed.
- **First-block effect:** block 0 minus blocks 1–9 has mean −0.0004, RMS 0.0031 against noise
  0.0007, and mean z −1.1 (45% positive). There is a spread, with little consistent sign.
- **Bursts:** 202 of 2,800 windows flagged (6-SE rule), about 1.1 per second of estimated device
  time, in 22 of 28 runs. **Caveat:** this rule uses the block SD / √500 as its noise scale, which
  assumes shots are i.i.d. inside a block. With the half-to-half drift above, slow within-block
  changes also exceed 6 SE. So most flags probably reflect drift rather than isolated bursts.
  The rule is fixed by the prereg; this is a note for interpreting it at step 5.
  - There are no d=5 test cases, because dev is d=3 only.

## Implementation clarifications (items 1, 4 and 6 are recorded formally as D2, D3 and D4)

1. **"10% of ancillas"** means 10% of all (run, ancilla) units in the check set, rounded and drawn
   without replacement each repeat: 22 of 224 (d=3), 72 of 720 (d=5).
   Per-run 10% of 8 ancillas would be 0.8.
2. **Injection** is applied to the counts as c += Binomial(n_int − c, q), q = SE_fp / (1 − p(a)),
   in the second half of every block. That is the same in distribution as setting each non-firing
   interior detector of that ancilla to 1 with probability q.
3. **SE_fp "median over detectors"** is the median over (run, ancilla) of √(p(1−p)/2000), with p the
   per-round rate of that ancilla in that run. The bootstrap recomputes it on each resample of runs.
4. **The d=5 check runs** were drawn from the 112 d=5 runs with at least 3 interior layers, using
   stream [20261208, 3], so all 30 are usable. They were reshuffled inside blocks independently in
   every repeat, before anything was computed.
5. **The d=3 checks** were first run on unshuffled dev data as written. The shuffled version is
   the one counted (D1).
6. **Interior layers** are the detector layers with t strictly between the first and last t.
   Each interior detector is `DETECTOR(x, y, t, x, y, t-1)`, mapped to ancilla (x, y). The code
   asserts that every interior layer holds each ancilla exactly once. This gives n_int = rounds − 1,
   so only the `r01` runs are dropped (d=3: 30 → 28 dev runs and 240 → 224 confirmatory runs;
   d=5: 120 → 112).
7. **Burst windows** use total detection events per shot over all detectors, including the first
   and last layers. Device time is estimated as 50,000 × rounds × 1.1 µs.
8. **Seeds:** every random stream is `np.random.default_rng([20261208, step, ...])`. The step ids
   are listed in `c1_analysis.py`.
9. **Permutation null implementation:** shuffling a block and splitting it in half is the same as
   drawing a random 2,500-shot "second half". It is implemented as 0/1 masks times the count matrix,
   checked against explicit splitting. The same permutation applies to all ancillas of a shot, and
   draws are independent across runs and blocks.

## Not done

- No confirmatory analysis.
  - `c1_analysis.py confirm` exists but refuses to run while the script has uncommitted changes.
- No commit.
- The cache of per-shot counts is at `~/data/google_qec/c1_cache/` (102 MB, outside the repo).
