# C3 POST HOC robustness analysis (not pre-registered)

Date 2026-12-11. **POST HOC.** This analysis changes no pre-registered decision. The registered results
stay as in `c3_results.md` (commit 2630e48). It follows up the audit finding in `c3_audit.md`.

- **Script:** `v3/scripts/c3_posthoc.py`. Output: `v3/results/c3/posthoc.json`.
- **Command:** `OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/c3_posthoc.py` (106 s, 8 workers).
- **Frozen code used:** it imports the frozen `c3_analysis.py` (b209be3) for constants, `rng_for` and the
  McNemar test only. The statistics are re-implemented so that they also work with masked priors.
- **Self-check:** on the unmasked summed matrices, the re-implementation reproduces `confirm_main.json`
  exactly at both distances: T_fresh, p_H1, β, p_H2, rho_late, D_cf and kappa with their CIs, and the
  staleness and past-only curves.
- **Data:**
  - Decoding results come only from the C3 confirm cache, including Google's predictions (arm `G_RL`).
  - Detection rates come from the C2 cache (all 21 samples).
  - **Two exceptions:** part (a) reads the RL prior DEM files, and part (d) re-decodes the raw runs of
    the anomalous priors (76 runs). Neither question can be answered from the caches.
  - The (d) decodes with the original prior reproduce the cached error counts exactly in all 76 runs.

## Methods

- **Units:** u = (patch, basis), with the 4 round counts summed (5 patches × 2 bases at d=3; 2 bases at
  d=5).
- **Variants:**
  - d=3: drop each patch in turn.
  - d=5: each basis alone.
  - Both distances: the anomalous-prior variants below.
- **Prior-quality rule** (fixed before looking further, as instructed): an RL prior is **anomalous** if any
  mechanism has p > 0.10.
  - **Series priors flagged: 19.**

    | patch | basis | samples |
    |---|---|---|
    | `d3_at_q7_5` | X | 05–11 |
    | `d3_at_q7_5` | Z | 05, 06, 08, 10 |
    | `d3_at_q5_3` | X | 19, 20 |
    | `d3_at_q5_3` | Z | 19 |
    | `d5_at_q5_5` | X | 06, 08, 10, 11 |
    | `d5_at_q5_5` | Z | 05 |

  - The flag is the same at every round count.
  - Three dev priors also exceed 0.10; they are not used.
- **"Anomalous priors masked"** (the main reading of the rule):
  - Within each unit, an anomalous prior's sample is dropped as a column (the prior is not used) and
    as a row (its own prior is anomalous, so there is no valid fresh baseline).
  - The sample stays in every other unit, because priors are per patch and basis.
- **"Anomalous samples dropped everywhere"** (strict reading): any sample with an anomalous prior at that
  distance is dropped from every unit. This leaves 7 samples at d=3 (12–18) and 11 at d=5.
- **Statistics with masks:**
  - **T_fresh** is the sum of the per-unit T. The H1 permutations use one global permutation per draw,
    restricted to each unit's valid samples.
  - **β:**
    - Registered: log of the summed matrix. Only defined without masks.
    - Stratified: per-unit row and column effects. Defined in every variant; with one unit it equals the
      registered β.
    - The H2 permutations relabel time order globally.
  - **rho_late, D_cf, kappa:** a sample counts in a unit only if it has a valid column with gap ≥ 8
    there. G is summed over the same (unit, sample) pairs.
  - **CIs** are bootstraps over samples (2,000 resamples); p-values use 10,000 permutations.
- **Past-vs-future asymmetry:** using a prior from the past (t < s) versus one from the future (t > s),
  at the same gap.
  - It is the gap-matched mean of E(s, t)/E(s, s) − 1 over past pairs minus future pairs, in percentage
    points, with a bootstrap CI.
  - Positive means past priors cost more.
- **"Thresholds":** the registered decision rules applied descriptively. They are not decisions.

## Results

| variant | T_fresh (p) | β registered (p) | β stratified (p) | rho_late [95% CI] | D_cf [95% CI] | kappa | CF wins | past − future, points [CI] | registered thresholds met |
|---|---|---|---|---|---|---|---|---|---|
| **d3 all (= registered)** | 119,477 (1e-4) | 0.00240 (1e-4) | 0.00229 (1e-4) | 0.611 [0.527, 0.691] | 109,679 [61,788, 170,313] | 0.49 | 15/16 | +1.14 [+0.15, +1.83] | H1 H2 H3 H4 |
| d3 drop `q3_5` | 111,530 (1e-4) | 0.00272 (1e-4) | 0.00268 (1e-4) | 0.759 [0.648, 0.863] | 130,896 [83,592, 190,611] | 0.61 | 16/16 | +1.52 [+0.31, +2.35] | H1 H2 H3 H4 |
| d3 drop `q5_3` | 87,286 (1e-4) | 0.00248 (1e-4) | 0.00236 (1e-4) | 0.629 [0.530, 0.710] | 71,154 [43,898, 100,063] | 0.40 | 13/16 | +0.98 [−0.04, +1.68] | H1 H2 H3 H4 |
| d3 drop `q5_5` | 93,038 (1e-4) | 0.00253 (1e-4) | 0.00241 (1e-4) | 0.594 [0.457, 0.693] | 93,971 [48,026, 141,866] | 0.55 | 14/16 | +2.10 [+1.11, +2.78] | H1 H2 H3 H4 |
| d3 drop `q5_7` | 109,948 (1e-4) | 0.00275 (1e-4) | 0.00260 (1e-4) | 0.680 [0.566, 0.773] | 140,798 [92,247, 201,560] | 0.68 | 16/16 | +1.98 [+0.64, +3.04] | H1 H2 H3 H4 |
| **d3 drop `q7_5`** | 76,106 (1e-4) | 0.00151 (1e-4) | 0.00142 (1e-4) | 0.413 [0.269, 0.574] | **1,898 [−54,515, 59,575]** | 0.01 | 7/16 | **−1.00 [−1.70, −0.08]** | H1 H2 H3 |
| **d3 anomalous priors masked** | 68,289 (1e-4) | — | 0.00127 (1e-4) | 0.375 [0.262, 0.506] | **−23,558 [−64,272, 20,607]** | −0.20 | 8/16 | **−1.00 [−1.49, −0.22]** | H1 H2 H3 |
| d3 anomalous samples dropped everywhere | 11,551 (9e-4) | — | 0.00078 (9e-4) | — (no gap ≥ 8 left) | — | — | — | −0.34 [−1.32, +0.48] | H1 H2 |
| **d5 all (= registered)** | 25,847 (1e-4) | 0.00465 (1e-4) | 0.00465 (1e-4) | 1.140 [0.954, 1.356] | 31,460 [24,204, 39,434] | 0.72 | 16/16 | +1.24 [+0.05, +2.27] | H1 H2 H3 H4 |
| d5 X only | 10,372 (1e-4) | 0.00360 (1e-4) | 0.00360 (1e-4) | 0.893 [0.777, 1.000] | 10,862 [7,534, 14,201] | 0.69 | 16/16 | +0.01 [−0.88, +0.90] | H1 H2 H3 H4 |
| d5 Z only | 15,475 (1e-4) | 0.00569 (1e-4) | 0.00569 (1e-4) | 1.349 [1.019, 1.775] | 20,598 [14,108, 27,559] | 0.74 | 16/16 | +2.50 [+0.69, +4.07] | H1 H2 H3 H4 |
| d5 anomalous priors masked | 22,218 (1e-4) | — | 0.00476 (1e-4) | 1.048 [0.884, 1.228] | 22,348 [14,761, 31,021] | 0.67 | 16/16 | +1.24 [+0.13, +2.33] | H1 H2 H3 H4 |
| d5 anomalous samples dropped everywhere | 16,334 (1e-4) | — | 0.00399 (1e-4) | 0.938 [0.730, 1.135] | 12,789 [5,029, 21,155] | 0.64 | 7/9 | −0.34 [−1.46, +0.89] | H1 H2 H3 H4 |

- **Reading the table:**
  - "CF wins" counts samples where CF beats the 8+ h prior, out of the samples that still have a
    gap ≥ 8 comparison.
  - T_fresh in the masked variants sums fewer cells, so it is not comparable in size with the unmasked
    rows.
  - p = 1e-4 is the permutation floor.
  - The McNemar condition C0 holds in every variant.
- **Where the d=3 loss and CF gain come from** (no masks, by unit):

  | | X | Z |
  |---|---|---|
  | `q7_5`, D_cf | 37,650 | 70,131 |
  | `q7_5`, 8+ h loss | 33,796 | 59,314 |
  | `q7_5`, G | 38,823 | 9,647 |

  - Together `q7_5` gives 107,781 of the 109,679 D_cf.
  - The other eight units sum to +1,898 (between −26,857 and +22,642 each).
  - `q7_5` Z has the smallest calibration gain of any d=3 unit. Its fresh priors are barely better than
    SI there.

## Real drift or decoder mismatch for `q7_5`?

### (a) The large mechanism

- **What it is:**
  - **In X-memory priors:** a single-detector error on ancilla **(8,5)**, a bulk weight-4 Z-type
    ancilla (neighbours (7,5), (9,5), (8,4), (8,6)). It has no observable flip. It appears once in
    every interior detector layer (t = 1 … r−1; 9 copies at r = 10) with the same probability in every
    layer and at every round count.
  - **In Z-memory priors:** the same detector paired with the neighbouring weight-2 boundary ancilla
    **(9,4)**, as one mechanism decomposed into two single-detector components,
    `D(8,5,t) ^ D(9,4,t)`, again in every interior layer.
- **The same physical ancilla in the other patch:** the separately fitted `d5_at_q5_5` priors, from a
  different patch and calibration run, flag the same ancilla in the same hours with the same two
  shapes:
  - X: samples 06, 08, 10, 11 (p 0.114–0.170).
  - Z: sample 05 (p 0.116).
- The `d3_at_q5_3` anomalies (samples 19, 20) are a different mechanism at another location.

**Probability of that mechanism in all 21 samples' `q7_5` priors**, with part (b)'s rates and part (c)'s
Google comparison:

| sample | p, X prior | p, Z prior | (8,5) rate in X runs (× patch median) | in Z runs | Google fresh LER X | Z | our fresh vs Google, X | Z |
|---|---|---|---|---|---|---|---|---|
| 00 | 0.072 | 0.017 | 0.088 (1.44×) | 0.088 (1.44×) | — | — | — | — |
| 01 | **0.113** | 0.011 | 0.090 (1.46×) | 0.091 (1.48×) | — | — | — | — |
| 02 | 0.083 | 0.026 | 0.096 (1.56×) | 0.097 (1.59×) | — | — | — | — |
| 03 | 0.049 | 0.009 | 0.086 (1.41×) | 0.086 (1.41×) | — | — | — | — |
| 04 | 0.072 | 0.023 | 0.091 (1.48×) | 0.091 (1.47×) | — | — | — | — |
| 05 | **0.245** | **0.175** | 0.130 (2.11×) | 0.133 (2.13×) | 0.228 | 0.268 | +5.3% | +14.2% |
| 06 | **0.261** | **0.191** | 0.122 (1.98×) | 0.124 (2.02×) | 0.226 | 0.272 | +15.1% | +16.3% |
| 07 | **0.141** | 0.036 | 0.129 (2.07×) | 0.124 (2.00×) | 0.228 | 0.267 | +14.1% | +0.4% |
| 08 | **0.305** | **0.161** | 0.132 (2.14×) | 0.134 (2.18×) | 0.232 | 0.275 | +5.3% | +12.9% |
| 09 | **0.165** | 0.069 | 0.123 (2.01×) | 0.125 (2.04×) | 0.232 | 0.258 | +9.7% | +2.5% |
| 10 | **0.216** | **0.163** | 0.130 (2.11×) | 0.133 (2.16×) | 0.226 | 0.272 | +10.2% | +12.8% |
| 11 | **0.149** | 0.093 | 0.115 (1.86×) | 0.118 (1.91×) | 0.220 | 0.257 | +10.3% | +5.9% |
| 12 | 0.023 | 0.019 | 0.085 (1.37×) | 0.085 (1.37×) | 0.207 | 0.218 | +9.9% | +3.6% |
| 13 | 0.041 | 0.013 | 0.085 (1.39×) | 0.085 (1.39×) | 0.201 | 0.221 | +10.3% | +1.8% |
| 14 | 0.047 | 0.009 | 0.087 (1.39×) | 0.086 (1.38×) | 0.207 | 0.224 | +3.2% | +1.5% |
| 15 | 0.026 | 0.023 | 0.089 (1.41×) | 0.091 (1.43×) | 0.213 | 0.228 | +10.9% | +2.7% |
| 16 | 0.053 | 0.011 | 0.090 (1.41×) | 0.089 (1.40×) | 0.210 | 0.226 | +7.2% | +1.9% |
| 17 | 0.046 | 0.018 | 0.090 (1.36×) | 0.091 (1.33×) | 0.218 | 0.229 | +13.6% | +2.7% |
| 18 | 0.032 | 0.007 | 0.091 (1.29×) | 0.089 (1.27×) | 0.215 | 0.231 | +7.1% | +2.1% |
| 19 | 0.034 | 0.007 | 0.087 (1.12×) | 0.088 (1.14×) | 0.219 | 0.228 | +6.5% | +3.8% |
| 20 | 0.055 | 0.011 | 0.089 (1.14×) | 0.090 (1.15×) | 0.219 | 0.228 | +9.0% | +2.5% |

- Bold marks priors above 0.10.
- The rates are interior detection events per detector per shot, pooled over all C2 round counts.
- LERs are pooled over r = 10, 30, 50, 70. The C3 cache covers only samples 05–20, hence the dashes.

### (b) C2 detection rates: independent evidence, with no prior fits

**Ancilla (8,5) really was hot in samples 05–11.**

| | samples 00–04 (dev) | 05–11 | 12–20 |
|---|---|---|---|
| (8,5) rate in `q7_5` runs | 0.086–0.097 | **0.115–0.134** | 0.085–0.091 |
| (8,5) rate in d5 runs | 0.087–0.099 | **0.117–0.135** | 0.086–0.094 |
| (8,5) rate × median of the patch's other ancillas, `q7_5` | 1.41–1.59× | **1.86–2.18×** | 1.12–1.43× |
| (8,5) rate × median of the patch's other ancillas, d5 | 1.21–1.39× | **1.62–1.88×** | 1.11–1.27× |
| neighbour (9,4) rate, `q7_5` | 0.047–0.052 | **0.060–0.074** | 0.043–0.046 |

- The step up at sample 05 and down at sample 12 appears in both bases and in both patches that
  contain the ancilla.
- **The RL priors track it.** Spearman correlation between the prior's mechanism probability and the
  ancilla's excess rate, over the 16 series samples:
  - `q7_5` X: 0.79 (p = 3e-4).
  - `q7_5` Z: 0.87 (p = 1e-5).
  - d5 X: 0.82 (p = 1e-4).
  - d5 Z: 0.77 (p = 5e-4).
- The threshold catches the hot hours imperfectly. Samples 07, 09 and 11 have an equally hot ancilla but
  Z priors below 0.10 (0.036–0.093), which is ordinary RL fitting noise.

### (c) Google's own fresh-prior LER on `q7_5`

- **Google's decoder also does worse in the hot hours:** fresh-prior LER 0.220–0.232 (X) and
  0.257–0.275 (Z) in samples 05–11, against 0.201–0.219 and 0.218–0.231 in 12–20. The hot ancilla
  costs logical errors whatever the decoder.
- **Our PyMatching fresh arm against Google, Z basis:** the gap is +12.8% to +16.3% exactly where the
  Z prior is anomalous (05, 06, 08, 10). Elsewhere it is +0.4% to +5.9%, including the equally hot
  hours 07, 09 and 11.
- **X basis:** the gap is large everywhere (+3.2% to +15.1%). It averages +10.0% with anomalous priors
  and +8.6% without, so it is not tied to the anomaly.

### (d) PyMatching with the large mechanism capped at 0.05, on the prior's own hour

| prior group (all 4 round counts, 50,000 shots each) | PyMatching vs Google, original | with the cap | share of the gap closed |
|---|---|---|---|
| **`q7_5` Z** (05, 06, 08, 10) | +14.0% | **+2.0%** | **85%** (79–93% per sample) |
| `q7_5` X (05–11) | +10.0% | +9.7% | 3% (−20% to +10% per sample) |
| d5 Z (05) | +4.5% | +2.7% | 41% |
| d5 X (06, 08, 10, 11) | +4.1% | +3.9% | 4% (−15% to +21%) |
| `q5_3` X (19, 20) | +8.4% | +6.4% | 23% |
| `q5_3` Z (19) | +7.3% | +7.3% | 1% |

- **Z basis:** capping the decomposed `(8,5) ^ (9,4)` mechanism almost closes the gap to Google's
  decoder. PyMatching's correlated matching handles that large mechanism badly, and Google's decoder
  does not.
- **X basis:** the single-detector mechanism on a Z-type ancilla barely matters to the X observable,
  and capping it changes nothing. The X-basis gap to Google on this patch has another cause, present
  in every hour.

### Answer for `q7_5`: both

- **The drift is real.** One ancilla, (8,5), with its neighbour (9,4), ran about 1.4× hotter in hours
  05–11 than later (rate 0.115–0.134 against 0.085–0.091). This shows in:
  - the raw detection rates of both bases;
  - the independently fitted priors of two patches;
  - Google's own logical error rate.

  The RL priors captured it, so using an hours-old prior across the 11→12 change is genuine staleness.
- **Part of the cost is decoder mismatch.** In Z, the fitted mechanism is large enough that PyMatching
  decodes 13–16% worse than Google with the same prior, even in its own hour. Capping it removes
  85% of that.
  - The same priors used as *stale* priors in later hours are likely to carry the same extra penalty.
  - That would inflate `q7_5` Z's 8+ h loss (59,314) and its D_cf (70,131), the largest single
    contributions at d=3.
  - This analysis did not test that directly. A follow-up would re-decode the later samples with the
    capped priors, about 90 d=3 runs.

## What is robust

- **Staleness exists and grows with age (H1, H2): robust at both distances.**
  - Every variant gives p ≤ 0.001, including the 7-sample strict d=3 variant.
  - β stays positive: 0.0008–0.0028 at d=3 and 0.0036–0.0057 at d=5.
- **The cost is material (H3 thresholds): robust, but smaller at d=3.**
  - At d=3, rho_late's lower CI bound stays above 0.20 in every variant where it is defined (lowest
    0.262).
  - The size at d=3 drops from 0.61 to about 0.38–0.41 when `q7_5` or the anomalous priors are removed.
  - At d=5, rho_late is 0.89–1.35 in every variant, with lower bounds of at least 0.73.
- **CF beats an 8+ h prior (H4): robust at d=5, not at d=3.**
  - At d=5, D_cf > 0 with its CI above 0 in every variant (both bases, both anomaly readings).
  - At d=3 the registered H4 rests on `q7_5`. Without that patch, or with the anomalous priors masked,
    CF is level with an old prior: D_cf 1,898 or −23,558, both CIs spanning 0, with CF winning in about
    half the samples.
- **Past-vs-future asymmetry: not robust.**
  - At d=3 its sign flips (+1.1 → −1.0 points) when `q7_5` or the anomalous priors are removed.
  - At d=5 it comes from the Z basis alone (X: +0.01 [−0.88, +0.90]) and disappears in the strict
    variant.
  - It should not be reported as a finding.
- **`q7_5`:** a real hot-ancilla episode (hours 05–11), seen without any prior fit, plus a
  PyMatching-specific penalty from the large Z-basis mechanism that a cap at 0.05 mostly removes.
