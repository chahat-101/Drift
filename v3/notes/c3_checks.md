# C3: pipeline build and section 6 checks

Date 2026-12-10. Pre-registration: `v3/prereg/c3_prereg.md` (commit 4ca7471). Section 10 steps 2–3 only.

- **Access rule followed:** no observable flips, Google predictions or detection events of samples
  05–20 were read, and nothing from them was decoded.
  - `guard()` in the code refuses this outside `confirm`; tested by calling it on samples 05 and 12.
  - The smoke test uses the series sample names only as labels for 16 simulated time points.
- **Code:** `v3/scripts/c3_analysis.py`, uncommitted. Freeze it at step 4 together with
  `v3/results/c3/cf_settings.json`. `confirm` refuses to run unless both are committed and unchanged.
- **Outputs:** `v3/results/c3/{dev_main, cf_settings, check1, check1_supp_interaction, smoke_rep0-5}.json`.
  - Logs: `v3/results/c3/logs/`.
  - Per-run decode caches: `~/data/google_qec/c3_cache/` (outside the repo).

## Section 6 results

### Check 1: test statistics on synthetic 16 × 16 error matrices: **PASS (d = 3 and d = 5)**

**Parameters**, taken from the dev 5 × 5 matrices as section 6 specifies (pipeline parameters, not results):

| | mean errors per cell | row-effect SD (log) | column-effect SD (log) |
|---|---|---|---|
| d=3 | 395,963 | 0.0098 | 0.0104 |
| d=5 | 45,817 | 0.0170 | 0.0174 |

- Poisson noise at these levels; 10,000 permutations per test.

**Pass/fail criteria:**

| | null (1,000 matrices): H1 / H2 reject at 0.01 (need 0.3–2%) | KS p, H1 / H2 (need > 0.01) | H1 rejects at 10% own advantage (need ≥ 95%) | H2 rejects at slope 0.01 (need ≥ 95%) | result |
|---|---|---|---|---|---|
| d=3 | 1.5% / 0.8% | 0.54 / 0.13 | 100% | 100% | **pass** |
| d=5 | 0.5% / 1.5% | 0.46 / 0.74 | 100% | 100% | **pass** |

**Reported effect sizes** (200 matrices each; rejection rate of the matching test, the other test in brackets):

| | own advantage 1% / 2% / 5% → H1 (H2) | age slope 0.001 / 0.003 / 0.01 → H2 (H1) |
|---|---|---|
| d=3 | 100 / 100 / 100% (H2 1.5–2%) | 100 / 100 / 100% (H1 100%) |
| d=5 | 100 / 100 / 100% (H2 0.5–1.5%) | 100 / 100 / 100% (H1 97.5–100%) |

- An age slope also makes H1 reject, as expected: the diagonal is the zero-gap cell.
- An own-prior advantage alone does not make H2 reject, which is correct.

**Caveat:** these matrices contain only row and column effects plus Poisson noise, as specified. The dev
matrices also show cell-level scatter beyond Poisson: residual SD in log errors 0.0026 against a Poisson
SD of 0.0016 (d=3), and 0.0085 against 0.0047 (d=5). The dev residual includes any real effects in the
dev data, so it is an upper bound on noise.

**Supplementary (not in the prereg):** `check1x` repeats check 1 with independent log-normal cell
noise at those residual SDs (`check1_supp_interaction.json`, separate random stream):
- Nulls stay calibrated: rejection 0.8–1.1%, KS p ≥ 0.12.
- Power stays 100% everywhere, except at d=5:
  - H1 at a 1% own advantage: 94%.
  - H1 at slope 0.001: 39% (H2 still rejects 99.5%).

So, as far as the H1/H2 statistics go, C3 can detect own-prior advantages of about 1–2% and age slopes
of 0.001 in log errors per sample.

### Check 2: end-to-end Stim simulation smoke test: **done, behaves as expected**

**Behaves as expected: drift repeats give positive β and T_fresh, no-drift repeats do not.**
Reported as is (section 6: a smoke test, not a power claim). Files: `smoke_rep0-5.json`.

- **Scale:** each repeat is 16 × 16 matrices from 256 simulated runs (2 patches × 2 bases × 4 round
  counts × 16 time points) of 50,000 shots. Each repeat took 3,185–3,504 s on 8 workers (5.5 h in all).
- Simulation details: clarification 10 below. p-values come from 10,000 permutations, so the smallest is 1e-4.

| repeat | drift | d | T_fresh | p_H1 | β (log errors per step) | p_H2 | rho_late [95% CI] |
|---|---|---|---|---|---|---|---|
| 0 | yes | 3 | 3,325 | 1e-4 | 4.8e-4 | 1e-4 | 0.023 [0.014, 0.029] |
| 1 | yes | 3 | 1,354 | 0.0083 | 4.4e-4 | 1e-4 | 0.011 [0.002, 0.019] |
| 2 | yes | 3 | 2,805 | 1e-4 | 4.5e-4 | 1e-4 | 0.021 [0.008, 0.035] |
| 3 | no | 3 | 476 | 0.16 | −4.8e-5 | 0.87 | 0.003 [−0.004, 0.008] |
| 4 | no | 3 | 23 | 0.47 | −4.1e-5 | 0.89 | 0.002 [−0.006, 0.011] |
| 5 | no | 3 | −319 | 0.78 | 7.6e-5 | 0.022 | 0.001 [−0.006, 0.008] |
| 0 | yes | 5 | 3,301 | 1e-4 | 7.8e-4 | 1e-4 | 0.120 [0.091, 0.153] |
| 1 | yes | 5 | 2,522 | 1e-4 | 8.6e-4 | 1e-4 | 0.115 [0.086, 0.144] |
| 2 | yes | 5 | 2,654 | 1e-4 | 8.5e-4 | 1e-4 | 0.129 [0.096, 0.162] |
| 3 | no | 5 | 466 | 0.13 | −5.3e-6 | 0.54 | 0.015 [−0.012, 0.039] |
| 4 | no | 5 | −593 | 0.94 | 7.5e-6 | 0.44 | −0.014 [−0.036, 0.005] |
| 5 | no | 5 | 581 | 0.067 | 9.4e-5 | 0.044 | 0.023 [0.003, 0.041] |

**Decisions:**
- With drift, H1 and H2 reject at 0.01 in all 6 cases.
- Without drift, neither rejects in any of the 6. Repeat 5 has p_H2 = 0.022 (d=3) and 0.044 (d=5):
  below 0.05 but not 0.01, with β 5–9× smaller than in the drift repeats.
- All no-drift cases get the null label "negligible" (upper CI of rho_late < 0.10).
- C0 holds everywhere, and H3 holds nowhere.

**Other smoke-test observations** (simulated world only; not results, not a power claim):
- **Calibration gain:** SI makes 24% more errors than the fresh prior at d=3, and 6–7% more at d=5.
- **CF recovers 84–85% (d=3) and 87–94% (d=5) of the gap from SI to the fresh prior**, in line with
  the synthetic pipeline test below.
- **D_cf (H4):**
  - The drift costs only 1–2% (d=3) and 11–13% (d=5) of that gap by gap ≥ 8 (rho_late).
  - So at d=3 CF makes about 3.4% more errors than a late-stale prior (D_cf ≈ −31,000; CI well below 0).
  - At d=5 the two are level in the drift repeats (D_cf CIs include 0).
  - κ is uninformative in the no-drift repeats, where its denominator is ≈ 0.

### Check 3: dev decoding (samples 00–04, 5 × 5): **ran end to end**

- **Scale:** 240 evaluation runs (5 samples × 6 patches × 2 bases × r ∈ {10, 30, 50, 70}), 1,351 s
  on 8 workers, no errors.
- **Arms decoded:** RL(t) for the 5 dev priors, SI, CF in all 6 settings (leave-one-block-out),
  CF-r13 at λ ∈ {0, 0.25, 0.5}, plus Google's own predictions read as a reference.
- **Statistics:** all section 4–5 statistics were computed, with finite output.
- Dev numbers are not reported as results (prereg section 2).

**CF settings chosen on dev** (lowest total dev logical errors over all evaluation runs, per distance):

| | chosen | spread across the 6 settings (errors above the best) |
|---|---|---|
| d=3 | **pooled, λ = 0** | 0.15–0.86% |
| d=5 | **pooled, λ = 0.5** | 0.05–1.23% |

- Written to `results/c3/cf_settings.json`.
- A single joint setting (sum over both distances) would have been pooled, λ = 0, which is the d=3
  choice. For d=5 that setting was 1.0% worse on dev.

## Pipeline tests (synthetic or dev, not results)

- **v1 estimator reproduced exactly:** the moment-based pairwise estimator in `c3_analysis.py` gives
  bit-identical edge and boundary probabilities to v1 `baselines.WindowDEM.estimate` (unmodified) on the
  same 45,000 dev shots. Maximum difference 0.
- **CF mapping, decided on synthetic data before any CF decoding of dev data.**
  - The first mapping scaled each mechanism by the geometric mean of its component edges' factors.
    It put correlated matching on a cliff: with λ only 0.1, LER jumped most of the way back to SI's
    (d3 q5_5 Z r30: 0.111 → 0.129).
  - The true model shrunk toward SI does not do this up to λ = 0.5.
  - The cause is the balance between hyperedge and single-edge mechanisms on shared edges.
  - The adopted **residual** mapping sets hyperedges to SI × the smallest component factor, then sets
    single-edge mechanisms so that every graph edge's merged probability equals its estimate exactly
    (checked: median relative error 5e-10; λ = 1 returns SI exactly).
  - On six synthetic configurations (truth = dev RL prior), it was best or close to best, without
    cliffs. Leave-one-block-out CF then recovered about 75–80% (d=3) and 65–70% (d=5) of the gap
    between the SI model and the true model.
- **Statistics:**
  - β recovers an injected slope exactly on noise-free matrices.
  - H1 and H2 react to the intended effects (see check 1).
  - The exact McNemar test comes from `scipy.stats.binomtest`.

## Implementation clarifications (record as clarifications or deviations at step 5)

1. **CF template = the si1000 DEM** (mechanism list and base probabilities), so no calibration enters
   CF. It decodes with the same correlated matching as every other arm.
2. **CF mapping = residual mapping** (above), chosen on synthetic data with known truth before any dev
   CF decoding. The prereg's "extended to keep Google's hyperedge decomposition" leaves the mapping
   open.
3. **λ shrinks in log space:** the edge targets and hyperedge factors are multiplied by
   (estimate / SI)^(1−λ).
4. **Pooling** averages the estimates of bulk graph elements, meaning both detectors in interior layers,
   within one time class: the same spatial detectors and the same time offset. Elements touching the
   first or last detector layer are not pooled.
5. **Leave-one-block-out blocks** are the run's 10 init-pattern blocks of 5,000 shots.
6. **CF settings are chosen per distance**, because the decisions are per distance. The joint choice is
   reported above.
7. **CF-r13** (exploratory) is always pooled: transferring estimates between round counts needs the
   time classes. Elements of the evaluation run with no counterpart in r13 keep SI. λ is the chosen
   setting.
8. **Dev only:** the 5 × 5 dev matrix uses "late" = gap ≥ 2 (half the largest gap), because gap ≥ 8
   does not exist there. The series uses gap ≥ 8 as registered.
9. **Check 1 parameters:** SDs (ddof = 1) of the row and column means of log E on the dev 5 × 5
   matrix; level = the mean of E; per distance.
10. **Check 2:**
    - The base model is sample_00's RL prior for each configuration.
    - An independent log random walk per (configuration, mechanism), step SD 0.20/√15, gives a total
      SD of about 0.20 over 16 steps.
    - Fitted priors = true × log-normal(0, 0.35), independently per (time point, configuration,
      mechanism).
    - SI arm = si1000. CF uses the chosen settings.
    - Shots are drawn with Stim's DEM sampler from the true DEM.
    - Patches: `d3_at_q5_5` and `d5_at_q5_5`, both bases, r ∈ {10, 30, 50, 70}.
11. **H2** uses least squares with row and column fixed effects, via the residual-maker matrix
    (Frisch–Waugh). Its permutations relabel rows and columns together.
12. **Random streams:** `np.random.SeedSequence([20261211, step, ...])`; step ids are in the code.

## Step 4 (when frozen)

- Commit `c3_analysis.py` and `results/c3/cf_settings.json`, then run
  `OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/c3_analysis.py confirm`.
- That is 768 runs, each decoded with 16 RL priors, SI, CF (two pooled settings, λ 0 and 0.5) and
  CF-r13 (λ 0 and 0.5), with Google's predictions read as a reference.
- Estimated at about 1.5–2 h on 8 workers, from the dev and smoke timings (a d=5 run costs about 4.6× a
  d=3 run).
