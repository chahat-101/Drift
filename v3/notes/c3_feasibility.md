# C3 feasibility: does hours-scale drift cost logical errors?

Date 2026-12-10. Planned comparison for C3: MWPM (PyMatching) decoding of the 72Q 15-hour series with
- a **stale** noise model (`sample_05`'s),
- a **fresh** one (each sample's own),
- a **calibration-free** one (estimated from the run's own recent detection events, like v1's WindowDEM).

**Rule followed: nothing was decoded on samples 05–20,** and their observable flips were not read
(sizes only). Decoding happened only on the dev samples 00 and 04. The DEM comparisons below read the
series DEMs, but decode nothing.

## Sources and outputs

- Data: `~/data/google_qec/72q/google_72Q_surface_code_d3_d5_set1/`.
- `scripts/c3_feasibility.py`:
  - `dems` → `results/c3/feas_dems.json` (49 s, no decoding).
  - `devdecode` → `results/c3/feas_devdecode.json` (dev only; refuses any other sample).
  - Logs in `results/c3/logs/`.
- Paper arXiv:2408.13687v1 (main text p. 4; SI p. 12–14). Sivak et al., arXiv:2406.02700 v1 (the RL
  prior paper), read via a web fetch, with quotes capped at 125 characters.
- `requirements.txt` now pins `pymatching==2.4.0` (same as the root venv) and its dependencies.

## Data on the VM

- `set1_c3.zip` (894 MB, 18,900 files, 7.64 GB) was extracted with Python `zipfile` into the existing
  set1 folder.
  - No entry would have overwritten an existing file.
  - All 18,900 files are present with sizes equal to the zip's, and CRCs were checked on extraction.
  - The zip was then deleted. 9.5 GB is free.
- The folder also holds six `measurements.b8` files (`sample_05/<patch>/Z/r13`, dated 9 Dec). They
  were not from this zip; they are the files for the m2d check in C2.
  - `scripts/c2_structure.py` step 5 would run that check. It was not run here.

## 1. Inventory: obs flips and both DEM folders — complete

| item | result (all 3,780 runs, 21 samples) |
|---|---|
| `obs_flips_actual.b8` present, 50,000 bytes | 3,780 / 3,780 → shape **(50,000, 1)**: 1 observable, 1 byte per shot in b8. Loaded for dev runs: (50,000,) bits. |
| `correlated_matching_decoder_with_rl_optimized_prior/{error_model.dem, obs_flips_predicted.b8}` | 3,780 / 3,780 (predictions 50,000 bytes) |
| `correlated_matching_decoder_with_si1000_prior/{…}` | 3,780 / 3,780 |
| other decoding pathways in the subset | none |

## 2. DEMs across samples: si1000 fixed, RL refit per sample, same mechanisms

Per configuration (patch, basis, rounds), over all 21 samples (`feas_dems.json`, 180 configurations):

| question | answer |
|---|---|
| si1000 DEMs identical across samples? | **Yes**: byte-identical in 180/180 configurations. It is a device-agnostic, time-invariant prior. |
| RL DEMs different? | **Yes**: 21 distinct files in 180/180 configurations, i.e. a new prior per sample. |
| Same error mechanisms (detectors and observables)? | **Yes**: the RL mechanism list (targets, `^` decompositions, order) is identical across all 21 samples, and identical, line for line, to si1000's, in 180/180. **Only the probabilities differ**, so DEMs can be swapped between samples and between priors without remapping. |

**How much the probabilities differ.** Medians over mechanisms, then over configurations. Δln p is the
log ratio of a mechanism's probabilities.

| | d = 3 (150 configurations) | d = 5 (30) |
|---|---|---|
| RL vs si1000, same sample: median abs. Δln p | 0.99 (factor ≈ 2.7) | 1.03 |
| RL across the 16 series samples: median SD of ln p | 0.34 | 0.27 |
| RL, adjacent dev samples (00–04): median abs. Δln p | 0.32 | 0.27 |
| RL, series pairs at lag 1 / 4 / 8 / 15 samples: median abs. Δln p | 0.327 / 0.341 / 0.361 / 0.378 | 0.272 / 0.283 / 0.286 / 0.307 |
| RL probability range | 3.2e-6 … 0.31 | 5.2e-6 … 0.24 |

- **Mostly not drift.** Two RL priors fitted about an hour apart already differ per mechanism by a
  median factor of about 1.4 (|Δln p| ≈ 0.3). Fifteen samples apart, they differ only slightly more.
- **Derived, assuming fit noise and drift are independent:** the drift part at lag 15 is about
  √(0.378² − 0.327²) ≈ 0.19 (d=3) and √(0.307² − 0.272²) ≈ 0.14 (d=5) in ln p. That is roughly a
  15–20% change per mechanism over 15 h, consistent with C2's 13–15% spread in detector rates.
- **The rest is fit noise.** Most of the sample-to-sample difference between RL priors is
  optimization or estimation noise, not time.
- **Design consequence:** comparing "sample_05's RL prior" with "own RL prior" mixes drift with that
  noise.

## 3. How the RL prior was obtained: tuned on the 13-cycle run, so "fresh" is in-sample at r = 13

- **README (set1, decoding pathways table):** "Prior optimized with reinforcement learning [4] for the
  correlated matching decoder. Optimized for each patch / basis in isolation using the 13-cycle
  calibration data."
- **Paper SI p. 12 ("Decoder Priors"):** "train the prior on a 'calibration dataset' of duration 13
  cycles, which precedes the rest of the experiment. The learned parameters of the prior are then used
  for decoding all datasets up to 250 cycles." The SI also says "we use a faster correlated-matching
  decoder [17] for training".
- **Sivak et al. (arXiv:2406.02700):**
  - The RL reward is "−log10(LER)" of the decoder on training shots, using the real observable
    outcomes.
  - The optimization keeps "a fixed hypergraph structure" and tunes log-probabilities.
  - For surface codes, it trains on one short duration and evaluates longer ones: "Since the data from
    longer-duration experiments is not used for training, this procedure automatically provides a
    train-test separation."
  - The paper has **no study of priors used hours or days later** (not stated).
- **Conclusion:**
  - **The 13-cycle run (`r13`) of each sample is that calibration dataset.** It is the only 13-cycle
    run, and 13 sits off the 10/30/50/… grid. Its labels were used to fit that sample's RL prior.
    Decoding `r13` with its own sample's prior is **in-sample and optimistic**, so C3 should exclude
    `r13` from outcome comparisons.
  - **Other round counts:** "fresh" means a prior fitted on the same sample's 13-cycle data, taken at
    the start of that sample. That is the intended best-case alignment in time, but not in-sample.
  - **Small extra optimism:** the prior was tuned for Google's correlated matcher, not for PyMatching
    (see 5).
  - **C2 note:** the r13 run "precedes the rest of the experiment", so within a sample the r13 run
    comes first.

## 4. DEMs vs detection events; PyMatching compatibility

- **Detector counts:** every DEM (7,560) covers exactly the run's detectors, 8r (d=3) and 24r (d=5),
  equal to `circuit_ideal.stim` and `detection_events.b8`. Each DEM declares its detectors with
  coordinates (`detector(x, y, t) Dk` lines). The only observable is L0. The 16 dev decodes also
  asserted `dem.num_detectors == circuit.num_detectors`.
- **Hyperedges: present but all pre-decomposed.**
  - About 71% of mechanisms carry a `^` decomposition (median 0.71 at d=3, 0.73 at d=5).
  - 140 of 150 d=3 and 28 of 30 d=5 configurations have mechanisms touching more than 2 detectors.
    The exceptions are the r01 runs.
  - **Every component has at most 2 detectors** (180/180), so no decomposing is needed.
- **PyMatching 2.4.0 loads the DEMs directly** with `pymatching.Matching.from_detector_error_model(dem)`.
  `enable_correlations=True` (both at build and at `decode_batch`) uses the decompositions for
  correlated matching, which is close to Google's "correlated matching" pathway.
  - Average build times are 0.02–0.13 s per DEM.

## 5. Dev-only sanity check and runtime

Samples 00 and 04, `d3_at_q5_5` and `d5_at_q5_5`, basis Z, r = 13 / 50 / 150 / 250: 16 runs of 50,000 shots.
LER = fraction of shots where the prediction differs from `obs_flips_actual`.

| d=3 `d3_at_q5_5` Z, sample_00 | r13 | r50 | r150 | r250 |
|---|---|---|---|---|
| Google correlated matching, RL prior | 0.0714 | 0.2234 | 0.4101 | 0.4731 |
| PyMatching **correlated**, own RL DEM | 0.0761 | 0.2352 | 0.4200 | 0.4786 |
| agreement with Google's predictions | 97.5% | 90.7% | 76.5% | 67.4% |
| PyMatching uncorrelated, own RL DEM | 0.0907 | 0.2678 | 0.4485 | 0.4900 |
| Google correlated matching, SI1000 prior | 0.0795 | 0.2409 | 0.4262 | 0.4834 |
| PyMatching correlated, SI1000 DEM | 0.0818 | 0.2461 | 0.4310 | 0.4861 |

| d=5 `d5_at_q5_5` Z, sample_00 | r13 | r50 | r150 | r250 |
|---|---|---|---|---|
| Google correlated matching, RL prior | 0.0354 | 0.1370 | 0.3059 | 0.4067 |
| PyMatching **correlated**, own RL DEM | 0.0378 | 0.1402 | 0.3129 | 0.4144 |
| agreement with Google's predictions | 98.6% | 93.9% | 84.1% | 75.0% |
| PyMatching uncorrelated, own RL DEM | 0.0561 | 0.2005 | 0.3893 | 0.4685 |
| Google correlated matching, SI1000 prior | 0.0385 | 0.1447 | 0.3152 | 0.4157 |
| PyMatching correlated, SI1000 DEM | 0.0389 | 0.1438 | 0.3161 | 0.4143 |

sample_04 gives the same picture (all 16 runs in `feas_devdecode.json`).

**PyMatching reproduces Google's numbers closely:**
- PyMatching correlated matching with the run's own RL DEM is 2–7% (relative) above Google's
  correlated matcher at r13–r50, with 89–99% of predictions agreeing.
- The match is closer with the SI1000 prior (within about 3%).
- The RL prior beats SI1000 by 5–12% relative in Google's numbers, as the paper says ("10% average
  improvement").
- **Uncorrelated matching is far worse:** LER +14–21% at d=3 and +43–50% at d=5, relative to
  PyMatching correlated at r13–r50. C3 should therefore use correlated matching for every arm.

**Saturation.** pL approaches 0.5 for long runs: d=3 reaches 0.42–0.48 at r ≥ 150, d=5 reaches
0.31–0.41. Those runs carry little information about logical errors, and agreement between decoders
falls there just because outcomes are close to random. C3 should use r ≤ about 70–90, or the paper's
per-cycle error εd (fit of ln(1 − 2pL) against r).

**Runtime.** Fitted linear in rounds; 50,000-shot runs; build time included:

| per noise model, all 16 series samples, 6 patches × 2 bases | correlated | uncorrelated |
|---|---|---|
| cost per round per run | 22 ms (d=3), 139 ms (d=5) | 7 ms (d=3), 45 ms (d=5) |
| r ∈ {10, 30, …, 250} (13 values; r01 and r13 excluded): 2,496 runs | 3.8 CPU-h | 1.2 CPU-h |
| r ≤ 70 only (4 values): 768 runs | 0.4 CPU-h | 0.1 CPU-h |
| **4 noise models, all r, 8 workers** | **≈ 1.9 h** | ≈ 0.6 h |

- **Calibration-free reweighting adds** 0.02–1.6 s (d=3) and 0.08–12 s (d=5) per update with v1's
  dense estimator (10,000 shots). See 6 for how to make it cheaper.
- **A full cross-decoding design** (each sample decoded with each of 16 samples' priors, at r ≤ 70) is
  about 6 CPU-h, under 1 h on 8 workers.

## 6. v1 WindowDEM: where it is and what it needs for real DEMs

**Where.**
- `baselines.py:77` `class WindowDEM` (commit e228ce6), with `ShotWindow` at `:57`, `estimate()` at
  `:101` and `_reweighted()` at `:120`.
- Used by `eval.py`, `latency.py` and `curve_eval.py`. The base graph comes from
  `circuits.py:57 matcher_from_circuit` (Stim circuit → DEM → PyMatching).

**How it estimates.** From the last W shots of detection events (no labels):
- Each matching-graph edge (u, v) gets p = ½ − ½√(1 − 4(⟨x_u x_v⟩ − ⟨x_u⟩⟨x_v⟩) / (1 − 2⟨x_u⟩ − 2⟨x_v⟩ + 4⟨x_u x_v⟩)).
- Boundary edges come from the single-detector rates.
- It then rebuilds an edge-only DEM for PyMatching.

**Tested on real DEMs** (dev only). The v1 class was used unchanged, except that its base graph was
built from the run's own RL DEM instead of a circuit: `window_matcher()` in `c3_feasibility.py`. It
estimated from the first 10,000 shots of the run and decoded the remaining 40,000:

| | d=3, r13 / r50 / r150 / r250 (s00) | d=5, r13 / r50 / r150 / r250 (s00) |
|---|---|---|
| WindowDEM (uncorrelated) LER | 0.0900 / 0.2627 / 0.4462 / 0.4910 | 0.0585 / 0.2031 / 0.3930 / 0.4711 |
| own RL DEM, uncorrelated, same 40k shots | 0.0915 / 0.2682 / 0.4502 / 0.4900 | 0.0567 / 0.2014 / 0.3887 / 0.4682 |
| corr(log p_edge estimated, log p_edge in RL DEM) | 0.79–0.85 | 0.78–0.81 |
| median p_edge estimated / RL | 0.98–1.12 | 0.99–1.03 |

**It works on real DEMs, but only as an uncorrelated decoder.** Its estimates track the RL prior's
edge probabilities, and uncorrelated matching with them is as good as uncorrelated matching with the
RL prior.

**What needs changing:**
1. **Constructor:** take a `stim.DetectorErrorModel` (or a `Matching`) instead of a circuit. This is
   the one change used above. A `WindowDEM.from_dem` classmethod would do it.
2. **Correlated matching.**
   - `_reweighted()` writes an edge-only DEM, which drops the `^` decompositions on about 71% of
     mechanisms. So it can only feed uncorrelated matching, which here is 14–50% worse than the
     correlated arms.
   - For a fair comparison, the calibration-free arm must keep the full DEM structure and set every
     mechanism's probability from the detection events. Two ways:
     - (a) Scale each mechanism by its component edges' estimated / prior ratio (simple).
     - (b) A hyperedge-aware correlation fit, the paper's "from detector correlations" prior
       (Sivak App. C; the NN pipeline's pij DEM).
   - This is new code.
3. **Estimator bias and noise.**
   - The pairwise formula assumes independent edge-like errors. The decomposed hyperedges add
     correlations it attributes to edges.
   - With W = 2,000 shots, per-edge estimates are noisy. Pooling edges that repeat in time (the same
     ancilla pair in every round, Sivak's "time-invariant" parametrization) would cut the noise by
     about √rounds.
4. **Cost:**
   - `estimate()` forms the dense n_det × n_det matrix XᵀX. At d=5 r=250, n_det = 6,000, which takes
     12 s per update.
   - Computing only the graph's edge pairs makes it O(shots × edges).
5. **Run structure.** A within-run window crosses the 10 init-pattern blocks (C0/C1), whose rates
   differ (C1 pattern effect). Choose either block-aligned windows or a starting model for the first
   window (e.g. si1000 or the previous run).

## 7. What the paper already reports for this series, and what C3 would add

- **Main text p. 4:**
  - "we measure logical performance of one distance-5 and four distance-3 codes 16 times over
    15 hours, with the results shown in Fig. 2e."
  - Fig. 2e caption: "Each point represents a sweep of logical performance versus experiment duration,
    up to 250 cycles."
  - Results: "We observe an average Λ = 2.18 ± 0.07 (standard deviation) and best Λ = 2.31 ± 0.02
    [24] when decoding with the neural network."
  - "the performance of the worst distance-3 quadrant appears to fluctuate due to a transient TLS"
  - "the logical error rates of experiments right after drift recalibration are not appreciably lower
    than those just prior".
- **How Fig. 2e was decoded (SI p. 13):** with a neural network fine-tuned per sample.
  - For this "stability" experiment: "For the Nth dataset, we fine-tune with the detector error model
    (DEM) data from the Nth set (since it was dependent only on the 13-cycle data captured at the start
    of that set) but subsequently fine-tune on the previous (N−1)th dataset. We find that this strict
    temporal split leads to similar accuracy as an even/odd split."
  - So the paper shows logical performance over time with a decoder that is **refreshed every sample**,
    plus a one-sample-lag check for the NN's second fine-tuning stage only.
- **Fig. S2 (SI p. 14):** distributions (CDFs) of LER over set1 and set2 experiments for several priors
  and decoders. Each experiment is decoded with its own prior; there is no comparison by prior age.
- **SI p. 12:** gains from ensembling and priors will carry over "if optimization of the prior can be
  done on a time scale faster than the device drift". The paper flags this as needed but does not
  measure it.
- **What C3 would add:**
  - What a matching decoder loses when its prior is **not** refreshed: the logical cost of prior age,
    0–15 h, on the same series.
  - Whether a calibration-free, label-free estimate from recent detection events recovers that loss.
  - Neither the paper nor Sivak et al. reports this.

## Verdict: **FEASIBLE**

- **Data complete:** every run has outcomes, Google's predictions and both DEMs.
- **Priors are comparable:** the DEMs share one mechanism list across samples and priors, so stale,
  fresh and never-calibrated priors can be swapped directly.
- **Decoder fit for purpose:** PyMatching correlated matching reproduces Google's correlated-matching
  LER within a few percent.
- **Affordable:** a four-model study over the whole series takes about 2 h on 8 workers.

The constraints below shape the design and must be fixed in the C3 pre-registration.

### Constraints the design must handle

1. **r13 is the calibration data.** Exclude `r13` from all outcome comparisons ("fresh" is in-sample
   there), and drop `r01` (0 interior layers; uninformative).
2. **RL fit noise is about as large as 15 h of drift** in the DEM probabilities (section 2). A
   stale-vs-fresh difference at one lag cannot separate the two.
3. **Saturation:** use r ≤ about 70–90 (pL well below 0.5), or εd fits. Decide which before looking.
4. **Same decoder in every arm:** PyMatching correlated matching. Use Google's own predictions only as
   a sanity check, not as an arm.
5. **The calibration-free arm needs new code** (6.1–6.4) to be correlated. A v1-style uncorrelated
   WindowDEM would lose on decoder type, not on calibration.
6. **Dev samples 00–04** are the place to build and tune. Only fix W, update schedule and estimator
   there.

### Design options

- **A. Stale anchor at `sample_05` (the plan as stated).**
  - Arms: fresh = own RL prior; stale = sample_05's RL prior; never-calibrated = si1000 (identical in
    every sample); calibration-free = detection-event reweighting.
  - Outcome: paired LER difference per run (same shots), regressed on lag = sample − 5.
  - Simple and directly answers "what does 15 h of staleness cost".
  - Weakness: the lag-0-to-lag-1 jump includes RL fit noise; only the slope over lag isolates drift.
- **B. Cross-decoding staleness profile (recommended for the drift question).**
  - Decode each series sample with the RL priors of all 16 samples, at r ≤ 70.
  - Plot LER(s, s′) against |s − s′|. Fit noise is the same at every lag ≥ 1, so the growth with lag
    is the drift cost.
  - This mirrors C2's staleness profile, but in logical errors.
  - Cost about 6 CPU-h, under 1 h on 8 workers.
  - Reverse-direction priors (s′ > s, a prior from the future) are a useful symmetric control.
- **C. Averaged stale prior.** Use the mean of ln p over the dev samples 00–04 as the "old" prior, to
  reduce fit noise. The fresh-vs-stale comparison then mostly measures drift (stale by 1–20 samples).
  Cheap; pairs with A.
- **D. Calibration-free variants.**
  - (i) Per run, from the run's own past W shots (online, as v1).
  - (ii) Per sample, from the detection events of that sample's r13 run, i.e. the same data the RL
    prior used, but without labels.
  - (ii) separates "label-free" from "fresh". Both need the correlated reweighting from 6.2.
- **E. Outcome metric.** Per-run paired LER differences, pooled with a permutation or sign test over
  runs. Optionally εd per sample with drift-inflated uncertainty, as in the paper's uncertainty
  analysis.
  - **Rough power, derived:** with 50,000 shots and 2–10% discordant predictions between two arms,
    the SE of a per-run LER difference is about 0.06–0.14 percentage points. That is under 1% relative
    at d=3 r50.
  - One series sample has 48 runs at r ≤ 70 (12 patch-bases × 4 round counts). Pooled over those, the
    SE falls to about 0.01–0.02 percentage points, i.e. relative LER changes of about 0.1% become
    resolvable per lag.

## Not done

- No decoding or observable-flip reading on samples 05–20.
- No C3 pre-registration.
- No commit.
- The C2 m2d check on the six `measurements.b8` files was not run (see Data on the VM).
