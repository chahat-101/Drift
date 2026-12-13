# Drift v3, checkpoint C4: pre-registration
## Does a GNN decoder trained at one calibration hour age, and does a syndrome fingerprint fix it?

Author: Chahat Patel. Written 13 Dec 2026 (IST), before any training on, or decoding of, series
samples 05-20 with a neural decoder. Commit this file before training; record its commit hash in
the results note.

### 0. What is already known
- C1-C3 (done): hours-scale drift on the 72Q series; old PyMatching priors cost a material share of
  calibration's gain at d = 3 and d = 5 (robust); a label-free noise estimate beats an 8 h old prior
  at d = 5 (robust), not robustly at d = 3. C3 post hoc found a real hot ancilla on patch q7_5 in
  hours 05-11.
- C4 feasibility (`v3/notes/c4_feasibility.md`): the modular GNN-RNN decoder of Lange et al.
  (arXiv:2610.03869; code LangeMoritz/modular-gnn-rnn-decoder, MIT) runs here and reads this data.
  That paper trains and tests on the same runs of the 105Q device and has no time-split test and no
  rate input. Pilot (dev only): trained on Stim shots from dev sample_04's RL DEM, it made 6-8% fewer
  errors than PyMatching with the same prior on sample_04's real runs. L4 speed: about 18,000 shots/s
  (d = 3), 9,900 (d = 5).
- No neural decoder has been trained on, or has decoded, any run of samples 05-20.

### 1. Question
A GNN-RNN decoder is trained once, at the calibration hour sample_05, on simulated data. Over the
next 15 hours of real data:
(a) does it age, as PyMatching with a fixed prior does?
(b) does feeding it Drift's fingerprint (each ancilla's recent detection rate, relative to the
calibration hour) reduce its errors compared with the same weights given a frozen fingerprint?

### 2. Data (fixed)
- Zenodo 13273331, 72Q set1, md5 checked. Patches `d3_at_q5_5` (d = 3) and `d5_at_q5_5` (d = 5),
  both bases, round counts r = 10, 30, 50, 70 (the C3 evaluation set for these patches).
- **Calibration hour:** sample_05. Its RL prior (`correlated_matching_decoder_with_rl_optimized_prior`)
  is the training noise model. Known in advance: the d = 5 Z prior of sample_05 is "anomalous" under
  the C3 post hoc rule (a mechanism above p = 0.10). This is kept, as a real calibration would have it.
- **Test samples:** 06-20 (gaps g = 1..15 hours, about). sample_05 (g = 0) is reported but not used
  in any hypothesis.
- **Evaluation shots:** in every run, shots 2,001-50,000 (48,000 per run). The first 2,000 are left
  out for every arm, because the live fingerprint needs 2,000 earlier shots.
- **Dev:** samples 00-04, real runs, used only for the sanity checks in section 6. Never reported as results.
- Random seed for every random step: 20261213.

### 3. Models and arms
Architecture and training hyperparameters: exactly the pilot configuration (`v3/scripts/c4_pilot.py`
at its committed version), TF32 on. One model per (distance, basis, type). One seed each.
Training budget: 2 x 10^8 shots per model at both distances, the same for every model.

- **GNN-static:** trained on Stim shots from the sample_05 RL DEM only. No fingerprint input.
- **GNN-FP:** same architecture plus one node feature: the fingerprint value of the node's ancilla.
  Trained on a family of perturbed DEMs around the sample_05 RL DEM (section 4).
  - **GNN-FP live:** fingerprint computed from the run's own previous 2,000 shots.
  - **GNN-FP frozen:** same weights, fingerprint fixed at 1 for every ancilla (the calibration-hour state).
- **PyMatching arms, from the C3 cache (no re-decoding):** PM-stale = RL(05) prior; PM-fresh = RL(s),
  the same hour's prior; PM-CF = C3's calibration-free arm. Restricted to the same evaluation shots.

### 4. Fingerprint and training family
- **Fingerprint:** for each ancilla, its detection rate pooled over interior rounds in a window of
  2,000 shots, divided by a reference rate. The same function is used for simulated and real shots.
  - Real data: window = the 2,000 shots before the shot being decoded, in the same run. Reference =
    the ancilla's rate in sample_05's r = 13 run of the same patch and basis (detection events only,
    no outcome labels).
  - Simulated data: window = 2,000 separate shots from the same perturbed DEM. Reference = the
    ancilla's rate under the unperturbed sample_05 DEM (10^6 simulated shots).
  - Expressing it relative to the calibration hour removes the known offset between RL DEMs and real
    detection rates (feasibility: RL DEMs give 4-29% more detection events than reality).
- **Perturbation family for GNN-FP** (scales estimated from the dev priors 00-04 only):
  - A new perturbed DEM every 25,600 training shots.
  - Global log-scale ~ N(0, sigma_g); per-mechanism log-scale ~ N(0, sigma_m). sigma_g and sigma_m are
    the standard deviations of the mean and per-mechanism log-ratios between pairs of dev priors,
    divided by sqrt(2).
  - With probability 0.5, a hot-ancilla event: one ancilla chosen at random; every mechanism that
    touches it is scaled by a factor drawn log-uniformly from [1, 4]. Declared openly: this element is
    motivated by the hot ancilla seen in C3's post hoc analysis of the series. Its position is random
    and its size range generic, so it does not encode where or when that event happened.
  - Probabilities clipped to [10^-6, 0.5).
  - Stale-fingerprint augmentation as in Drift v2: 30% of training batches get the fingerprint of
    another perturbed DEM, or a 50/50 mix of two.

### 5. Quantities, hypotheses and decision rules
For arm M and test sample s: E_M(s) = logical errors over all evaluation shots of sample s at that
distance (both bases, all four round counts). Each distance is decided separately, at alpha = 0.01,
with no further correction.

- **H1 (the GNN ages):** a(s) = log(E_GNN-static(s) / E_PM-fresh(s)) for s = 05..20 (PM-fresh removes
  how hard each hour is). Statistic: least-squares slope of a(s) against g = s - 5. Null: 10,000
  random orderings of the 16 samples. One-sided p for a positive slope. The same statistic for PM-stale
  is reported alongside, for comparison.
- **H2 (fingerprint helps; primary):** GNN-FP live vs GNN-FP frozen on samples 06-20, all evaluation
  shots pooled. Exact two-sided McNemar, p < 0.01 with live making fewer errors. Event-level check
  (reported with it): number of samples, out of 15, in which live makes fewer errors, with a one-sided
  sign test.
- **H3 (fingerprint model at least as good as the static one):** GNN-FP live vs GNN-static on samples
  06-20, exact two-sided McNemar. "Holds" if p < 0.01 with live making fewer errors.
- **H4 (trained once plus fingerprint vs recalibrated every hour):** GNN-FP live vs PM-fresh on samples
  06-20, exact two-sided McNemar. "Holds" if p < 0.01 with GNN-FP live making fewer errors.

Effect sizes reported in every case: relative error differences with 95% bootstrap CIs over test
samples (2,000 resamples), and all arms' errors per sample and per gap.

### 6. Checks (before any series decoding)
1. **Does GNN-FP use the fingerprint?** On simulated test data drawn from the training family (new
   seeds, 10^6 shots), live vs frozen McNemar must give p < 0.01 with live better. If not, the
   confirmatory run still happens once, and an H2 null is reported as "the model did not learn to use
   the fingerprint", not as "fingerprints do not help".
2. **Fingerprint pipeline:** on 10^6 shots simulated from the unperturbed sample_05 DEM, every
   ancilla's fingerprint must average 1.00 +/- 0.02.
3. **Real-data sanity on dev:** on samples 00-04 real runs (same patches, bases and round counts),
   GNN-static and GNN-FP frozen must each make no more than 5% more errors than PyMatching with the
   sample_05 RL prior. If a model fails, it has a bug: fix on simulated or dev data and retrain.
   Dev numbers are reported only as pass or fail.
4. **Training curves:** simulated validation loss is logged; a model whose loss rises over the last
   20% of training is flagged in the results note (no retraining for this alone).

### 7. Exploratory (reported, no decision rule)
- Live minus frozen gain as a function of gap g, and in hours 05-11 vs 12-20.
- GNN-FP live vs PM-CF; GNN-static vs PM-stale.
- Per basis and per round count; d = 5 Z separately (anomalous calibration prior).
- A sample_05-only view (g = 0): cost of training on a family rather than a single DEM.

### 8. Limitations (stated in advance)
- One calibration hour, two patches, one seed per model; no ensembles.
- Training is on simulated shots from Google's fitted priors, which overstate detection rates; the
  relative fingerprint handles the offset only to first order.
- The causal fingerprint lags real changes by up to 2,000 shots (well under a second here).
- The hot-ancilla augmentation was motivated by a series observation (section 4).

### 9. What each outcome means
| Outcome | Meaning | Next |
| --- | --- | --- |
| H2 holds | A syndrome fingerprint makes a once-trained GNN adapt on real hardware | Central v3 result; write up; offer it to Granath's group as an extension of their decoder. |
| H2 holds and H4 holds | Trained once plus fingerprint beats hourly-recalibrated matching | Strongest possible headline; check it with a second seed before claiming. |
| H1 holds, H2 fails (check 1 passed) | GNNs age, and this fingerprint does not fix it | Report as a negative result; next: richer fingerprints or fine-tuning. |
| H1 fails | The GNN does not age measurably over 15 h | Report: GNNs are more robust to drift than matching with a fixed prior. |
| Check 1 fails | The model ignored the fingerprint | Report; training design is the problem, not the idea. |

### 10. Fixed procedure
1. Commit this file (and the pilot code it refers to).
2. Build the training and fingerprint pipeline on simulated and dev data only.
3. Train all models (d = 3 first, then d = 5; both are run whatever d = 3 shows).
4. Run the section 6 checks.
5. Freeze the code and model files (commit code; record model checksums), then decode the series once.
6. Report everything in `v3/notes/c4_results.md`: this file's hash, the frozen code's hash, model
   checksums, all checks (including failures), and any deviation, with reasons.
