# C2 feasibility: the 72Q "16 times over 15 hours" series

Date 2026-12-08. Inspection only: README text, file listings, file sizes and the paper.
**No data was downloaded and no drift or rate statistic was computed.**

## Sources

- `notes/meta72/<zip>/…README__README.md` and `listing.txt` for both 72Q zips (paths only).
- `notes/zenodo_meta/google_72Q_surface_code_d3_d5_set1/listing.tsv` from the earlier set1 fetch.
  - It records path, size, compressed size and zip entry date_time.
  - **Its 79,784 paths match `meta72/…set1/listing.txt` exactly**, so the listing is complete.
    Only its `files/` extraction is partial (144 `metadata.json`).
- `scripts/summarize_72q.py` → `notes/zenodo_meta/google_72Q_surface_code_d3_d5_set1/summary.txt`.
- Paper: arXiv:2408.13687v1 (main text p. 4; SI Table S2 p. 13; SI Fig. S2 caption p. 14).

## Which zip: `google_72Q_surface_code_d3_d5_set1.zip` (30.2 GB)

- **Paper main text, p. 4:** "Using our 72-qubit processor, we measure logical performance of one
  distance-5 and four distance-3 codes 16 times over 15 hours, with the results shown in Fig. 2e."
- **SI Table S2, p. 13**, row `google 72Q surface code d3 d5 set1`: "This surface code dataset
  corresponds to Fig. 2(e) in the main text, which represents the last 16 experiments that were run
  consecutively." The row lists 21 experiments, X and Z, distances 3 and 5, cycles 1 to 250, and
  5 × 10^4 shots.
- **SI Fig. S2 caption, p. 14:** "The first dataset [set1] corresponds to the 15-hour sweep in
  Fig. 2(e) of the main text."
- **set1 README, line 28:** "*The last 16 experiments in this dataset were performed sequentially
  during the course of 15 hours.*"
- **set2 is not the series.** Its README replaces that line with: "In some experiments, the device
  was well calibrated, while in others the calibrations have not been refreshed for several days.
  This selection is intended for testing the decoding algorithms under a wide range of experimental
  conditions."
  - It has 35 samples, 4,641 runs and rounds 5–50; Table S2 gives 6 × 10^4 shots.
  - It has no stated order or timing.
  - Not used for C2.

The two READMEs are otherwise identical apart from the decoder lists (checked with `diff`).

## Layout of set1

The README describes the layout as `dataset_dir / sample_dir / patch_dir / basis_dir / cycles_dir`:

> "The `dataset_dir` contains subdirectories for each sample, named `sample_00`, `sample_01`, etc.
> A single such sample can be thought of as a collection of QEC data acquired in one experiment."

So one *experiment* of the paper is one `sample_XX`. From `summary.txt`:

| | value |
|---|---|
| samples | 21: `sample_00` … `sample_20` |
| patches per sample | 6, identical in every sample: `d3_at_q3_5, d3_at_q5_3, d3_at_q5_5, d3_at_q5_7, d3_at_q7_5, d5_at_q5_5` |
| bases | X, Z |
| rounds | 1, 10, 13, 30, 50, …, 250 (15 values; same as 105Q) |
| runs per sample | 180 (6 × 2 × 15), all complete (7 data files each) |
| runs total | 3,780 |
| **shots per run** | **50,000 in all 3,780 runs** (`obs_flips_actual.b8` = 50,000 bytes at 1 byte per shot; the 144 extracted `metadata.json` agree, 144/144) |
| per-run files | same as 105Q: `circuit_ideal.stim, circuit_noisy_si1000.stim, measurements.b8, sweep_bits.b8, detection_events.b8, obs_flips_actual.b8, metadata.json, decoding_results/…` |
| `metadata.json` keys | `basis, data_qubit_coords, distance, meas_qubit_coords, rounds, shots`; no time field |
| sweep bits | 2 bytes per shot (d=3), 4 (d=5); compress to about 0 bytes, so structured as in 105Q. Block layout not verified without data. |

**The series is `sample_05` … `sample_20`** (the last 16 of 21).
- Over those 16 samples, each (patch, basis, rounds) configuration is measured 16 times.
- That is 2,880 runs and 144 M shots in total.
- Dropping r01 as in C1, it is 140 d=3 and 28 d=5 configurations, each with 16 × 50,000 shots.

**Patch count differs from the paper.** The paper says "one distance-5 and four distance-3 codes",
but each sample has **five** d=3 patches. Four are the quadrants `q3_5, q5_3, q5_7, q7_5`
(Fig. 2d: "averaged over four quadrants"). The fifth, `d3_at_q5_5`, is centred on the d=5 patch.
Whether the centre d=3 was part of Fig. 2e is not stated.

## Collection time and order

**There are no per-run or per-sample collection times. The order of the 16 samples is documented.**

- **Order:**
  - The README names samples `sample_00, sample_01, …` and says "the last 16 experiments … were
    performed sequentially".
  - Table S2 says "the last 16 experiments that were run consecutively".
  - "Last" only makes sense if the sample numbering is chronological, so the series order is
    `sample_05` → `sample_20`.
  - Supporting but weak: the raw-file zip timestamps increase strictly with sample index.
- **No times:**
  - `metadata.json` has no time field.
  - The zip entry date_times are file-write times. All 21 samples were written between
    2024-07-29 20:15 and 22:55 (2 h 40 min, about 8 min apart, each sample within about 1 min),
    which does not match a 15-hour acquisition. Directory entries are dated 2024-08-22 (packaging).
- **Spacing (derived):** 15 h / 16 experiments ≈ 56 min per sample on average. Neither the
  individual start times nor the gaps are given.
- **Inside a sample:**
  - The run order is not documented for 72Q.
  - If the 105Q acquisition loop applies (SI p. 21: "for n in num_cycles: for basis in (Z, X):
    for code in codes", with the order of n shuffled, described "such as Fig. 1c"), the runs of one
    sample are spread over its roughly 1 h in an unknown order.
  - So one sample is a time point with up to about ±30 min smear for any given run.
- **Recalibration (paper p. 4):** "between every four experimental runs, we recalibrate the
  processor to account for potential qubit frequency and readout signal drift."
  - Which sample boundaries carry a recalibration is not stated. If counting starts at `sample_05`,
    it would fall after samples 08, 12 and 16, but that is inference.
  - Before the series: "we employ a frequency optimization strategy which forecasts defect
    frequencies of two-level systems (TLS)".
  - Paper's own reading: "the performance of the worst distance-3 quadrant appears to fluctuate due
    to a transient TLS moving faster than our forecasts".
- **Samples 00–04:** these precede the series and are not part of it. Their timing relative to it is
  not stated.

## Verdict: **HOURS-SCALE TESTABLE**

- **Repeated identical configurations:** each (patch, basis, rounds) is measured in each of 16
  samples, with 50,000 shots per run. Per-detector rates can therefore be compared across time
  points at equal circuit, patch and basis.
- **Known order:** `sample_05` → `sample_20` is documented as consecutive, spanning about 15 h.
- **Resolution: ordinal, about 1 h.** There are no absolute times, and spacing is only known on
  average (≈ 56 min). Runs inside a sample have unknown times within that hour.

### What the C2 pre-registration has to handle

1. **Ordinal time only.** Test trend or change against sample index; lags are in samples
   (≈ 1 h each, assumed).
2. **Recalibrations every four runs**, at boundaries that are not given. Rate changes will mix
   drift between recalibrations with resets at recalibrations. Decide in advance whether to model
   4-sample segments (boundaries assumed), use only adjacent-sample changes, or treat recalibration
   as unknown.
3. **TLS fluctuation is already reported** for one d=3 quadrant (paper p. 4). Expect patch-specific
   effects; decide whether patches are analysed separately or pooled.
4. **Within-sample time smear.** Matching on (patch, basis, rounds) gives equal circuits, but not
   equal times inside the hour.
5. **Within-run structure:** check whether the 72Q sweep bits form 10 × 5,000 complement blocks as
   in 105Q before reusing the C1 half-block code. Possibly use C1's within-run results as the
   "fast" noise floor.
6. **Patch set:** decide whether to include the centre `d3_at_q5_5`, which may not be in Fig. 2e.
7. **Dev set:** for example, samples 00–04 (not in the series) or one patch. Fix this before any
   statistic.

## Data needed (not downloaded)

| files for samples 05–20 (2,880 runs) | compressed | uncompressed |
|---|---|---|
| `detection_events.b8` | 8.50 GB | 21.81 GB |
| `measurements.b8` (only for an m2d re-check) | 13.19 GB | 22.15 GB |
| `sweep_bits.b8`, `obs_flips_actual.b8`, `circuit_ideal.stim`, `metadata.json` | 0.04 GB | 0.83 GB |
| whole set1 zip | 30.12 GB | |

- Zenodo is still blocked from the VM (HTTP 403, re-checked 2026-12-08).
- Option A: download the 30.1 GB zip elsewhere and copy it over. **This does not fit as is:**
  40 GB is free (2026-12-08), and the zip plus samples 05–20 extracted without `measurements.b8`
  (about 23 GB) needs about 53 GB. It needs either selective extraction straight from the zip with
  the zip deleted afterwards, or first freeing the 105Q copies (5.7 GB zip, 12 GB extracted, after
  C1 is archived).
- Option B: run remotezip from an unblocked machine to extract only the about 8.5 GB needed. This
  fits easily.
