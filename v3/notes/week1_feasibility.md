# Week 1 feasibility: Google QEC data (Zenodo 13273331) for detector-rate drift

Updated 2026-12-08. Scope: **google_105Q_surface_code_d3_d5_d7.zip only**.
**google_72Q_surface_code_d3_d5_set1.zip and google_72Q_surface_code_d3_d5_set2.zip: not yet inspected.**
(set1's metadata fetch timed out partway, so `notes/zenodo_meta/google_72Q_surface_code_d3_d5_set1/` is
incomplete and was not used. set2 was never fetched.)
No drift statistics were computed. Only file structure, shapes and shot-order structure were checked.

## Sources

- **README**: `notes/zenodo_meta/google_105Q_surface_code_d3_d5_d7/files/google_105Q_surface_code_d3_d5_d7/README/README.md`
  (the only README in the zip).
- **Listing**: `notes/zenodo_meta/google_105Q_surface_code_d3_d5_d7/listing.tsv`
  (9,959 zip entries: path, size, compressed size, zip entry date_time) plus the 420 extracted `metadata.json`.
- **Summary**: `scripts/summarize_105q.py` → `notes/zenodo_meta/google_105Q_surface_code_d3_d5_d7/summary.txt`.
- **Paper**: arXiv:2408.13687v1, "Quantum error correction below the surface code threshold"
  (the paper this record accompanies). It was needed because the README is silent on acquisition.
  Quotes are from the arXiv PDF text, with page numbers.
- **Raw data (step 3)**: the zip was downloaded off-VM to `~/data/google_qec/google_105Q_surface_code_d3_d5_d7.zip`.
  - md5 `21fa6ad35b395d838ebcdbc92e364a12` and size 5,716,907,033 bytes both match the Zenodo record.
  - Extracted with Python `zipfile` to `~/data/google_qec/google_105Q_surface_code_d3_d5_d7/`:
    7,031 files, 12 GB, no unsafe member paths.
  - Zenodo itself is still unreachable from the VM (HTTP 403).
- **Shot-order check**: `scripts/sweep_structure.py` → `notes/sweep_structure_105q.txt` (all 420 runs).
  Per-run inspection: `scripts/google_qec.py` on `d3_at_q6_7/Z/r13` and `d5_at_q6_5/Z/r13`.

## Layout (README)

> "This dataset is organized in a nested directory structure according to certain useful attributes
> of the QEC memory experiments: dataset_dir ├── patch_dir │ ├── basis_dir │ │ ├── cycles_dir"

> "The naming convention is chosen to indicate the code distance and the location of the center qubit of the patch."

So one run is `<patch>/<basis>/r<rounds>/`, for example `d5_at_q6_5/Z/r13/`.

## a. What is stored, and how to load detection events

Each run contains `circuit_ideal.stim, circuit_noisy_si1000.stim, measurements.b8, sweep_bits.b8,
detection_events.b8, obs_flips_actual.b8, metadata.json, decoding_results/<pathway>/{error_model.dem,
obs_flips_predicted.b8}`. The README's own tree lists these, and the listing confirms 420 of each
(2,044 decoding pathway pairs).

- README on detection events: "Detection event data, describing which detectors flipped and did not flip in each QEC shot."
  "Stored in `b8` format … the `bits_per_shot` argument should be the number of detectors in the circuit,
  which can be determined from `circuit_ideal.stim`. Each shot's data is byte aligned by padding up to a
  multiple of 8 bits. Bits are packed into bytes in little endian order."
- README on raw data: "measurements.b8 … The actual measurement data collected from the device. The
  detection event data and observable flip data is derived from this data." It is reproducible with
  `stim m2d --circuit circuit_ideal.stim --in measurements.b8 --sweep sweep_bits.b8 …` (README Example 1).
- README on sweep bits: "the sweep bits are used to initialize the data qubits into different patterns of 0s and 1s."
- Formats: all shot data is `.b8`. There are no `.01` or `.npy` files.
- **Confirmed on raw data** (`google_qec.py`):

  | run | detection_events | measurements | sweep_bits | obs_flips_actual |
  |---|---|---|---|---|
  | `d3_at_q6_7/Z/r13` | **50,000 × 104** | 50,000 × 113 | 50,000 × 9 | 50,000 × 1 |
  | `d5_at_q6_5/Z/r13` | **50,000 × 312** | 50,000 × 337 | 50,000 × 25 | 50,000 × 1 |

  Widths come from `circuit_ideal.stim`. The 104 and 312 detectors match the file sizes
  (13 and 39 bytes per shot). `stim m2d` on `measurements.b8` + `sweep_bits.b8` reproduces
  `detection_events.b8` and `obs_flips_actual.b8` **exactly** for both runs. So all four files share
  one row order, and row i is the same shot in each.

## b. Acquisition order, timestamps, run or batch IDs

**There are no timestamps and no run or batch IDs. Within a run, the rows are grouped into 10
contiguous blocks of 5,000 shots, one per initialization pattern, in complement pairs.**

- README: no statement about shot order, timestamps, or runs or batches. All 420 `metadata.json` files
  carry the same six keys: `['basis', 'data_qubit_coords', 'distance', 'meas_qubit_coords', 'rounds', 'shots']`.
  There is no time, date, run, batch or seed field. Neither run's text files contain any
  time, date, run or batch field (`google_qec.py`).
- Zip entry timestamps do not record collection time. Every run's raw shot files carry date_times from
  `2024-08-16T20:46:38` to `2024-08-16T20:49:40`, i.e. all 420 runs inside 3 minutes. Decoding outputs
  are dated 2024-08-25. These are export dates (`summary.txt`).
- Paper SI, p. 21 (Sec. "Grid and Circuit Details"): "We acquire one (number of cycles, basis, code)
  dataset at a time, each with 50,000 repetitions (10 initialization bitstrings times 5,000 repetitions).
  The initialization bitstrings are 5 random bitstrings and their complements".
- **Sweep-bit structure, checked in all 420 runs** (`notes/sweep_structure_105q.txt`):
  - Every run has exactly **10 contiguous blocks of 5,000 shots** (rows 0–4999, 5000–9999, …, 45000–49999),
    with one constant init pattern per block.
  - **Order**: A, ~A, B, ~B, C, ~C, D, ~D, E, ~E. Each block is immediately followed by its bitwise
    complement, in all 420 runs. This is the paper's "5 random bitstrings and their complements",
    stored grouped by pattern.
  - The patterns are redrawn per run: all 420 block sequences are distinct.
  - 13 d=3 runs (and no d=5 runs) have only 8 distinct patterns, because one complement pair was
    drawn twice. A 9-bit string makes that likely; about 10 of 270 runs would be expected.
    The block and complement structure still holds in those runs.
  - Example, `d5_at_q6_5/Z/r13`: rows 0–4999 `0001110110010001001001110`, rows 5000–9999 its complement,
    rows 10000–14999 `0100000010111111000011100`, and so on (full listing via `google_qec.py`).
- What this does and does not establish:
  - The file is ordered by init block, which fits the paper's "10 initialization bitstrings times 5,000
    repetitions". Shots were not shuffled across the run.
  - Still **not documented**: that blocks were *acquired* in file order (A first), and that rows inside a
    block are in acquisition order. Both are plausible but carry no timestamps.

## c. Shots per run, collection time, runs per (device, d, rounds, basis)

**Every run has 50,000 shots, and there is exactly one run per (patch, basis, rounds).**

| d | patches | bases | rounds | runs | shots/run | runs per (patch, basis, rounds) | runs per (basis, rounds), pooled over patches |
|---|---|---|---|---|---|---|---|
| 3 | 9 | X, Z | 1, 10, 13, 30, 50, …, 250 (15 values) | 270 | 50,000 | 1 | 9 |
| 5 | 4 | X, Z | same 15 | 120 | 50,000 | 1 | 4 |
| 7 | 1 | X, Z | same 15 | 30 | 50,000 | 1 | 1 |

- Shot counts come from `metadata.json` (`"shots": 50000` in all 420 files). They agree with the file
  sizes, and with the loaded arrays for the two inspected runs.
- The paper's Fig. 1c caption says "Each datapoint represents 10^5 repetitions … averaged over logical
  basis (XL and ZL)". That is 2 × 50,000, so it is consistent.
- **Collection time: not stated** for the 105Q runs. The only timing figure is the QEC cycle time:
  "with a cycle time of 1.1 µs" (abstract, p. 1). For scale, 72Q repetition-code runs took
  "2×10^10 cycles of error correction comprising 5.5 hours of processor execution time" (p. 4), about 1 µs per cycle.
  - **My estimate, not stated in the paper:** processor QEC time per run is about 50,000 × r × 1.1 µs.
    That is 0.7 s at r = 13, 2.75 s at r = 50, and 13.75 s at r = 250.
  - One 2,000-shot window is about 2,000 × r × 1.1 µs: 29 ms at r = 13 and 0.55 s at r = 250.
  - Wall-clock time is longer and is not given. It includes reset, initialization, control overhead,
    and any gap between the 10 init blocks.

## d. When runs were collected relative to each other

**There are no dates. Only a partial order is described.**

- Paper SI, p. 21: "For experiments sweeping over several codes and numbers of cycles, such as Fig. 1c,
  we interleave experiments of different codes … We shuffle the order in which we measure each number
  of cycles. The order of enumeration is the following.
  `for n in num_cycles: for basis in (Z, X): for code in codes: take_data(n, basis, code)`"
- So for a fixed round count n, the Z runs of all codes come first, then the X runs. Codes are interleaved
  inside each basis. The order of the n values was shuffled, and that shuffle is not published.
  The order of `codes` is not published either.
- The Zenodo record says only "Collected 2024". Zip entry dates are export dates (see b).
  The total session length and any recalibration during the 105Q sweep are not stated.

## e. Stim circuit or DEM per run

**Yes.** Every run has `circuit_ideal.stim` (detector and observable definitions), `circuit_noisy_si1000.stim`
("The noisy version of the QEC circuit with SI1000 circuit error model") and one `error_model.dem`
per decoding pathway. Four pathways are present in all 420 runs: correlated matching or Harmony, each with an SI1000 or
"RL optimized" prior. Libra with the RL prior is present in 364 runs (234 d=3, 104 d=5, 26 d=7),
giving 2,044 pathway directories in total.
README: "The detector error model (DEM) `error_model.dem` can be used as a prior to configure a decoder."

## Verdict: **WITHIN-RUN**, over a short time span, with blocked shot order

- **Enough shots: yes.** Every run has 50,000 shots, which is 25 non-overlapping 2,000-shot windows.
- **Shots ordered: structure confirmed, acquisition order still undocumented.**
  - In all 420 runs, the file is 10 contiguous 5,000-shot blocks in complement pairs (A, ~A, …, E, ~E).
  - This matches the paper's description of how each run was acquired.
  - Measurements, sweep bits and detection events share one row order (m2d is exact).
  - There are no per-shot times, and nothing states that block order and within-block row order equal
    acquisition order. Treat shot index as ordinal time only.
- **Not ACROSS-RUN:** runs have no timestamps. The across-run order is only partially known, and the
  shuffled cycle order was not released.
- **Caveat that matters for Drift:** a whole run is roughly 1–14 s of processor time (r = 13 to 250).
  The windows can therefore show only fluctuations on the scale of seconds or less, such as bursts and
  leakage. They cannot show the minutes-to-hours drift (TLS, calibration) the fingerprint is meant to track.
- **Window and block confound, now confirmed:**
  - The init pattern changes every 5,000 shots, and 2,000-shot windows do not align with that.
  - Each complement pair covers exactly 10,000 shots, which is 5 windows. The third window of each pair
    (rows 4k–6k, 14k–16k, 24k–26k, 34k–36k, 44k–46k) straddles a pattern change, i.e. 5 of 25 windows.
  - Firing rates may depend on the init pattern, for example through T1 asymmetry on data qubits
    prepared in |1⟩. So a shift between windows can come from a pattern switch rather than from time.
  - The pre-registration should fix how windows relate to the blocks. Candidates: compare windows only
    within one block, use window sizes that tile 5,000 (e.g. 2,500 or 1,000), or treat the pattern
    as a covariate. I have not chosen one.

### 2,000-shot windows per run (non-overlapping, W = 2,000)

| d | runs | windows per run | windows in total | windows per run inside one init block |
|---|---|---|---|---|
| 3 | 270 | 25 (50,000 / 2,000, remainder 0) | 6,750 | 20 (5 straddle a block change) |
| 5 | 120 | 25 | 3,000 | 20 |
| (7) | 30 | 25 | 750 | 20 |

## Open checks

1. 72Q sets: not yet inspected. The paper's main text (p. 4) describes a 72Q time series:
   "we measure logical performance of one distance-5 and four distance-3 codes 16 times over 15 hours …
   between every four experimental runs, we recalibrate the processor".
   - If either 72Q zip holds those 16 repeats, it is the candidate for ACROSS-RUN drift on an hours scale.
   - Which zip holds them, and whether their times are recorded, is unverified.
2. I ran `m2d` and the shape check on two runs only. The sweep-block check covered all 420 runs.

## Loader (reuse; `scripts/google_qec.py`, verified on `d3_at_q6_7/Z/r13` and `d5_at_q6_5/Z/r13`)

```python
import json, numpy as np, stim
from pathlib import Path

def load_run(run_dir):
    """One run dir, e.g. .../d5_at_q6_5/Z/r13. Row i is the same shot in every array (file order)."""
    run_dir = Path(run_dir)
    c = stim.Circuit.from_file(str(run_dir / "circuit_ideal.stim"))
    b8 = lambda name, w: stim.read_shot_data_file(path=str(run_dir / name), format="b8", num_detectors=w)
    return dict(
        det=b8("detection_events.b8", c.num_detectors),     # bool [50000, n_det]  (d3 r13: 104, d5 r13: 312)
        obs=b8("obs_flips_actual.b8", c.num_observables),   # bool [50000, 1]
        sweep=b8("sweep_bits.b8", c.num_sweep_bits),        # bool [50000, d*d], constant per 5,000-shot block
        meta=json.loads((run_dir / "metadata.json").read_text()),
        circuit=c,
    )

# r = load_run(...)
# block = np.arange(50000) // 5000                          # init block 0..9; pairs (0,1), (2,3), ... are complements
# windows = r["det"].reshape(25, 2000, -1)                  # 25 non-overlapping 2,000-shot windows
```

## Files

- `requirements.txt`: pinned v3 venv.
- `scripts/zenodo_meta.py`: listing plus small-file extraction, remote or `--local`.
- `scripts/summarize_105q.py`: produces the counts, windows and timestamps above.
- `scripts/google_qec.py`: loader and per-run inspector (shapes, sweep blocks, other shot files).
- `scripts/sweep_structure.py`: sweep-block structure over all runs, plus the `--m2d` row-order check.
- `scripts/download_105q.sh`: resumable download, md5 check, then unzip with Python `zipfile`
  (`unzip` is not installed on the VM) to `~/data/google_qec/`.
