# C4 feasibility: a GNN decoder with and without the Drift fingerprint on the 72Q series

Date 2026-12-11 (L4 pilot added the same evening). Feasibility only.

- **What was used:** dev samples 00–04 and simulated shots. No series sample (05–20) was decoded or
  trained on.
  - The only real outcomes read are those of dev sample_04 (`q5_5`, Z, r = 10–70), to score the pilot
    model.
- **Scripts:**
  - `v3/scripts/c4_feasibility.py` (v3 venv) → `v3/results/c4/feasibility.json`.
  - `v3/scripts/c4_gnn_bench.py` → `v3/results/c4/gnn_bench_cpu.json` and
    `gnn_bench_cuda_B2048.json`.
  - `v3/scripts/c4_pilot.py` → `v3/results/c4/pilot/` (`pilot.json`, `pilot.log`, `run.log`,
    `throughput_d5_at_q5_5.json`, `pilot_model.pt`).
- **GPU environment:** separate from the v3 venv, pinned in `v3/requirements_c4.txt`: torch 2.7.0+cu126,
  torch_geometric 2.6.1, stim 1.15.0, pymatching 2.4.0, and the modular code at commit `458210a`.
  `torch_cluster` 1.6.3 is needed only for the PRR GNN.

## Verdict: FEASIBLE, with two design decisions

- **Code:** the Lange et al. code is public (MIT) and runs here. So does the group's newer modular
  GNN-RNN, which already reads this Zenodo record's layout.
- **Training data:** Stim samples Google's RL-prior DEMs fast enough that data generation is never the
  bottleneck.
- **Evaluation:** C3's per-shot error bits make the comparison with every PyMatching arm free. Nothing
  needs to be re-decoded.
- **Hardware:** the L4 works now (driver 580.196.07 on kernel 1077).
- **L4 pilot (dev only, d=3 `q5_5`, Z, 47 min of training on Stim shots from sample_04's RL
  DEM):**
  - The GNN-RNN trains at a **measured 18,000 shots/s**.
  - On sample_04's **real** runs it already makes **6–8% fewer errors than PyMatching correlated
    matching with the same RL prior**, at every round count (exact McNemar p from 6e-10 down to 1e-22).
  - It also makes fewer errors than Google's own correlated-matching predictions.
  - This is dev data, one hour and one patch, without the fingerprint. It is not a result, but it
    retires the "may not reach matching" risk.
- **Two design decisions before a prereg:**
  1. **Training distribution:** a network trained on one fixed DEM never sees the fingerprint vary,
     so it cannot learn to use it. Training needs a family of DEMs around the calibration point.
  2. **Sim-to-real gap in the fingerprint:** RL-prior DEMs produce 4–29% more detection events than
     the real runs they were fitted to. A fingerprint feature therefore has to be calibrated or
     expressed relative to the calibration hour.
- **Cost (measured L4 throughput):** one d=3 patch plus the d=5 patch, both bases, all four round
  counts, with a fingerprint model and a static model, is **35–70 L4-hours** with the GNN-RNN, at 2–4·10⁸
  shots per model.
  - The single-graph PRR GNN needs one model per round count and would cost about 110 h for less.

## 0. Novelty relative to arXiv:2610.03869 (the modular GNN-RNN paper)

**Read:** the abstract page and the full v1 HTML (Secs. I–VI, Apps. A–C, references) on 11 Dec 2026.
Quotes are verbatim and short (at most 125 characters). `[Z]` stands for a math symbol that the HTML
text renders as "ZZ".

**What it does:**
- **Only the 105-qubit device:** "[Z]-basis memory experiments on a 105-qubit processor comprising nine
  d=3 patches, four d=5 patches, and one d=7 patch" (Sec. IV.1.2).
  - The 72-qubit data, and Google's repeated samples taken at different times: not found.
- **Train and test shots come from the same runs:** "each with 50,000 shots per patch and basis, which
  we split 80/10/10 into training, validation, and test sets" (IV.1.2).
  - Stage 3: "split 80/10/10 into train, validation, and a held-out test set from which all reported
    numbers derive" (III.3).
- **Noise calibration:** per duration, from the device's own data: "From the device's real detection
  events we fit correlation probabilities" (III.3); "the same per-t calibrated p_ij detector error
  models" (IV.1.2).
  - It does not say which shots are used, or whether the model is ever refitted over time.
- **Node features are coordinates only:** "(x_i, y_i, τ_i)" (App. B.1). No detection-rate or other
  syndrome-statistics input.
- **Recalibration means retraining:** "the full pipeline can be rerun for every patch, experiment type
  and noise setting" (Sec. V).
- **Basis:** "Our Google results cover the [Z] basis; training the XX basis is straightforward but not
  yet done" (Sec. V).
- **The only use of "drift":** a figure caption about the IBM layout, not about decoding:
  "ibm_berlin's set of dead and degraded couplers drifts between recalibrations" (Fig. 7 caption,
  Sec. IV.3).
- **Searched for and not found:**
  - stale, fluctuat, non-stationary, TLS, leakage, cosmic, fingerprint, calibration-free, label-free,
    cross-day;
  - time-varying, except in the title of a cited reference (Spitz et al. 2018, an adaptive weight
    estimator), which the paper uses only as a calibration method.
- It never tests a decoder trained at one time on data from another time, on Google or IBM hardware.
  Its cross-setting tests span distance, duration and rotation angle.

**So C4 is new relative to it** on three counts:
1. it uses the 72Q set and its 15-hour series of samples;
2. it decodes later hours with a decoder fixed at one calibration time, with a staleness curve
   against gap and the matched PyMatching arms from C3;
3. it feeds a label-free detection-rate fingerprint, with a live-versus-frozen control.

**C4 claims neither** the architecture, which is theirs (and C4 should cite it as such), **nor** that
GNN-RNN decoders work on Google data (they showed that on 105Q, with same-run fine-tuning).

This check covers this paper only, not the wider literature.

## 1. Is the Lange et al. GNN code public, and does it run here?

**Yes: https://github.com/LangeMoritz/GNN_decoder** (MIT).
- Created July 2023, last push 21 Oct 2025, about 700 MB including the trained models of the paper's
  figs. 3, 5–7.
- The paper (Phys. Rev. Research 7, 023181 (2025), arXiv:2307.01241v2) cites it for its code.

**What it is** (from `src/`):
- **Nodes and graph:** one node per detection event, features (X/Z one-hot, x, y, t). A k-nearest-
  neighbour graph (k = 10, `torch_cluster.knn_graph`) with edge weight 1/distance².
- **Network:** 7 `GraphConv` layers (32-128-256-512-512-256-256), mean pooling, an MLP (256-128-64-1),
  and a sigmoid for the logical flip.
- **Training:** Adam at lr 1e-4, batches of 26,000 graphs. Fresh Stim samples every batch, 10⁷ graphs
  per epoch, about 10⁹ graphs in total in the paper. Shots with no detection event are skipped and
  counted as correct.
- **Scope:** one network per (distance, number of rounds). Training ran on A100s.

**It runs here, on CPU and on the L4.**
- **Install:** in a scratch venv, torch 2.4.1+cpu, torch_geometric 2.5.3, torch_cluster 1.6.3 and
  stim 1.15.0, the versions its `requirements.txt` pins, plus `wandb`, which it always imports.
- **On the L4:** the restated network runs training steps under torch 2.7.0+cu126 with
  `torch_cluster` 1.6.3 (`gnn_bench_cuda_B2048.json`).
- **Smoke test:** its unmodified `train_nn.py` trained a d=3, 3-round model on CPU: 2 epochs of 20,000
  graphs in 3.2 s, test accuracy 0.92 on its own circuit.
- The project's main `.venv` has torch 2.15 but no PyG. PyG's compiled extensions (`torch_cluster`) only
  ship for older torch versions, so the GNN needs its own environment (as above, with a CUDA build on
  the L4).

**It does not read Google data as is.**
- It is hard-wired to Stim's generated `surface_code:rotated_memory_z` circuits, with uniform noise and
  its own coordinate convention.
- Two changes are needed: sample from a DEM instead of a circuit, and map Google's detector
  coordinates to node features. That is about 50 lines: `graphs()` and `coords_types()` in
  `c4_gnn_bench.py` do it, and the `GNN7` class there restates the network with one extra node feature
  for the fingerprint.
- That roughly 100-line restatement is the smallest faithful re-implementation, if one is wanted
  rather than a fork.

**Newer and more directly usable: the modular GNN-RNN of the same group.**
- Lange, Fjeldså, Jonasson Johansson, Granath, arXiv:2610.03869. Code at
  https://github.com/LangeMoritz/modular-gnn-rnn-decoder (MIT, last push 19 Nov 2026).
- **Architecture:** a GNN (`GraphConv` 3→64→256, all node pairs in each window) encodes each window of
  2 rounds, and a 4-layer GRU integrates the windows. **One model covers all round counts.** d=5 is
  split into 2×2 overlapping d=3 tiles, so a d=3 model warm-starts it.
- **Google data:**
  - It already loads Google's Zenodo 13273331 layout (`gnnrnn/data.py`, `google()`). The paper uses the
    105Q patches, Z basis only.
  - Its `Layout`, `Simulated`, `Decoder` and `nn_decoder` ran unmodified on 72Q dev patches
    (`sample_04/d*_at_q5_5/Z`), on CPU and on the L4. The pilot below trained it.
  - X basis needs only a path change.
- **Their 105Q result, for scale:** for example `d3_at_q6_7` r = 10, LER 0.067 against 0.128 for their
  MWPM. Two caveats:
  - Their MWPM is uncorrelated PyMatching. On 72Q dev data, uncorrelated matching was 14–50% worse than
    correlated matching (C3 feasibility).
  - Their best models are fine-tuned on 80% of the shots of the very runs they test on.
- Their released models are on Zenodo (record 23335425), which this VM cannot reach. They were trained
  on 105Q, so they would not transfer to this device anyway.

## 2. Training on Stim shots from one sample's RL-prior DEM

**Yes.** `stim.DetectorErrorModel.compile_sampler()` on Google's `error_model.dem`:
- It keeps the `^` decompositions (Stim ignores them when sampling).
- It gives the same detector indexing and coordinates as the real `detection_events.b8`.
- It gives the observable flip as the label.
- This is how the C3 smoke test worked. The modular code's `Simulated` class does the same.

**Measured on dev** (`feasibility.json`; calibration candidate `sample_04`, patch `q5_5`):

| | d3 r10 | d3 r30 | d3 r50 | d3 r70 | d5 r10 | d5 r30 | d5 r50 | d5 r70 |
|---|---|---|---|---|---|---|---|---|
| detection events per real shot (= nodes) | 4.3 | 13.0 | 21.8 | 30.6 | 16 | 48 | 81 | 114 |
| per shot simulated from the RL DEM (X / Z) | 5.0 / 5.7 | 15.4 / 17.7 | 25.9 / 29.7 | 36.3 / 41.8 | 17.8 / 16.5 | 54.9 / 50.9 | 92.1 / 85.4 | 129 / 120 |
| per shot simulated from SI1000 | 2.4 | 7.5 | 12.6 | 17.8 | 8.0 | 24.9 | 41.8 | 58.7 |
| Stim DEM sampling, shots/s, one thread | 2.0–2.4 M | 0.55–0.61 M | 0.31–0.39 M | 0.23 M | 0.57–0.65 M | 0.15–0.18 M | 0.10 M | 0.075 M |

- **Sampling is never the bottleneck.**
  - Stim at d5 r70 samples 75,000 shots/s per thread.
  - One CPU worker of the GNN-RNN pipeline samples and builds graphs at 24,000–76,000 shots/s (d=3) and
    6,700–25,000 shots/s (d=5).
  - In the pilot, 7 workers kept the L4 busy: training ran at 18,000 shots/s end to end, against
    18,500 for the GPU alone.
- **Which DEM:**
  - The RL prior is tuned for decoding accuracy, not as a generative model. It over-produces detection
    events by 4–29% (part 3), and SI1000 under-produces them by about 45%.
  - Training on RL-DEM shots means training on somewhat noisier syndromes than the real ones.
  - **Option:** before simulating, rescale each ancilla's mechanisms so that the simulated pooled rates
    match the calibration hour's real rates. That is a moment-matched DEM, like the modular paper's
    "p_ij" stage or C3's CF estimator.
- **Which sample:**
  - **sample_05:** the series starts there. Its PyMatching twin, `RL:sample_05`, is already in the C3
    cache, which gives a like-for-like "calibrated once" comparison over gaps 0–15.
  - **A dev sample such as 04:** keeps every series file untouched until the prereg, but needs one extra
    PyMatching arm decoded (RL(04) on the evaluation runs, about 5 minutes on 8 workers for all 768).
  - The C3 post hoc showed that `sample_05`'s `q7_5` and d5 Z priors sit inside the hot-ancilla (8,5)
    episode (samples 05–11). Calibrating there bakes the episode in and tests whether a live fingerprint
    notices it end at sample 12.
  - Either choice is defensible. Decide it in the prereg.
- **How many shots:**
  - Lange et al. used about 10⁹ graphs (up to d=9, d_t=d).
  - Drift's own 3D CNN at d=5 (5 rounds) beat MWPM by about 36% after 1.5·10⁸ shots (notes 05/06).
  - The modular paper's stage-2 runs used roughly 10⁸–10⁹ shots per duration.
  - **The pilot's learning curve** (`pilot.json`): validation LER on simulated shots fell steeply up
    to about 10⁷ shots and was almost flat from 3·10⁷ to 5·10⁷.
  - At the end, 5·10⁷ shots in total (1.3·10⁷ per round count), it beat PyMatching correlated
    matching on both simulated and real shots (part 5).
  - **Working budget:** 2–4·10⁸ shots per GNN-RNN model, 4–8× the pilot. A fingerprint model trained
    on a family of DEMs sees more variety than the pilot and should get the upper end.

**L4 hours, measured** (NVIDIA L4, TF32 on, batch 2,048; `pilot.json`, `throughput_d5_at_q5_5.json`,
`gnn_bench_cuda_B2048.json`). Training throughput in shots/s:

| | r10 | r30 | r50 | r70 | joint step (one batch per r) |
|---|---|---|---|---|---|
| GNN-RNN d=3 | 91,300 | 25,700 | 14,600 | 10,300 | **18,500** (18,000 end to end in the pilot) |
| GNN-RNN d=5 (2×2 tiles) | 48,600 | 13,500 | 7,800 | 5,400 | **9,900** |
| PRR GNN d=3 (one model per r) | 72,900 | 16,700 | 9,900 | 7,000 | – |
| PRR GNN d=5 (one model per r) | 18,100 | 5,800 | 3,500 | 2,400 | – |

- **TF32:** without it, the GNN-RNN runs 1.3–1.4× slower (13,600 and 7,600 shots/s joint).
- **Batch size:** 4,096 gives no gain, and 8,192 does not fit in 24 GB at r = 70.
- **GPU versus CPU:** about 24–28× this VM's CPU for the PRR GNN and 31–35× for the GNN-RNN. My
  earlier CPU-based estimate assumed 50×, so it was 1.5–2× too optimistic.

Hours per model:

| architecture | budget | r10 | r30 | r50 | r70 | per model (all 4 r, one basis) |
|---|---|---|---|---|---|---|
| GNN-RNN d=3 | 2–4·10⁸ shots in total | | | | | **3.1–6.2 h** |
| GNN-RNN d=5 | 2–4·10⁸ shots in total | | | | | **5.6–11.2 h** (less with a d=3 warm start) |
| PRR GNN d=3 | 10⁸ per model | 0.4 h | 1.7 h | 2.8 h | 4.0 h | **8.8 h** (4 models) |
| PRR GNN d=5 | 3·10⁸ per model | 4.6 h | 14.4 h | 24.1 h | 34.4 h | **78 h** (4 models; 26 h at 10⁸) |

## 3. Computing the fingerprint consistently for simulated and real shots

**Definition:** use one function for both, f(window of W shots × detectors) → per-ancilla rates.
- **Simulated:** the window is W fresh shots from the same DEM as the training batch, as in Drift v2's
  training chunks (`drift.sample_chunk`: batch + 2,000 window shots from one noise state).
- **Real:** the window is the run's own shots.

**Pool over rounds (recommended).** Use each ancilla's interior detection rate pooled over the r − 1
interior layers, kept separate from the first- and last-layer detectors, whose statistics differ.
- **Noise at W = 2,000:** the pooled SE is 0.0006–0.0019, against 0.0050–0.0058 for a single detector.
  That is 3–9× less noise.
- **Compared with hours-scale drift:** C2's drift is σ ≈ 0.009 per round-rate, about 1.7× the
  unpooled per-detector noise. Pooling raises that ratio to about 5–15.
- **Works across round counts:** a pooled rate is comparable across r, so one model, or a GNN-RNN, can
  use it at every r.
- **Optional:** the unpooled per-detector channel can be added later, as in Drift v1.

**Window for real runs.** Use a trailing window of W = 2,000 shots inside the run (Drift's live
definition, causal).
- For the first 2,000 shots, either use an expanding window (at least 500 shots) or drop them from
  scoring. Every comparison must then use the same shot subset, which the C3 bits allow.
- **Within-run stability** (dev `sample_04`): per-ancilla pooled rates across the 10 blocks of 5,000
  shots vary 1.3–2.1× more than binomial noise (median). Single ancillas reach 4–15×.
- **Init pattern:** the alternating init-pattern blocks do not matter for most ancillas (even−odd
  |z| median 0.6–1.6), with single exceptions up to 11.
- So most ancillas are stable within a run, and a few move, which is what a live trailing window
  tracks. Leave-one-block-out (45,000 shots, as C3's CF) is the low-noise, non-causal alternative for a
  sensitivity check.

**The sim-to-real gap at the calibration hour.** At `sample_04`, the pooled rates simulated from its
own RL DEM exceed the real ones:
- by a median factor of 1.16–1.29 (d=3) and 1.04–1.15 (d=5) per configuration;
- from 0.77 to 1.89 for single ancillas.

SI1000 gives 0.52–0.60. A network trained on RL-DEM fingerprints would see real fingerprints mostly
outside its training range. Fixes, in order of preference:
1. **Relative fingerprint.**
   - Feature = rate / reference rate.
   - In training, the reference is the unperturbed calibration DEM simulated the same way. At test it is
     the real calibration-hour runs.
   - It equals 1 at the calibration point by construction, and the **frozen control is then exactly 1
     everywhere**.
2. **Moment-matched training DEM:** rescale the calibration DEM per ancilla so that simulated rates
   match the real calibration-hour rates (part 2), then use absolute rates.
3. **Both,** with the absolute rate as a second feature.

**Training distribution (required for the fingerprint to be learnable).** Each training chunk draws a
perturbed DEM around the calibration DEM, then the fingerprint shots and the batch from it, as in Drift
v2:
- per-ancilla log-normal scalings sized to C2's hours-scale drift;
- occasional hot ancillas (×1.5–2.5, the size of the (8,5) episode);
- the observed RL fit noise as a floor.

The static model trains on the same chunks without the feature.

**As a node feature:**
- Append it to each event node's features, so GraphConv inputs grow from 5 or 3 to 6 or 4.
- Event nodes only carry the fingerprint where something fired. An option is one "context" node per
  ancilla carrying its rate (to test on dev).
- Drift v2 found FiLM conditioning gave no gain, so start with the node feature.

## 4. Evaluation set and comparison with C3 without re-decoding

**Yes, no re-decoding is needed.**
- **The cache:** `~/data/google_qec/c3_cache/confirm/` holds, for all 768 C3 evaluation runs (16 series
  samples × 6 patches × 2 bases × r ∈ {10, 30, 50, 70}, no r13), the per-shot error bits of every arm:
  RL(t) for all 16 series priors, SI, CF (both settings), CF-r13, and Google's own predictions.
- **Shot order:** the bits are in file order. The audit reproduced them bit-for-bit from the raw files.
- **The C4 side:** store the GNN's per-shot errors the same way, then test each comparison with exact
  McNemar on identical shots:
  - GNN-live against GNN-frozen (the control);
  - GNN against PyMatching with the same calibration (`RL:sample_05`), the fresh prior, CF and SI.
- **The only case that needs decoding:** a dev calibration point, whose PyMatching twin (one arm) is not
  in the cache.
- **Development:** `c3_cache/dev/` has the same for the 240 dev runs (5 dev priors, SI, 6 CF settings,
  CF-r13, Google).
- **Scope:**
  - The GNN-RNN is Z-basis-ready, and X needs a path change.
  - A GNN trained on one patch does not know another patch's qubits.
  - So evaluate the patches it was trained for, or make cross-patch transfer an explicit exploratory
    arm. Cross-patch transfer is where a fingerprint should help most.

## 5. Runtime and design options

**Evaluation is cheap.** Inference costs about ⅓ of a training step per shot. With three passes per
shot (static, live, frozen), 128 runs (one patch, both bases) take about 0.1 h of L4 time at d=3 and
0.2 h at d=5. McNemar against cached bits takes minutes.

**The pilot's real-data check** (dev sample_04, `q5_5`, Z, all 50,000 shots per run).
- The GNN-RNN was trained for 47 min, only on Stim shots from sample_04's RL DEM, with no
  fingerprint and no real-data fine-tuning.
- It is compared on the same shots with the C3 dev-cache arms:

| | r10 | r30 | r50 | r70 |
|---|---|---|---|---|
| GNN-RNN pilot | **0.0547** | **0.1440** | **0.2124** | **0.2814** |
| PyMatching correlated, RL(04) (C3 "fresh") | 0.0593 | 0.1542 | 0.2261 | 0.2994 |
| Google's correlated matching, RL prior | 0.0559 | 0.1464 | 0.2145 | 0.2867 |
| CF (pooled, λ = 0) | 0.0629 | 0.1659 | 0.2382 | 0.3092 |
| SI1000 | 0.0651 | 0.1695 | 0.2415 | 0.3121 |
| McNemar against PyMatching RL(04): shots GNN wrong only / PyMatching wrong only (p) | 582 / 814 (6e-10) | 1,716 / 2,224 (6e-16) | 2,729 / 3,415 (2e-18) | 3,775 / 4,675 (1e-22) |

- **On simulated test shots** from the same DEM, the GNN-RNN also beats PyMatching correlated matching
  given the true DEM: 0.031 against 0.038 at r10, and 0.183 against 0.219 at r70.
- **Caveats:**
  - Dev data, the calibration hour itself (the "fresh" situation), one patch, Z basis only.
  - This is a feasibility check, not a C4 result.

| option | what | models | L4 training (central, range) | evaluation runs |
|---|---|---|---|---|
| **O1 minimal** | GNN-RNN, `d3_at_q5_5`, X and Z, all 4 r; fingerprint model + static model | 4 | **12–25 h** | 128 |
| **O2 core (recommended)** | O1 + `d5_at_q5_5` (a d=3 warm start may cut its time) | 8 | **35–70 h** | 256 |
| O2-PRR | As O2 with Lange 2025's single-graph GNN, one model per r; d=5 limited to r = 10, 30 at 3·10⁸ shots | 24 | about 35 h d=3 + 76 h d=5 | 192 |
| O3 full C3 parity | All 5 d=3 patches (one model each, or one cross-patch model + fingerprint) + d5 | 12–24 | about 85–170 h | 768 |
| O0 pilot | **done**: measured throughput and a 5·10⁷-shot learning curve, d=3 `q5_5` Z, dev | 1 | 47 min of training, 49 min in all, plus about 10 min for the d=5 and PRR throughput runs | dev only |

**Controls and arms for a prereg:**
- fingerprint model with the live fingerprint;
- the same weights with the frozen fingerprint (calibration-hour values, which equal 1 if relative);
- the static model;
- C3's cached PyMatching arms.

**Decision quantities** mirror C3: the staleness curve of each GNN arm against gap, plus live minus
frozen, paired.

**Risks:**
1. **Absolute accuracy: largely retired by the pilot.**
   - Trained only on simulated RL-DEM shots, the GNN-RNN beat PyMatching correlated matching on real
     dev shots of its calibration hour by 6–8%.
   - Still open: whether that holds at d=5, in the X basis and with a fingerprint model trained on a
     DEM family.
2. **Sim-to-real fingerprint gap** (part 3), solved by design, not by data.
3. **Budget:** d=5 with the per-r PRR network is expensive (measured). The GNN-RNN keeps O2 within
   about 1.5–3 days of L4 time.

## Hardware

- **When this note was first written,** the L4 (`g2-standard-8`) was attached but unusable. Kernel
  `6.8.0-1077-gcp` had no NVIDIA module, which was installed only for kernels 1070 and 1073.
- **Now it works:** `nvidia-smi` shows the NVIDIA L4 with driver 580.196.07 on kernel 1077.
  - torch sees it in both the main `.venv` (2.15+cu132) and the C4 environment (2.7.0+cu126).
  - Measured matmul: 9.5 TFLOP/s in FP32 and 29.5 TFLOP/s in TF32.

## Files

- `v3/scripts/c4_feasibility.py` and `v3/results/c4/feasibility.json`: dev measurements (events per
  shot, Stim speed, fingerprint sim against real, within-run stability).
- `v3/scripts/c4_gnn_bench.py` with `v3/results/c4/gnn_bench_cpu.json` and
  `gnn_bench_cuda_B2048.json`: training-step timing of both architectures on 72Q-shaped graphs from
  simulated dev shots (CPU), and of the PRR GNN on the L4.
- `v3/scripts/c4_pilot.py` and `v3/results/c4/pilot/`: L4 throughput of the GNN-RNN (d=3 and d=5),
  the 47-min d=3 training run with its learning curve, and the final simulated and real dev LERs.
- `v3/requirements_c4.txt`: the GPU environment.

Sources: [Lange et al., arXiv:2307.01241v2 / PRR 7, 023181 (2025)](https://arxiv.org/abs/2307.01241);
[GNN_decoder](https://github.com/LangeMoritz/GNN_decoder);
[modular-gnn-rnn-decoder](https://github.com/LangeMoritz/modular-gnn-rnn-decoder) (arXiv:2610.03869).
