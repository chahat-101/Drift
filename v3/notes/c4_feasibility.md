# C4 feasibility: a GNN decoder with and without the Drift fingerprint on the 72Q series

Date 2026-12-11. Feasibility only.

- **What was used:** dev samples 00–04 and simulated shots. No series sample (05–20) was decoded or
  trained on, and no outcome of any real run was read.
- **Scripts:**
  - `v3/scripts/c4_feasibility.py` (v3 venv) → `v3/results/c4/feasibility.json`.
  - `v3/scripts/c4_gnn_bench.py` (a separate torch/PyG venv, recipe in the script header) →
    `v3/results/c4/gnn_bench_cpu.json`.

## Verdict: FEASIBLE, with one hardware fix and two design decisions

- **Code:** the Lange et al. code is public (MIT) and runs here. So does the group's newer modular
  GNN-RNN, which already reads this Zenodo record's layout.
- **Training data:** Stim samples Google's RL-prior DEMs fast enough that data generation is never the
  bottleneck.
- **Evaluation:** C3's per-shot error bits make the comparison with every PyMatching arm free. Nothing
  needs to be re-decoded.
- **Hardware fix:** the L4 is attached to this VM, but its driver is not loaded (see "Hardware").
- **Two design decisions before a prereg:**
  1. **Training distribution:** a network trained on one fixed DEM never sees the fingerprint vary,
     so it cannot learn to use it. Training needs a family of DEMs around the calibration point.
  2. **Sim-to-real gap in the fingerprint:** RL-prior DEMs produce 4–29% more detection events than
     the real runs they were fitted to. A fingerprint feature therefore has to be calibrated or
     expressed relative to the calibration hour.
- **Cost:** one d=3 patch plus the d=5 patch, both bases, all four round counts, with a fingerprint
  model and a static model, is about **40 L4-hours (range 20–85)** with the GNN-RNN.
  - The single-graph PRR GNN costs about the same per shot at d=3 and about 2× more at d=5, and needs one
    model per round count.
  - Pin the throughput with a ~1 h L4 pilot first.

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

**It runs here.**
- **Install:** in a scratch venv, torch 2.4.1+cpu, torch_geometric 2.5.3, torch_cluster 1.6.3 and
  stim 1.15.0, the versions its `requirements.txt` pins, plus `wandb`, which it always imports.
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
  - Its `Layout` and `Simulated` classes ran unmodified on a 72Q dev patch (`sample_04/d*_at_q5_5/Z`)
    in the benchmark below.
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

- **Sampling is never the bottleneck.** Even d5 r70 samples at 75,000 shots/s per thread, against a
  training step of a few thousand shots/s on the GPU. Graph building in numpy runs at 6,000–220,000
  graphs/s per thread, 50–70× faster than a CPU training step.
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
  - **Working budget:** 10⁸ shots per (model, round count) at d=3, 1–3·10⁸ at d=5. A learning curve in
    the pilot should confirm it.

**L4 hours.** The L4 could not be used today (see "Hardware"). The estimates take this VM's measured
CPU training throughput (`gnn_bench_cpu.json`, 8 vCPU, torch 2.4.1 CPU) and assume the **L4 is 50×
faster, range 25–100×**.
- Drift's CNN ran inference 27× faster on this L4 than on this CPU (note 04), and training gains more.
- A FLOP and bandwidth estimate for `GNN7` (about 7.5 MFLOP and 0.2 MB of gather traffic per node per
  step) gives 0.5–1.5 M nodes/s on an L4, against the measured 1.1·10⁴ nodes/s on the CPU.
- These are estimates to be replaced by the pilot.

| architecture | shots | r10 | r30 | r50 | r70 | all 4 r, one basis |
|---|---|---|---|---|---|---|
| PRR GNN (one model per r), d=3 | 10⁸ per model | 0.2 h | 0.9 h | 1.5 h | 2.1 h | **4.7 h** (2.4–9.4) |
| PRR GNN (one model per r), d=5 | 3·10⁸ per model | 2.1 h | 7.7 h | 13.3 h | 19.1 h | **42 h** (21–84) |
| GNN-RNN (one model for all r), d=3 | 10⁸ per r | 0.2 h | 0.7 h | 1.1 h | 1.7 h | **3.7 h** (1.8–7.4) |
| GNN-RNN (one model for all r), d=5 | 10⁸ per r | 0.4 h | 1.1 h | 2.1 h | 3.4 h | **7.0 h** (3.5–14), less with a d=3 warm start |

CPU throughput behind the table (graphs/s per training step): PRR d3 3,073 / 602 / 368 / 265 and d5
789 / 217 / 125 / 87; GNN-RNN d3 2,642 / 818 / 492 / 333 and d5 1,542 / 514 / 260 / 165.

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
shot (static, live, frozen), 128 runs (one patch, both bases) take about 0.1 h of L4 time at either
distance. McNemar against cached bits takes minutes.

| option | what | models | L4 training (central, range) | evaluation runs |
|---|---|---|---|---|
| **O1 minimal** | GNN-RNN, `d3_at_q5_5`, X and Z, all 4 r; fingerprint model + static model | 4 | **15 h** (7–30) | 128 |
| **O2 core (recommended)** | O1 + `d5_at_q5_5` with a d=3 warm start | 8 | **43 h** (21–85) | 256 |
| O2-PRR | As O2 with Lange 2025's single-graph GNN, one model per r (d=5 at 3·10⁸ shots); d=5 limited to r = 10, 30 | 24 | about 19 h d=3 + 39 h d=5 | 192 |
| O3 full C3 parity | All 5 d=3 patches (one model each, or one cross-patch model + fingerprint) + d5 | 12–24 | about 100 h (50–200) | 768 |
| O0 pilot (do first) | 1 h on the L4: throughput, plus a 10⁷-shot learning curve at d3 r10 against PyMatching on dev | – | 1–2 h | dev only |

**Controls and arms for a prereg:**
- fingerprint model with the live fingerprint;
- the same weights with the frozen fingerprint (calibration-hour values, which equal 1 if relative);
- the static model;
- C3's cached PyMatching arms.

**Decision quantities** mirror C3: the staleness curve of each GNN arm against gap, plus live minus
frozen, paired.

**Risks:**
1. **Absolute accuracy:** a GNN trained only on simulated RL-DEM shots may not reach PyMatching
   correlated matching on real data. The modular paper's best real-data numbers needed fine-tuning on
   real shots of the same runs. The live/frozen comparison is still valid without that. Fine-tuning on
   real calibration-hour shots is an option if those runs are then excluded from evaluation.
2. **Sim-to-real fingerprint gap** (part 3), solved by design, not by data.
3. **Budget:** d=5 with the per-r PRR network is expensive. The GNN-RNN keeps C4 within about two days
   of L4 time.

## Hardware: the L4 is attached but unusable right now

- The VM is a `g2-standard-8` and `lspci` shows the NVIDIA L4 (device 27b8). But `nvidia-smi` fails and
  no `nvidia` kernel module is loaded.
- The running kernel is `6.8.0-1077-gcp`. The installed driver modules
  (`linux-modules-nvidia-580-server-open`) exist only for kernels `1070` and `1073`.
- The meta-package is still at `1073`, so the kernel update left the driver behind.
- **Fix (needs sudo, your call):** either install `linux-modules-nvidia-580-server-open-6.8.0-1077-gcp`
  (or update the meta-package) and reboot, or boot kernel `1073`. Then check `nvidia-smi` and
  `torch.cuda.is_available()`.
- The user-space libraries are at 580.178 and `nvidia-compute-utils` at 580.196, so check they match
  the module after the fix.

## Files

- `v3/scripts/c4_feasibility.py` and `v3/results/c4/feasibility.json`: dev measurements (events per
  shot, Stim speed, fingerprint sim against real, within-run stability).
- `v3/scripts/c4_gnn_bench.py` and `v3/results/c4/gnn_bench_cpu.json`: CPU training-step timing of both
  architectures on 72Q-shaped graphs from simulated dev shots.

Sources: [Lange et al., arXiv:2307.01241v2 / PRR 7, 023181 (2025)](https://arxiv.org/abs/2307.01241);
[GNN_decoder](https://github.com/LangeMoritz/GNN_decoder);
[modular-gnn-rnn-decoder](https://github.com/LangeMoritz/modular-gnn-rnn-decoder) (arXiv:2610.03869).
