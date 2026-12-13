"""C4 GPU pilot (DEV ONLY; no series sample 05-20 is read).

Modular GNN-RNN decoder of Lange, Fjeldsa, Jonasson Johansson, Granath (arXiv:2610.03869), code from
github.com/LangeMoritz/modular-gnn-rnn-decoder at commit 458210a (unmodified; imported from --pkg).
d=3 patch d3_at_q5_5, Z basis, r in {10, 30, 50, 70}; training shots are simulated with Stim from
sample_04's RL-prior DEM (dev). One model for all four durations (their scheme: every optimizer step
averages the loss over one batch per duration).

Part 1  throughput on the L4: GPU-only training steps (pre-built batches) per duration and joint, at
        several batch sizes, TF32 off/on; CPU graph-building speed per worker.
Part 2  training for a fixed wall-clock budget with an on-the-fly multi-process data pipeline; learning
        curve on a fixed simulated validation set.
Part 3  final LER: (a) simulated test shots, GNN vs PyMatching correlated matching with the generating
        DEM; (b) the real dev runs of sample_04 (same patch, Z, r 10-70, all 50,000 shots), GNN vs the
        C3 dev-cache arms on the same shots (PyMatching RL(04) fresh, SI, CF, Google).

Environment (not the v3 venv): python 3.11, torch==2.7.0+cu126, torch_geometric==2.6.1, stim==1.15.0,
pymatching==2.4.0, numpy==2.2.6 (see v3/requirements_c4.txt).

  ENV/bin/python -I scripts/c4_pilot.py --pkg PATH_TO_REPO [--train-minutes 45]  ->  results/c4/pilot/
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path.home() / "data/google_qec/72q/google_72Q_surface_code_d3_d5_set1"
CACHE_DEV = Path.home() / "data/google_qec/c3_cache/dev"
OUT = Path(__file__).resolve().parents[1] / "results/c4/pilot"
RL = "decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem"
CAL, PATCH, BASIS = "sample_04", "d3_at_q5_5", "Z"
ROUNDS = [10, 30, 50, 70]
SHOTS = 50_000
SEED = 20261211

_W = {}


def _tiling(patch):
    return [] if patch[1] == "3" else [2]          # d=5: 2 x 2 d=3 tiles (their TILING)


def _init_worker(pkg, wid, patch=PATCH):
    sys.path.insert(0, pkg)
    import stim
    from gnnrnn import data as gdata
    for r in ROUNDS:
        rd = ROOT / CAL / patch / BASIS / f"r{r:02d}"
        ideal = stim.Circuit.from_file(str(rd / "circuit_ideal.stim"))
        lay = gdata.Layout(gdata._google_coords(ideal.detector_error_model()), _tiling(patch), int(patch[1]))
        src = gdata.Simulated([stim.DetectorErrorModel.from_file(str(rd / RL))], lay, seed=SEED + 1000 * wid + r)
        _W[r] = (lay, src)


def _worker_start(args):
    pkg, wid, patch = args
    if not _W:
        _init_worker(pkg, wid, patch)
    return wid


def _make_batch(args):
    r, B = args
    lay, src = _W[r]
    events, labels = src.sample(B)
    return r, lay.graphs(events), labels, lay.n_windows


class Pipeline:
    """Multi-process batch producer; keeps `depth` batches in flight per duration."""

    def __init__(self, pkg, workers, patch=PATCH):
        import multiprocessing as mp
        self.ex = ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"))
        list(self.ex.map(_worker_start, [(pkg, w, patch) for w in range(workers)] * 4))  # warm every process
        self.pending = {}

    def get(self, r, B, depth=3):
        q = self.pending.setdefault((r, B), [])
        while len(q) < depth:
            q.append(self.ex.submit(_make_batch, (r, B)))
        return q.pop(0).result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--train-minutes", type=float, default=45)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--patch", default=PATCH)
    ap.add_argument("--throughput-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(a.pkg, a.workers, a.patch)          # fork before CUDA is initialised
    sys.path.insert(0, a.pkg)
    import pymatching
    import stim
    import torch
    import torch.nn.functional as F
    from gnnrnn import data as gdata
    from gnnrnn.model import Decoder
    from gnnrnn.train import nn_decoder
    dev = torch.device("cuda")
    out = dict(pkg_commit="458210ac74ed0047760b8789c169e6b9eff732b8", torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0), workers=a.workers, calibration=CAL, patch=a.patch, basis=BASIS)
    log = open(OUT / "pilot.log", "a")

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    # ---------------- Part 1: throughput
    def gpu_steps(model, opt, batches, n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in range(n):
            opt.zero_grad()
            for graphs, labels, nw in batches[k % len(batches)]:
                logits = model(graphs, len(labels), nw)
                loss = F.binary_cross_entropy_with_logits(logits, labels) / len(batches[0])
                loss.backward()
            opt.step()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n

    def to_dev(b):
        r, graphs, labels, nw = b
        return [g.to(dev) for g in graphs], torch.from_numpy(labels).to(dev), nw

    thr = dict(per_duration={}, joint={}, cpu_build={})
    for r in ROUNDS:                                   # CPU: one worker's batch-building time
        t0 = time.perf_counter()
        for _ in range(3):
            _init_worker(a.pkg, 99, a.patch) if not _W else None
            _make_batch((r, 2048))
        thr["cpu_build"][r] = 3 * 2048 / (time.perf_counter() - t0)
    say("cpu graphs/s per worker", {r: round(v) for r, v in thr["cpu_build"].items()})
    for tf32 in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        for B in (2048, 4096, 8192):
            try:
                model = Decoder(grids=_tiling(a.patch)).to(dev)
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                pre = {r: [to_dev(pipe.get(r, B)) for _ in range(4)] for r in ROUNDS}
                for r in ROUNDS:
                    gpu_steps(model, opt, [[b] for b in pre[r]], 3)
                    s = gpu_steps(model, opt, [[b] for b in pre[r]], 12)
                    thr["per_duration"][f"tf32={tf32}|B={B}|r{r}"] = dict(s_per_step=s, shots_per_s=B / s)
                joint = [[pre[r][k] for r in ROUNDS] for k in range(4)]
                s = gpu_steps(model, opt, joint, 12)
                thr["joint"][f"tf32={tf32}|B={B}"] = dict(s_per_step=s, shots_per_s=4 * B / s,
                                                          max_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
                say("tf32", tf32, "B", B, "joint step %.3f s, %.0f shots/s, mem %.1f GB" %
                    (s, 4 * B / s, torch.cuda.max_memory_allocated() / 1e9),
                    {r: round(thr["per_duration"][f"tf32={tf32}|B={B}|r{r}"]["shots_per_s"]) for r in ROUNDS})
                del model, opt, pre, joint
            except torch.OutOfMemoryError:
                say("OOM at B", B, "tf32", tf32)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    out["throughput"] = thr
    if a.throughput_only:
        (OUT / f"throughput_{a.patch}.json").write_text(json.dumps(out, indent=1, default=float))
        say("wrote", OUT / f"throughput_{a.patch}.json")
        pipe.ex.shutdown(cancel_futures=True)
        return

    # ---------------- validation / test sets (simulated, fixed seeds, including trivial shots)
    layouts, dems = {}, {}
    for r in ROUNDS:
        rd = ROOT / CAL / PATCH / BASIS / f"r{r:02d}"
        ideal = stim.Circuit.from_file(str(rd / "circuit_ideal.stim"))
        layouts[r] = gdata.Layout(gdata._google_coords(ideal.detector_error_model()), [], 3)
        dems[r] = stim.DetectorErrorModel.from_file(str(rd / RL))

    def sim_set(r, n, seed):
        det, obs, _ = dems[r].compile_sampler(seed=seed).sample(n)
        return det, obs

    val = {r: sim_set(r, 20_000, SEED + 7 + r) for r in ROUNDS}
    test = {r: sim_set(r, SHOTS, SEED + 9 + r) for r in ROUNDS}

    def gnn_errors(model, layout, det, obs, chunk=4096):
        dec = nn_decoder(model, layout, dev)
        err = np.zeros(len(det), bool)
        for i in range(0, len(det), chunk):
            err[i:i + chunk] = (dec(det[i:i + chunk]) != obs[i:i + chunk]).any(axis=1)
        return err

    # ---------------- Part 2: training for a wall-clock budget (TF32 on, B = 2048, their lr schedule)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    B, steps_per_epoch, lr = 2048, 256, 1e-3
    torch.manual_seed(SEED)
    model = Decoder().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: max(0.95 ** e, 0.1))
    curve, step, t_start = [], 0, time.time()
    t_wait = 0.0
    budget = a.train_minutes * 60
    while time.time() - t_start < budget:
        model.train()
        for _ in range(steps_per_epoch):
            opt.zero_grad()
            for r in ROUNDS:
                tw = time.perf_counter()
                graphs, labels, nw = to_dev(pipe.get(r, B))
                t_wait += time.perf_counter() - tw
                logits = model(graphs, len(labels), nw)
                loss = F.binary_cross_entropy_with_logits(logits, labels) / len(ROUNDS)
                loss.backward()
            opt.step()
            step += 1
        sched.step()
        el = time.time() - t_start
        model.eval()
        ler = {r: float(gnn_errors(model, layouts[r], *val[r]).mean()) for r in ROUNDS}
        curve.append(dict(step=step, shots=step * B * len(ROUNDS), seconds=el, data_wait_s=t_wait,
                          lr=opt.param_groups[0]["lr"], val_ler=ler))
        say(f"step {step} shots {step * B * 4:.3g} t {el:.0f}s wait {t_wait:.0f}s",
            " ".join(f"r{r}={v:.4f}" for r, v in ler.items()))
    out["training"] = dict(batch=B, steps=step, shots=step * B * len(ROUNDS), seconds=time.time() - t_start,
                           data_wait_s=t_wait, curve=curve,
                           shots_per_s=step * B * len(ROUNDS) / (time.time() - t_start))
    torch.save(model.state_dict(), OUT / "pilot_model.pt")

    # ---------------- Part 3: final LERs
    model.eval()
    fin = {}
    for r in ROUNDS:
        det, obs = test[r]
        e_gnn = gnn_errors(model, layouts[r], det, obs)
        m = pymatching.Matching.from_detector_error_model(dems[r], enable_correlations=True)
        e_pm = m.decode_batch(det, enable_correlations=True)[:, 0].astype(bool) != obs[:, 0]
        # real dev runs of sample_04 (dev; allowed), against the C3 dev cache on the same shots
        rd = ROOT / CAL / PATCH / BASIS / f"r{r:02d}"
        n_det = dems[r].num_detectors
        rdet = stim.read_shot_data_file(path=str(rd / "detection_events.b8"), format="b8", num_detectors=n_det)
        robs = stim.read_shot_data_file(path=str(rd / "obs_flips_actual.b8"), format="b8", num_detectors=1)
        e_real = gnn_errors(model, layouts[r], rdet, robs)
        z = np.load(CACHE_DEV / f"{CAL}__{PATCH}__{BASIS}__r{r:02d}.npz")
        names = z["names"].tolist()
        bits = {n: np.unpackbits(z["bits"][names.index(n)])[:SHOTS].astype(bool)
                for n in ("RL:sample_04", "SI", "CF:1:0.0", "G_RL")}
        assert int(bits["RL:sample_04"].sum()) == int(z["counts"][names.index("RL:sample_04")])
        b = int(np.sum(e_real & ~bits["RL:sample_04"]))
        c = int(np.sum(~e_real & bits["RL:sample_04"]))
        fin[r] = dict(sim=dict(gnn=float(e_gnn.mean()), pymatching_corr_true_dem=float(e_pm.mean())),
                      real=dict(gnn=float(e_real.mean()), **{k: float(v.mean()) for k, v in bits.items()},
                                gnn_wrong_pm_right=b, gnn_right_pm_wrong=c))
        say(f"r{r} sim: gnn {e_gnn.mean():.4f} pm {e_pm.mean():.4f} | real: gnn {e_real.mean():.4f}",
            " ".join(f"{k} {v.mean():.4f}" for k, v in bits.items()))
    out["final"] = fin
    (OUT / "pilot.json").write_text(json.dumps(out, indent=1, default=float))
    say("wrote", OUT / "pilot.json")
    pipe.ex.shutdown(cancel_futures=True)


if __name__ == "__main__":
    main()
