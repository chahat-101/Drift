"""C4 feasibility: CPU timing of GNN training steps on 72Q-shaped graphs (dev DEM, simulated shots only).

Not part of the v3 environment: needs torch + torch_geometric + torch_cluster. Environment used:
  uv venv --python 3.11 ENV
  uv pip install --python ENV/bin/python torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python ENV/bin/python torch_geometric==2.5.3 stim==1.15.0 numpy==2.0.2 pyyaml wandb==0.22.2
  uv pip install --python ENV/bin/python torch_cluster -f https://data.pyg.org/whl/torch-2.4.0+cpu.html

A. The PRR 2025 GNN (Lange et al., github.com/LangeMoritz/GNN_decoder, src/gnn_models.py GNN_7: 7 GraphConv
   layers 32-128-256-512-512-256-256, mean pool, MLP 256-128-64-1; kNN graph k=10, edge weight 1/dist^2),
   re-stated here with one extra node feature (the fingerprint), on Google's detector coordinates.
B. Optional (--modular PKG): the modular GNN-RNN of Lange et al. 2026 (github.com/LangeMoritz/modular-gnn-rnn-decoder),
   its own Layout / Simulated classes on the same patch, Z basis.
Shots are simulated from sample_04's RL-prior DEM (dev). No real outcome is read.

  ENV/bin/python -I scripts/c4_gnn_bench.py [--modular PATH_TO_PKG]  ->  results/c4/gnn_bench_cpu.json
  GPU (C4 env + torch_cluster for torch 2.7.0+cu126; TF32 on):
  ENV/bin/python -I scripts/c4_gnn_bench.py --device cuda --batch 2048  ->  results/c4/gnn_bench_cuda_B2048.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import stim
import torch
from torch import nn
from torch_geometric.nn import GraphConv, global_mean_pool, knn_graph

ROOT = Path.home() / "data/google_qec/72q/google_72Q_surface_code_d3_d5_set1"
OUT = Path(__file__).resolve().parents[1] / "results/c4"
RL = "decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem"
CAL = "sample_04"


class GNN7(nn.Module):
    def __init__(self, n_in=6, gcn=(32, 128, 256, 512, 512, 256, 256), mlp=(256, 128, 64)):
        super().__init__()
        ch = (n_in,) + gcn
        self.convs = nn.ModuleList(GraphConv(a, b) for a, b in zip(ch[:-1], ch[1:]))
        ch = gcn[-1:] + mlp
        self.dense = nn.ModuleList(nn.Linear(a, b) for a, b in zip(ch[:-1], ch[1:]))
        self.out = nn.Linear(mlp[-1], 1)

    def forward(self, x, ei, batch, ew):
        for c in self.convs:
            x = torch.relu(c(x, ei, ew))
        x = global_mean_pool(x, batch)
        for d in self.dense:
            x = torch.relu(d(x))
        return self.out(x)


def coords_types(dem, basis):
    """Node coordinates (x, y, t) per detector and stabilizer type (1 = type measured in the first layer)."""
    co = dem.get_detector_coordinates()
    xyt, first_xy = [], set()
    for c in co.values():
        if len(c) == 3 and c[2] == 0:
            first_xy.add((c[0], c[1]))
    for c in co.values():
        xyt.append(c[:3] if len(c) in (3, 6) else [c[-3], c[-2], c[-1] + 1])
    xyt = np.array(xyt, np.float32)
    typ = np.array([(x, y) in first_xy for x, y, _ in xyt], np.float32)
    return xyt, typ


def graphs(det, xyt, typ, fp, device="cpu"):
    shot, idx = np.nonzero(det)
    x = np.column_stack([typ[idx], 1 - typ[idx], xyt[idx], fp[idx]]).astype(np.float32)
    x = torch.from_numpy(x).to(device)
    batch = torch.from_numpy(shot).to(device)
    pos = x[:, 2:5]
    ei = knn_graph(pos, 10, batch=batch)
    ew = 1 / ((pos[ei[0]] - pos[ei[1]]) ** 2).sum(1)
    return x, ei, batch, ew


def bench_prr(patch, basis, r, B=2048, steps=4, device="cpu"):
    rd = ROOT / CAL / patch / basis / f"r{r:02d}"
    dem = stim.DetectorErrorModel.from_file(str(rd / RL))
    xyt, typ = coords_types(dem, basis)
    sampler = dem.compile_sampler(seed=1)
    fp_det, _, _ = sampler.sample(2000)
    fp = fp_det.mean(0).astype(np.float32)                      # unpooled fingerprint, for timing only
    model = GNN7().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    t_build, t_step, nodes = [], [], []
    for k in range(steps + 2):
        det, obs, _ = sampler.sample(B)
        keep = det.any(1)
        det, y = det[keep], torch.from_numpy(obs[keep].astype(np.float32)).to(device)
        sync()
        t0 = time.perf_counter()
        x, ei, batch, ew = graphs(det, xyt, typ, fp, device)
        sync()
        t1 = time.perf_counter()
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x, ei, batch, ew), y)
        loss.backward()
        opt.step()
        sync()
        t2 = time.perf_counter()
        if k >= 2:
            t_build.append(t1 - t0)
            t_step.append(t2 - t1)
            nodes.append(x.shape[0] / len(y))
    g_s = B / np.median(t_step)
    return dict(graphs_per_s_step=float(g_s), graphs_per_s_build=float(B / np.median(t_build)),
                nodes_per_graph=float(np.mean(nodes)), nodes_per_s=float(g_s * np.mean(nodes)))


def bench_modular(pkg, patch, r, B=512, steps=3):
    sys.path.insert(0, str(pkg))
    from gnnrnn import data as gdata  # noqa: E402
    from gnnrnn.model import Decoder  # noqa: E402
    rd = ROOT / CAL / patch / "Z" / f"r{r:02d}"
    ideal = stim.Circuit.from_file(str(rd / "circuit_ideal.stim"))
    d = int(patch[1])
    tiling = [] if d == 3 else [2]
    lay = gdata.Layout(gdata._google_coords(ideal.detector_error_model()), tiling, d)
    src = gdata.Simulated([stim.DetectorErrorModel.from_file(str(rd / RL))], lay, seed=1)
    model = Decoder(grids=tiling)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t_build, t_step = [], []
    for k in range(steps + 1):
        events, labels = src.sample(B)
        t0 = time.perf_counter()
        g = lay.graphs(events)
        t1 = time.perf_counter()
        opt.zero_grad()
        logits = model(g, len(labels), lay.n_windows)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(labels))
        loss.backward()
        opt.step()
        t2 = time.perf_counter()
        if k >= 1:
            t_build.append(t1 - t0)
            t_step.append(t2 - t1)
    return dict(graphs_per_s_step=float(B / np.median(t_step)), graphs_per_s_build=float(B / np.median(t_build)),
                n_windows=int(lay.n_windows), n_tiles=len(lay.tiles))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modular", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=2048)
    a = ap.parse_args()
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    out = dict(torch=torch.__version__, threads=torch.get_num_threads(), prr={}, modular={})
    for patch in ("d3_at_q5_5", "d5_at_q5_5"):
        for r in (10, 30, 50, 70):
            out["prr"][f"{patch}|Z|r{r}"] = res = bench_prr(patch, "Z", r, B=a.batch, steps=8 if a.device == "cuda" else 4,
                                                            device=a.device)
            print("PRR", patch, r, {k: round(v, 1) for k, v in res.items()}, flush=True)
            if a.modular:
                out["modular"][f"{patch}|Z|r{r}"] = res = bench_modular(a.modular, patch, r)
                print("MOD", patch, r, res, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name = "gnn_bench_cpu.json" if a.device == "cpu" else f"gnn_bench_{a.device}_B{a.batch}.json"
    (OUT / name).write_text(json.dumps(out, indent=1))
    print("wrote", OUT / name)


if __name__ == "__main__":
    main()
