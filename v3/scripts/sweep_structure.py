"""Check shot-order structure of every run in the extracted 105Q dataset (no detector statistics).

Per run: are the sweep (init) patterns in contiguous blocks, how long, is each block followed by
its complement, and do the patterns repeat across runs. With --m2d RUN..., also checks that
stim's m2d on measurements.b8 + sweep_bits.b8 reproduces detection_events.b8 row by row.

  .venv/bin/python -I scripts/sweep_structure.py ~/data/google_qec/google_105Q_surface_code_d3_d5_d7
  .venv/bin/python -I scripts/sweep_structure.py ROOT --m2d d3_at_q6_7/Z/r13 d5_at_q6_5/Z/r13
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import stim

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
from google_qec import load_run, read_b8, sweep_blocks


def run_summary(sw):
    blocks = sweep_blocks(sw)
    lens = tuple(sorted({n for _, n, _ in blocks}))
    pats = [np.frombuffer(p, bool) for _, _, p in blocks]
    comp_pairs = len(pats) % 2 == 0 and all((pats[i] != pats[i + 1]).all() for i in range(0, len(pats), 2))
    return len(blocks), lens, len({p.tobytes() for p in pats}), comp_pairs, tuple(p.tobytes() for p in pats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--m2d", nargs="*", default=[])
    args = ap.parse_args()

    runs = sorted(p.parent for p in args.root.rglob("metadata.json"))
    stats = Counter()
    seqs = {}
    for rd in runs:
        c = stim.Circuit.from_file(str(rd / "circuit_ideal.stim"))
        sw = read_b8(rd / "sweep_bits.b8", c.num_sweep_bits)
        nb, lens, npat, comp, seq = run_summary(sw)
        stats[(nb, lens, npat, comp)] += 1
        if npat != nb:
            order = [seq.index(x) for x in seq]
            print(f"  repeated pattern: {rd.relative_to(args.root)} block->first-occurrence {order}")
        seqs[rd.relative_to(args.root)] = seq
    print(f"runs: {len(runs)}")
    print("(n_blocks, block_lengths, distinct_patterns, each_block_followed_by_complement): n_runs")
    for k, v in stats.most_common():
        print(f"  {k}: {v}")

    by_patch = {}
    for rel, seq in seqs.items():
        by_patch.setdefault(rel.parts[0], set()).add(seq)
    print("distinct block sequences per patch (over its 30 runs):",
          dict(sorted((k, len(v)) for k, v in by_patch.items())))
    print(f"distinct block sequences overall: {len(set(seqs.values()))} / {len(seqs)}")

    for rel in args.m2d:
        rd = args.root / rel
        r = load_run(rd)
        c = r["circuit"]
        meas = read_b8(rd / "measurements.b8", c.num_measurements)
        det, obs = c.compile_m2d_converter().convert(
            measurements=meas, sweep_bits=r["sweep"], separate_observables=True)
        print(f"m2d {rel}: det match {np.array_equal(det, r['det'])}, obs match {np.array_equal(obs, r['obs'])}, "
              f"measurements {meas.shape}")


if __name__ == "__main__":
    main()
