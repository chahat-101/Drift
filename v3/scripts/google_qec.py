"""Load one experiment of the Google QEC Zenodo data (record 13273331) and report its layout.

File names follow the 105Q zip README (google_105Q_surface_code_d3_d5_d7/README/README.md):
each run dir <patch>/<basis>/r<rounds>/ holds circuit_ideal.stim, circuit_noisy_si1000.stim,
measurements.b8, sweep_bits.b8, detection_events.b8, obs_flips_actual.b8, metadata.json and
decoding_results/<pathway>/{error_model.dem, obs_flips_predicted.b8}. All .b8 files are
stim b8 (byte-aligned rows, little-endian bits); widths come from circuit_ideal.stim.
Tested only on synthetic data (Zenodo unreachable from the VM).

  load_run(run_dir) -> dict(det [shots, n_det] bool, obs [shots, 1] bool,
                            sweep [shots, n_sweep] bool, meta dict, circuit stim.Circuit)

CLI (inspection only, no drift statistics):
  .venv/bin/python -I scripts/google_qec.py ~/data/google_qec/<...>/d5_at_q6_5/Z/r13
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import stim

TIME_WORDS = re.compile(r"(time|date|stamp|epoch|run|batch|seed|order|shot_index|sweep)", re.I)


def read_b8(path, width):
    return stim.read_shot_data_file(path=str(path), format="b8", num_detectors=width)


def load_run(run_dir):
    """Load one run. Row i is the same shot in every array; row order = file order."""
    run_dir = Path(run_dir)
    c = stim.Circuit.from_file(str(run_dir / "circuit_ideal.stim"))
    meta = json.loads((run_dir / "metadata.json").read_text())
    det = read_b8(run_dir / "detection_events.b8", c.num_detectors)
    obs = read_b8(run_dir / "obs_flips_actual.b8", c.num_observables)
    sweep = read_b8(run_dir / "sweep_bits.b8", c.num_sweep_bits) if c.num_sweep_bits else None
    for name, a in (("det", det), ("obs", obs), ("sweep", sweep)):
        if a is not None and a.shape[0] != meta["shots"]:
            raise ValueError(f"{run_dir}: {name} has {a.shape[0]} rows, metadata says {meta['shots']}")
    return dict(det=det, obs=obs, sweep=sweep, meta=meta, circuit=c)


def shot_rows(path):
    """(rows, row_width_desc) for a .b8/.01 file; .b8 width is bytes/row given `rows`."""
    if path.suffix == ".01":
        with open(path) as f:
            lines = f.read().splitlines()
        return len(lines), f"{len(lines[0]) if lines else 0} bits"
    return None, f"{path.stat().st_size} bytes"


def sweep_blocks(sw):
    """Contiguous runs of identical sweep rows: list of (start, length, pattern bytes)."""
    change = (sw[1:] != sw[:-1]).any(axis=1).nonzero()[0] + 1
    starts = [0, *change.tolist()]
    ends = [*change.tolist(), len(sw)]
    return [(s, e - s, sw[s].tobytes()) for s, e in zip(starts, ends)]


def report_sweep(sw):
    """Print block structure of the per-shot init patterns, in file order."""
    blocks = sweep_blocks(sw)
    pats = list(dict.fromkeys(b[2] for b in blocks))  # labels by first appearance
    as_bits = {p: "".join("1" if x else "0" for x in np.frombuffer(p, bool)) for p in pats}
    comp = {p: next((q for q in pats if all(a != b for a, b in zip(as_bits[p], as_bits[q]))), None)
            for p in pats}
    print(f"sweep bits: {sw.shape[1]} bits/shot, {len(pats)} distinct patterns, {len(blocks)} contiguous blocks")
    print(f"  block lengths: {sorted(set(b[1] for b in blocks))}, starts: {[b[0] for b in blocks][:20]}")
    for s, n, p in blocks[:20]:
        k = pats.index(p)
        c = pats.index(comp[p]) if comp[p] is not None else None
        print(f"  rows {s:>6}-{s + n - 1:>6}  P{k} {as_bits[p]}  complement=P{c}")
    if len(blocks) > 20:
        print(f"  ... {len(blocks) - 20} more blocks")


def inspect(exp_dir):
    exp_dir = Path(exp_dir)
    print(f"# {exp_dir}")
    for p in sorted(exp_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(exp_dir)}\t{p.stat().st_size}")
    r = load_run(exp_dir)
    ev, path = r["det"], exp_dir / "detection_events.b8"
    n_shots = ev.shape[0]
    print(f"metadata: { {k: v for k, v in r['meta'].items() if 'coords' not in k} }")
    print(f"detection events: shape={ev.shape} ones_fraction={ev.mean():.4f}")
    print(f"full 2000-shot windows: {n_shots // 2000}")
    if r["sweep"] is not None:
        report_sweep(r["sweep"])

    print("other shot-data files (does row count match shots?):")
    for p in sorted(exp_dir.rglob("*")):
        if p.is_file() and p != path and p.suffix in (".b8", ".01"):
            rows, desc = shot_rows(p)
            if p.suffix == ".b8":
                size = p.stat().st_size
                per = size / n_shots
                print(f"  {p.relative_to(exp_dir)}: {desc} = {per:g} bytes/row if {n_shots} rows")
            else:
                print(f"  {p.relative_to(exp_dir)}: {rows} rows x {desc} (match={rows == n_shots})")

    print("lines mentioning time/date/run/batch/seed/order in text metadata:")
    for p in sorted(exp_dir.rglob("*")):
        if p.is_file() and p.suffix in (".yaml", ".yml", ".json", ".txt", ".md", ".csv") \
                and p.stat().st_size < 5_000_000:
            for k, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                if TIME_WORDS.search(line):
                    print(f"  {p.name}:{k}: {line.strip()[:160]}")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        inspect(d)
