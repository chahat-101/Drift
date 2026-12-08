"""Summarise a 72Q surface-code zip (sample_XX/<patch>/<basis>/rNN layout) from its listing.

Input: listing.tsv from zenodo_meta.py (path, size, compressed, zip entry date_time), plus any
extracted metadata.json under <dir>/files/. Shots per run = size of obs_flips_actual.b8
(1 observable -> 1 byte per shot in b8), cross-checked against metadata.json where extracted.
Prints per-sample structure and zip entry timestamps. No detector statistics.

  .venv/bin/python -I scripts/summarize_72q.py notes/zenodo_meta/google_72Q_surface_code_d3_d5_set1
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

RAW = ("measurements.b8", "detection_events.b8", "sweep_bits.b8", "obs_flips_actual.b8", "metadata.json")


def main(root):
    root = Path(root)
    rows = {}
    for line in (root / "listing.tsv").read_text().splitlines()[1:]:
        path, size, _, dt = line.split("\t")
        rows[path] = (int(size), dt)

    runs = defaultdict(dict)   # (sample, patch, basis, rounds) -> {file: (size, dt)}
    for path, v in rows.items():
        parts = path.split("/")
        if len(parts) == 6 and parts[1].startswith("sample_") and parts[5] in RAW:
            _, sample, patch, basis, rdir, f = parts
            runs[(sample, patch, basis, int(rdir[1:]))][f] = v
    samples = sorted({k[0] for k in runs})
    print(f"runs: {len(runs)} in {len(samples)} samples; incomplete runs: "
          f"{sum(len(v) != len(RAW) for v in runs.values())}")

    meta = {}
    for mj in (root / "files").rglob("metadata.json"):
        p = mj.relative_to(root / "files").parts
        meta[(p[1], p[2], p[3], int(p[4][1:]))] = json.loads(mj.read_text())
    agree = sum(meta[k]["shots"] == runs[k]["obs_flips_actual.b8"][0] for k in meta if k in runs)
    print(f"extracted metadata.json: {len(meta)}; shots == obs_flips_actual.b8 bytes in {agree}/{len(meta)}")
    if meta:
        print(f"metadata keys: {sorted(next(iter(meta.values())))}")

    print("\nsample | patches | bases | rounds | runs | shots/run | raw-file zip date_time min .. max")
    for s in samples:
        ks = [k for k in runs if k[0] == s]
        patches = sorted({k[1] for k in ks})
        bases = sorted({k[2] for k in ks})
        rounds = sorted({k[3] for k in ks})
        shots = Counter(runs[k]["obs_flips_actual.b8"][0] for k in ks)
        dts = sorted(v[1] for k in ks for v in runs[k].values())
        print(f"{s} | {len(patches)} {patches} | {''.join(bases)} | {rounds} | {len(ks)} | "
              f"{dict(shots)} | {dts[0]} .. {dts[-1]}")

    print("\nper-run raw-file date_time: distinct values within a run (1 = all 5 files share one):",
          dict(Counter(len({v[1] for v in f.values()}) for f in runs.values())))
    print("bytes/shot of detection_events.b8 (integer check):",
          sum(f["detection_events.b8"][0] % f["obs_flips_actual.b8"][0] == 0 for f in runs.values()),
          "/", len(runs))
    # directory-entry timestamps (sample dirs) for comparison
    print("\nsample directory entries:")
    for s in samples:
        k = f"{root.name}/{s}/"
        print(f"  {s}: {rows.get(k, ('?', '?'))[1]}")


if __name__ == "__main__":
    main(sys.argv[1])
