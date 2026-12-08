"""Summarise the 105Q zip from its listing + extracted metadata.json (no data download needed).

Inputs: notes/zenodo_meta/<zip_stem>/listing.tsv and files/**/metadata.json written by
zenodo_meta.py. Prints experiment counts per (distance, basis, rounds), shots per run,
2,000-shot windows per run, bytes/shot of the shot files, and zip entry timestamps.
No detector statistics.

  .venv/bin/python -I scripts/summarize_105q.py notes/zenodo_meta/google_105Q_surface_code_d3_d5_d7
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

W = 2000
SHOT_FILES = ("detection_events.b8", "measurements.b8", "sweep_bits.b8", "obs_flips_actual.b8")


def main(root):
    root = Path(root)
    listing = {}
    for line in (root / "listing.tsv").read_text().splitlines()[1:]:
        path, size, _, dt = line.split("\t")
        listing[path] = (int(size), dt)

    exps = []
    for mj in sorted((root / "files").rglob("metadata.json")):
        rel = mj.relative_to(root / "files").parent.as_posix()  # <zip>/<patch>/<basis>/<rNN>
        _, patch, basis_dir, rdir = rel.split("/")
        m = json.loads(mj.read_text())
        assert m["basis"] == basis_dir and m["rounds"] == int(rdir[1:]), rel
        sizes = {f: listing[f"{rel}/{f}"][0] for f in SHOT_FILES}
        dts = {f: listing[f"{rel}/{f}"][1] for f in SHOT_FILES}
        exps.append(dict(rel=rel, patch=patch, d=m["distance"], basis=m["basis"],
                         rounds=m["rounds"], shots=m["shots"], sizes=sizes, dts=dts))
    print(f"experiments (metadata.json): {len(exps)}")
    print(f"metadata keys: {sorted(json.loads(next((root / 'files').rglob('metadata.json')).read_text()))}")

    for d in sorted({e["d"] for e in exps}):
        es = [e for e in exps if e["d"] == d]
        shots = Counter(e["shots"] for e in es)
        patches = sorted({e["patch"] for e in es})
        rounds = sorted({e["rounds"] for e in es})
        per_key = Counter((e["patch"], e["basis"], e["rounds"]) for e in es)
        per_dbr = Counter((e["basis"], e["rounds"]) for e in es)
        print(f"\n== d={d}: {len(es)} runs, {len(patches)} patches {patches}")
        print(f"   rounds: {rounds}")
        print(f"   shots per run: {dict(shots)} -> 2000-shot windows per run: "
              f"{sorted({s // W for s in shots})} (remainder {sorted({s % W for s in shots})})")
        print(f"   runs per (patch, basis, rounds): {dict(Counter(per_key.values()))}")
        print(f"   runs per (basis, rounds) pooled over patches: {sorted(set(per_dbr.values()))}")
        print(f"   total shots: {sum(e['shots'] for e in es)}")

    print("\nbytes per shot (size / shots), must be integer for b8:")
    bad = 0
    for f in SHOT_FILES:
        vals = Counter()
        for e in exps:
            q, r = divmod(e["sizes"][f], e["shots"])
            bad += r != 0
            vals[(e["d"], q)] += 1
        print(f"  {f}: {dict(sorted(vals.items())[:12])}{' ...' if len(vals) > 12 else ''}")
    print(f"  non-integer: {bad}")

    print("\nzip entry date_time of raw shot files (detection_events.b8):")
    dts = sorted(e["dts"]["detection_events.b8"] for e in exps)
    print(f"  min {dts[0]}  max {dts[-1]}  distinct {len(set(dts))}")
    by_day = defaultdict(int)
    for t in dts:
        by_day[t[:13]] += 1
    print(f"  per hour: {dict(sorted(by_day.items()))}")
    same = sum(len(set(e["dts"].values())) == 1 for e in exps)
    print(f"  runs whose 4 shot files share one timestamp: {same}/{len(exps)}")


if __name__ == "__main__":
    main(sys.argv[1])
