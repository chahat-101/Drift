"""Structure checks on the extracted 72Q set1 C2 subset (no rate statistics).

Checks, over all samples found under ROOT:
  1. inventory: same (patch, basis, rounds) runs in every sample; metadata.json matches its dir
  2. circuit identity: circuit_ideal.stim byte-identical across samples for each configuration
  3. detection events vs circuit: file holds exactly shots x ceil(n_det/8) bytes for the run's own
     circuit, and every circuit passes C1's interior-layer (ancilla, round) mapping assertions
  4. sweep bits: contiguous blocks, lengths, complement pairing (same code as the 105Q check)
  5. m2d recompute: only if measurements.b8 is present (it is not in the C2 subset)

  .venv/bin/python -I scripts/c2_structure.py ~/data/google_qec/72q/google_72Q_surface_code_d3_d5_set1
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import stim

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
from c1_analysis import interior_index                    # frozen C1 mapping (pure function)
from google_qec import read_b8, sweep_blocks

FILES = ("circuit_ideal.stim", "circuit_noisy_si1000.stim", "detection_events.b8",
         "sweep_bits.b8", "metadata.json")


def main(root):
    root = Path(root)
    runs = sorted(p.parent for p in root.glob("sample_*/*/*/r*/metadata.json"))
    by_sample = defaultdict(set)
    for rd in runs:
        s, patch, basis, r = rd.relative_to(root).parts
        by_sample[s].add((patch, basis, int(r[1:])))

    # 1. inventory
    samples = sorted(by_sample)
    ref = by_sample[samples[0]]
    print(f"1. samples: {len(samples)} ({samples[0]} .. {samples[-1]}); runs: {len(runs)}")
    print(f"   runs per sample: {dict(Counter(len(v) for v in by_sample.values()))}; "
          f"identical run set in every sample: {all(v == ref for v in by_sample.values())}")
    print(f"   patches: {sorted({k[0] for k in ref})}; bases: {sorted({k[1] for k in ref})}; "
          f"rounds: {sorted({k[2] for k in ref})}")
    missing = [(str(rd.relative_to(root)), f) for rd in runs for f in FILES if not (rd / f).exists()]
    print(f"   runs missing any of {FILES}: {len(missing)} {missing[:3]}")
    present_extra = Counter(f.name for rd in runs for f in rd.iterdir() if f.name not in FILES)
    print(f"   other files present in run dirs: {dict(present_extra) or 'none'}")
    bad_meta = []
    for rd in runs:
        s, patch, basis, r = rd.relative_to(root).parts
        m = json.loads((rd / "metadata.json").read_text())
        if (m["basis"], m["rounds"], m["distance"], m["shots"]) != (basis, int(r[1:]), int(patch[1]), 50000):
            bad_meta.append((str(rd.relative_to(root)), m["basis"], m["rounds"], m["shots"]))
    print(f"   metadata.json mismatching dir or shots != 50000: {len(bad_meta)} {bad_meta[:3]}")

    # 2. circuit identity across samples
    hashes = defaultdict(set)
    for rd in runs:
        s, patch, basis, r = rd.relative_to(root).parts
        hashes[(patch, basis, r)].add(hashlib.sha256((rd / "circuit_ideal.stim").read_bytes()).hexdigest())
    multi = [k for k, v in hashes.items() if len(v) > 1]
    print(f"2. configurations: {len(hashes)}; circuit_ideal.stim differs across samples in {len(multi)} "
          f"{multi[:3]}")

    # 3 + 4. per run: events size vs circuit, interior mapping, sweep blocks
    size_bad, map_bad, n_int_bad = [], [], []
    sweep_stats = Counter()
    seqs = {}
    circ_cache = {}
    for rd in runs:
        s, patch, basis, r = rd.relative_to(root).parts
        key = (patch, basis, r)
        if key not in circ_cache:
            c = stim.Circuit.from_file(str(rd / "circuit_ideal.stim"))
            meta = json.loads((rd / "metadata.json").read_text())
            try:
                idx, anc = interior_index(c, meta)
                n_int = idx.shape[0]
            except AssertionError as e:
                map_bad.append((str(rd.relative_to(root)), str(e)[:80]))
                n_int = None
            circ_cache[key] = (c.num_detectors, c.num_sweep_bits, n_int)
        n_det, n_sw, n_int = circ_cache[key]
        if n_int is not None and n_int != int(r[1:]) - 1:
            n_int_bad.append(str(rd.relative_to(root)))
        if (rd / "detection_events.b8").stat().st_size != 50000 * ((n_det + 7) // 8):
            size_bad.append(str(rd.relative_to(root)))
        sw = read_b8(rd / "sweep_bits.b8", n_sw)
        blocks = sweep_blocks(sw)
        pats = [np.frombuffer(p, bool) for _, _, p in blocks]
        comp = len(pats) % 2 == 0 and all((pats[i] != pats[i + 1]).all() for i in range(0, len(pats), 2))
        sweep_stats[(len(blocks), tuple(sorted({n for _, n, _ in blocks})),
                     len({p.tobytes() for p in pats}), comp)] += 1
        seqs[str(rd.relative_to(root))] = tuple(p.tobytes() for p in pats)
    print(f"3. detection_events.b8 size == 50000 * ceil(n_det/8) of own circuit: "
          f"{len(runs) - len(size_bad)}/{len(runs)} {size_bad[:3]}")
    print(f"   C1 interior-layer mapping passes (each interior layer has every ancilla once): "
          f"{len(circ_cache) - len(map_bad)}/{len(circ_cache)} configurations {map_bad[:2]}")
    print(f"   interior layers == rounds - 1: {len(runs) - len(n_int_bad)}/{len(runs)} {n_int_bad[:3]}")
    print("4. sweep blocks (n_blocks, block_lengths, distinct_patterns, complement_pairs): n_runs")
    for k, v in sweep_stats.most_common():
        print(f"   {k}: {v}")
    print(f"   distinct block sequences: {len(set(seqs.values()))} / {len(seqs)}")

    # 5. m2d, only where measurements exist
    with_meas = [rd for rd in runs if (rd / "measurements.b8").exists()]
    print(f"5. runs with measurements.b8: {len(with_meas)}")
    for rd in with_meas:
        c = stim.Circuit.from_file(str(rd / "circuit_ideal.stim"))
        meas = read_b8(rd / "measurements.b8", c.num_measurements)
        sw = read_b8(rd / "sweep_bits.b8", c.num_sweep_bits)
        det = c.compile_m2d_converter().convert(measurements=meas, sweep_bits=sw,
                                                separate_observables=True)[0]
        print(f"   m2d {rd.relative_to(root)}: det match "
              f"{np.array_equal(det, read_b8(rd / 'detection_events.b8', c.num_detectors))}")


if __name__ == "__main__":
    main(sys.argv[1])
