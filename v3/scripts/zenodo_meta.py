"""List the surface-code zips of Zenodo record 13273331 and pull out READMEs + small metadata.

Reads each zip's central directory with remotezip (HTTP range requests, no full
download), or reads a local zip if --local DIR is given. For each zip writes, under
OUT/<zip_stem>/:
  listing.tsv      path, uncompressed size, compressed size, zip entry date_time
  files/...        README* at any depth + json/yaml/yml/txt/csv/md/toml/ini < 5 MB
and OUT/record.json (Zenodo API response) when online.

Usage (from ~/drift/v3):
  .venv/bin/python -I scripts/zenodo_meta.py --out notes/zenodo_meta
  .venv/bin/python -I scripts/zenodo_meta.py --out notes/zenodo_meta --local ~/data/google_qec
"""
import argparse
import json
import zipfile
from pathlib import Path, PurePosixPath

import requests

RECORD = "13273331"
API = f"https://zenodo.org/api/records/{RECORD}"
ZIPS = [
    "google_105Q_surface_code_d3_d5_d7.zip",
    "google_72Q_surface_code_d3_d5_set1.zip",
    "google_72Q_surface_code_d3_d5_set2.zip",
]
META_EXT = {".json", ".yaml", ".yml", ".txt", ".csv", ".md", ".toml", ".ini"}
MAX_BYTES = 5 * 1024 * 1024


def wanted(info):
    """README at any depth, or a small text metadata file."""
    if info.is_dir():
        return False
    p = PurePosixPath(info.filename)
    if p.name.upper().startswith("README"):
        return True
    return p.suffix.lower() in META_EXT and info.file_size < MAX_BYTES


def safe_dest(root, name):
    """Map a zip member name to a path inside root (refuses absolute or '..' paths)."""
    parts = [x for x in PurePosixPath(name).parts if x not in ("", ".", "/")]
    if ".." in parts:
        raise ValueError(f"unsafe member path: {name}")
    return root.joinpath(*parts)


def process(zf, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    infos = zf.infolist()
    with open(out_dir / "listing.tsv", "w") as f:
        f.write("path\tsize\tcompressed\tdate_time\n")
        for i in infos:
            dt = "%04d-%02d-%02dT%02d:%02d:%02d" % i.date_time
            f.write(f"{i.filename}\t{i.file_size}\t{i.compress_size}\t{dt}\n")
    picked = [i for i in infos if wanted(i)]
    for i in picked:
        dest = safe_dest(out_dir / "files", i.filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(zf.read(i))
    total = sum(i.file_size for i in infos)
    print(f"  {len(infos)} entries, {total / 1e9:.2f} GB uncompressed, extracted {len(picked)} files")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--local", type=Path, help="directory holding the zips (skip HTTP)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    urls = {}
    if args.local is None:
        r = requests.get(API, headers={"Accept": "application/json"}, timeout=60)
        r.raise_for_status()
        rec = r.json()
        (args.out / "record.json").write_text(json.dumps(rec, indent=1))
        urls = {f["key"]: f["links"]["self"] for f in rec["files"]}

    for name in ZIPS:
        print(name)
        dest = args.out / Path(name).stem
        if args.local is not None:
            if not (args.local / name).exists():
                print("  not present locally, skipped")
                continue
            with zipfile.ZipFile(args.local / name) as zf:
                process(zf, dest)
        else:
            from remotezip import RemoteZip
            with RemoteZip(urls[name]) as zf:
                process(zf, dest)


if __name__ == "__main__":
    main()
