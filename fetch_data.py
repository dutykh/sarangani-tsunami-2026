#!/usr/bin/env python3
# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public
# License, version 2.1; see LICENSE.
"""Fetch the heavy files of the repository from its Zenodo record and check them.

The depth grids of the tsunami model, the seabed displacements of the source models, the responses of
the unit sources, the seismograms and the Green's functions are too large for the git repository. The
Zenodo record of the repository keeps them, one zip archive per folder (model-heavy.zip,
sources-heavy.zip and so on), and this script puts every file back at its place in the repository:

    python3 fetch_data.py                   every archive
    python3 fetch_data.py model seismic     the heavy files of these folders only
    python3 fetch_data.py --from DIR        archives already downloaded into DIR, without the network
    python3 fetch_data.py --check           check the heavy files present, download nothing

Every archive is checked against the checksum that Zenodo publishes, and every file it holds against
heavy-files.sha256 once unpacked. The script needs nothing beyond the standard library of Python 3.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "heavy-files.sha256"
ZENODO_API = "https://zenodo.org/api/records/{record}"
ZENODO_RECORD = "25392989"  # doi:10.5281/zenodo.25392989, version 1.1.0
CHUNK = 8 * 1024 * 1024
ATTEMPTS = 12


def manifest():
    """The heavy files listed in heavy-files.sha256, as a dictionary from path to SHA-256."""
    files = {}
    for line in MANIFEST.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            digest, path = line.split(maxsplit=1)
            files[path.lstrip("*")] = digest
    return files


def digest(path, kind="sha256"):
    h = hashlib.new(kind)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def folder_of(path):
    return path.split("/", 1)[0]


def record_files():
    """The archives of the Zenodo record: name, size, checksum and address of each."""
    with urllib.request.urlopen(ZENODO_API.format(record=ZENODO_RECORD), timeout=60) as reply:
        record = json.load(reply)
    files = {}
    for entry in record["files"]:
        name = entry["key"]
        files[name] = {
            "size": int(entry["size"]),
            "checksum": entry["checksum"],
            "url": entry["links"].get("content") or entry["links"]["self"],
        }
    return files


def download(url, size, target):
    """Download url into target, resuming after an interruption; every failure is retried."""
    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, ATTEMPTS + 1):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=120) as reply, open(part, "ab" if have else "wb") as out:
                if have and reply.status != 206:
                    out.truncate(0)
                for block in iter(lambda: reply.read(CHUNK), b""):
                    out.write(block)
                    print(f"\r  {target.name}: {out.tell() / 1e6:8.1f} of {size / 1e6:.1f} MB", end="", flush=True)
        except Exception as error:  # an interrupted transfer of any kind is resumed
            print(f"\n  {target.name}: transfer interrupted ({error}), attempt {attempt} of {ATTEMPTS}")
            time.sleep(min(60, 5 * attempt))
    print()
    if not part.exists() or part.stat().st_size != size:
        raise SystemExit(f"{target.name}: incomplete after {ATTEMPTS} attempts; run the script again to resume")
    part.replace(target)


def unpack(archive, wanted):
    """Unpack the heavy files of an archive at their places in the repository and check each one."""
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            name = member.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise SystemExit(f"{archive.name}: refused member {name}")
            if name not in wanted:
                continue
            target = ROOT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                for block in iter(lambda: src.read(CHUNK), b""):
                    dst.write(block)
            if digest(target) != wanted[name]:
                raise SystemExit(f"{name}: its SHA-256 differs from heavy-files.sha256")
            print(f"  {name}")


def check(files):
    missing, wrong = [], []
    for path, expected in sorted(files.items()):
        target = ROOT / path
        if not target.exists():
            missing.append(path)
        elif digest(target) != expected:
            wrong.append(path)
    print(f"{len(files) - len(missing) - len(wrong)} heavy files present and correct, "
          f"{len(missing)} missing, {len(wrong)} different from heavy-files.sha256")
    for path in wrong:
        print(f"  different: {path}")
    return not wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", nargs="*", help="top folders whose heavy files are wanted (default: all)")
    parser.add_argument("--from", dest="source", type=Path, help="folder holding the archives already downloaded")
    parser.add_argument("--check", action="store_true", help="only check the heavy files present")
    args = parser.parse_args()

    files = manifest()
    folders = sorted({folder_of(path) for path in files})
    chosen = args.folders or folders
    unknown = sorted(set(chosen) - set(folders))
    if unknown:
        raise SystemExit(f"no heavy files in {', '.join(unknown)}; the folders with heavy files are {', '.join(folders)}")
    files = {path: sha for path, sha in files.items() if folder_of(path) in chosen}
    if args.check:
        sys.exit(0 if check(files) else 1)

    archives = {folder: f"{folder}-heavy.zip" for folder in chosen}
    if args.source:
        for folder, name in archives.items():
            print(f"{name} (from {args.source})")
            unpack(args.source / name, {p: s for p, s in files.items() if folder_of(p) == folder})
    else:
        remote = record_files()
        store = ROOT / ".downloads"
        store.mkdir(exist_ok=True)
        for folder, name in archives.items():
            entry = remote[name]
            target = store / name
            if not (target.exists() and target.stat().st_size == entry["size"]):
                print(f"{name}: downloading {entry['size'] / 1e6:.1f} MB from Zenodo")
                download(entry["url"], entry["size"], target)
            kind, value = entry["checksum"].split(":", 1)
            if digest(target, kind) != value:
                target.unlink()
                raise SystemExit(f"{name}: its checksum differs from the one Zenodo publishes; run again")
            print(f"{name}: unpacking")
            unpack(target, {p: s for p, s in files.items() if folder_of(p) == folder})
    sys.exit(0 if check(files) else 1)


if __name__ == "__main__":
    main()
