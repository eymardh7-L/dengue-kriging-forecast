"""Download the municipal panel and the saved runs from Zenodo and unpack them into the data folder.

The data folder is DENGUE_BASE if that variable is set, and the repository root otherwise. After unpacking, every
file is checked against MANIFEST.csv (size and SHA-256).

Usage:
  python scripts/download_data.py --record ZENODO_RECORD_ID   # download from Zenodo
  python scripts/download_data.py --from-dir FOLDER           # unpack zips already downloaded to FOLDER
"""
import argparse
import csv
import hashlib
import os
import sys
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BASE = os.environ.get("DENGUE_BASE") or ROOT
ARCHIVES = ["dengue_panel.zip", "dengue_resultados.zip"]
# Fill in once the deposit is published (see DATA.md).
ZENODO_RECORD = None


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(record, folder):
    import requests
    meta = requests.get(f"https://zenodo.org/api/records/{record}", timeout=60)
    meta.raise_for_status()
    files = {f["key"]: f for f in meta.json()["files"]}
    for name in ARCHIVES + ["MANIFEST.csv"]:
        f = files[name]
        target = os.path.join(folder, name)
        algorithm, expected = f["checksum"].split(":", 1)
        if os.path.exists(target) and digest(target, algorithm) == expected:
            print(f"{name}: already downloaded")
            continue
        print(f"{name}: downloading {f['size'] / 1e6:.0f} MB")
        with requests.get(f["links"]["self"], stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(target, "wb") as out:
                for chunk in r.iter_content(1 << 20):
                    out.write(chunk)
        if digest(target, algorithm) != expected:
            sys.exit(f"{name}: checksum mismatch; delete it and try again")


def unpack_and_check(folder):
    for name in ARCHIVES:
        with zipfile.ZipFile(os.path.join(folder, name)) as z:
            z.extractall(BASE)
        print(f"{name}: unpacked into {BASE}")
    manifest = os.path.join(folder, "MANIFEST.csv")
    if not os.path.exists(manifest):
        print("MANIFEST.csv not found; files were not checked")
        return
    bad = 0
    with open(manifest, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            path = os.path.join(BASE, row["ruta"])
            if not os.path.exists(path) or os.path.getsize(path) != int(row["bytes"]) \
                    or digest(path, "sha256") != row["sha256"]:
                print("  does not match the manifest:", row["ruta"])
                bad += 1
    print("all files match the manifest" if bad == 0 else f"{bad} files do not match the manifest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", default=ZENODO_RECORD, help="Zenodo record id of the data deposit")
    parser.add_argument("--from-dir", help="folder with dengue_panel.zip, dengue_resultados.zip and MANIFEST.csv")
    args = parser.parse_args()
    if args.from_dir:
        folder = args.from_dir
    elif args.record:
        folder = os.path.join(ROOT, "data_download")
        os.makedirs(folder, exist_ok=True)
        download(args.record, folder)
    else:
        sys.exit("Give --record (the Zenodo record id in DATA.md) or --from-dir.")
    unpack_and_check(folder)
