"""Fetch datasets and verify checksums.

    python scripts/download_data.py podcast          # open S3 bucket, no account needed
    python scripts/download_data.py b2t25            # see below

Dryad only serves files to signed-in users, and new accounts cannot download for up to three
weeks. Either set DRYAD_TOKEN (an API token from your Dryad account page) or put the listed
files into data/raw/<dataset>/ and run this script again: it verifies them against the SHA-256
Dryad publishes and unpacks them. A copy from elsewhere passes only if it is byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RAW = Path("data/raw")
# name: (Dryad file id, bytes, sha256), from the Dryad API on 2026-12-16.
DRYAD = {
    "b2t25": {
        "page": "https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85",
        "files": {
            "t15_copyTask_neuralData.zip": (
                4150350, 11051034483,
                "fb828fa7ef937aca405d6912addc876f6747f75a8a1711f6d2052aacf34ec5b5",
            ),
        },
    },
    "b2t24": {
        "page": "https://datadryad.org/dataset/doi:10.5061/dryad.x69p8czpq",
        "files": {
            "competitionData.tar.gz": (
                2547369, 3669638707,
                "5b5c9784d80d5286e69352621366be2e4ff468e043e082e7aa7cbc90d18336b3",
            ),
        },
    },
    "inner_speech": {
        "page": "https://datadryad.org/dataset/doi:10.5061/dryad.gf1vhhn1j",
        "files": {
            "README.md": (
                4203880, 7035,
                "cece9d44f903789194c108b19bceeb203707b103ada0d6bc3502915ab5b688fd",
            ),
            "sentenceData.zip": (
                4203855, 3932159336,
                "a92c1e47f87858c1f17f9175c474eefaf78b2988ec513c8376eb1adfd26945c6",
            ),
        },
    },
}  # fmt: skip
S3 = "https://s3.amazonaws.com/openneuro.org"


def fetch(url: str, dest: Path, headers: dict | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while block := r.read(1 << 22):
            f.write(block)
            done += len(block)
            print(f"\r  {dest.name}: {done / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    part.rename(dest)


def digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def unpack(path: Path) -> None:
    marker = path.with_name(path.name + ".unpacked")
    if marker.exists():
        return
    print(f"  unpacking {path.name}")
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            z.extractall(path.parent)
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path) as t:
            t.extractall(path.parent, filter="data")
    else:
        return
    marker.touch()


def dryad(name: str) -> None:
    spec, token = DRYAD[name], os.environ.get("DRYAD_TOKEN")
    missing = []
    for file, (fid, size, sha) in spec["files"].items():
        dest = RAW / name / file
        if not dest.exists():
            if not token:
                missing.append(f"  {file} ({size / 1e9:.1f} GB)")
                continue
            try:
                fetch(f"https://datadryad.org/api/v2/files/{fid}/download", dest,
                      {"Authorization": f"Bearer {token}"})  # fmt: skip
            except urllib.error.HTTPError as e:
                sys.exit(f"Dryad refused {file}: HTTP {e.code}. Check DRYAD_TOKEN.")
        print(f"  checking {file}")
        if dest.stat().st_size != size or digest(dest, "sha256") != sha:
            sys.exit(f"{dest} does not match the published checksum. Delete it and retry.")
        unpack(dest)
    if missing:
        sys.exit(
            "\n".join([f"Dryad needs a sign-in. From {spec['page']} download:", *missing,
                       f"into {RAW / name}/ and rerun, or set DRYAD_TOKEN."])
        )  # fmt: skip


def podcast() -> None:
    root, listing = RAW / "podcast", []
    prefixes = ["ds005574/stimuli/podcast_transcript.csv"] + [
        f"ds005574/derivatives/ecogprep/sub-{i:02d}/ieeg/" for i in range(1, 10)
    ]
    for p in prefixes:
        xml = urllib.request.urlopen(f"{S3}?list-type=2&prefix={p}", timeout=60).read().decode()
        for item in re.findall(r"<Contents>(.*?)</Contents>", xml, re.S):
            key = re.search(r"<Key>(.*?)</Key>", item).group(1)
            etag = re.search(r"<ETag>(.*?)</ETag>", item).group(1).replace("&quot;", "").strip('"')
            size = int(re.search(r"<Size>(.*?)</Size>", item).group(1))
            if key.endswith(".csv") or "desc-highgamma" in key:
                listing.append((key, size, etag))
    print(f"  {len(listing)} files, {sum(s for _, s, _ in listing) / 1e9:.1f} GB")
    for key, size, etag in listing:
        dest = root / key.removeprefix("ds005574/")
        if not dest.exists():
            fetch(f"{S3}/{key}", dest)
        # Multipart uploads have an ETag that is not an MD5; those are checked by size only.
        if dest.stat().st_size != size or ("-" not in etag and digest(dest, "md5") != etag):
            sys.exit(f"{dest} is corrupt. Delete it and retry.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dataset", choices=[*DRYAD, "podcast"])
    name = ap.parse_args().dataset
    print(name)
    podcast() if name == "podcast" else dryad(name)
    print("  ok")


if __name__ == "__main__":
    main()
