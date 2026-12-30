"""Stage 0/1: download pinned raw datasets. Raw files are never modified afterwards.

Usage: python -m cathodescreen.ingest
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MP_VERSION = "2026-09-28"
_S3 = "https://materialsproject-build.s3.amazonaws.com/collections"

# size (and md5 where the publisher provides one) are pinned: a changed upstream file must fail.
SOURCES = {
    "mp_insertion_electrodes": {
        "url": f"{_S3}/insertion-electrodes/version={MP_VERSION}/"
        "part-00000-af40e6dd-0b34-4d84-a57a-0ae10d4ba855-c000.zstd.parquet",
        "path": f"mp/{MP_VERSION}/insertion_electrodes.parquet",
        "size": 52314927,
        "version": MP_VERSION,
    },
    "mp_summary": {
        "url": f"{_S3}/summary/version={MP_VERSION}/"
        "part-00000-2cc5f2cc-2a79-4051-b013-2f9dec6a302e-c000.zstd.parquet",
        "path": f"mp/{MP_VERSION}/summary.parquet",
        "size": 414503512,
        "version": MP_VERSION,
    },
    "jarvis_dft_3d": {
        "url": "https://ndownloader.figshare.com/files/64391379",
        "path": "jarvis/2025-09-24/jdft_3d.json.zip",
        "md5": "c3179161ef0d029cf1fa70da463aac6e",
        "version": "figshare 6815699 v11 (9-24-2025)",
    },
    # Only for energy above hull: that column is corrupt in the 2025 file (GaAs at 0.46 eV/atom).
    "jarvis_dft_3d_2022": {
        "url": "https://ndownloader.figshare.com/files/38521619",
        "path": "jarvis/2022-12-12/jdft_3d.json.zip",
        "md5": "fb3e1eb80339a70ff313af1c644c1777",
        "version": "figshare 6815699 v10 (12-12-2022)",
    },
}

CHUNK = 4 * 1024 * 1024
WORKERS = 8


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _get_range(url: str, start: int, end: int) -> bytes:
    for attempt in range(6):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(15, 60))
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
            error = f"HTTP {r.status_code}, {len(r.content)} bytes"
        except requests.RequestException as exc:
            error = str(exc)
        time.sleep(min(2**attempt, 15))
    raise RuntimeError(f"range {start}-{end} failed: {error}")


def _remote_size(url: str) -> int:
    r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
    r.raise_for_status()
    if r.status_code != 206:
        raise RuntimeError(f"server ignores range requests: {url}")
    return int(r.headers["Content-Range"].rsplit("/", 1)[1])


def verify(path: Path, spec: dict) -> None:
    if "size" in spec and path.stat().st_size != spec["size"]:
        raise RuntimeError(f"{path}: size {path.stat().st_size} != pinned {spec['size']}")
    if "md5" in spec and _digest(path, "md5") != spec["md5"]:
        raise RuntimeError(f"{path}: md5 mismatch")


def download(name: str, spec: dict) -> dict:
    dest = RAW / spec["path"]
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        total = _remote_size(spec["url"])
        if "size" in spec and total != spec["size"]:
            raise RuntimeError(f"{name}: upstream size {total} != pinned {spec['size']}")
        # Each chunk is its own file so an interrupted run resumes where it stopped.
        parts = dest.with_suffix(dest.suffix + ".parts")
        parts.mkdir(exist_ok=True)
        ranges = [(s, min(s + CHUNK, total) - 1) for s in range(0, total, CHUNK)]

        def fetch(item: tuple[int, tuple[int, int]]) -> Path:
            i, (start, end) = item
            part = parts / f"{i:05d}"
            if not part.exists() or part.stat().st_size != end - start + 1:
                tmp = part.with_suffix(".tmp")
                tmp.write_bytes(_get_range(spec["url"], start, end))
                tmp.replace(part)
            return part

        started = time.time()
        with ThreadPoolExecutor(WORKERS) as pool:
            files = list(pool.map(fetch, enumerate(ranges)))
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with tmp.open("wb") as out:
            for part in files:
                out.write(part.read_bytes())
        verify(tmp, spec)
        tmp.replace(dest)
        for part in files:
            part.unlink()
        parts.rmdir()
        print(f"{name}: {total / 1e6:.1f} MB in {time.time() - started:.0f}s", flush=True)
    else:
        verify(dest, spec)
        print(f"{name}: already present, verified", flush=True)
    return {
        "url": spec["url"],
        "version": spec["version"],
        "path": spec["path"],
        "bytes": dest.stat().st_size,
        "sha256": _digest(dest, "sha256"),
    }


def main() -> int:
    with ThreadPoolExecutor(len(SOURCES)) as pool:
        entries = dict(zip(SOURCES, pool.map(lambda kv: download(*kv), SOURCES.items())))
    lock = RAW / "manifest.json"
    if lock.exists():
        old = json.loads(lock.read_text("utf8"))["sources"]
        for name, entry in entries.items():
            if name in old and old[name]["sha256"] != entry["sha256"]:
                raise RuntimeError(f"{name}: sha256 differs from the recorded manifest")
    lock.write_text(
        json.dumps(
            {"verified_at": datetime.now(UTC).isoformat(), "sources": entries}, indent=2
        ),
        "utf8",
    )
    print(f"wrote {lock}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
