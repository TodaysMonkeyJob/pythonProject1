"""
T1a (TOD-79) download of the public gas-sensor data sets listed in ``datasets.yaml``::

    python -m tests.campaign.public_data.download [--only uci_360,epa_smoke] [--record]

Every file goes to ``data/campaign/raw/<id>/`` (git-ignored: the data are cited, not redistributed) and its sha256 is
checked against ``datasets.yaml``; ``--record`` writes the hashes of a first download there. Files of a remote zip
named in ``members`` are read with HTTP range requests (SensEURCity: 2 of 94 files of a 5.7 GB archive).
"""
import argparse
import hashlib
import io
import os
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional

import requests
import yaml

from tests.campaign.common import RAW, REPO

REGISTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets.yaml")
CHUNK = 1 << 20


def registry() -> Dict[str, Dict[str, Any]]:
    with open(REGISTRY, encoding="utf-8") as f:
        return yaml.safe_load(f)["datasets"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def tree_sha256(folder: str) -> str:
    """:return: one sha256 over the files of a folder (name + content, sorted)"""
    h = hashlib.sha256()
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isfile(path) and not name.startswith("."):
            h.update(name.encode())
            h.update(sha256(path).encode())
    return h.hexdigest()


def fetch(url: str, path: str) -> str:
    tmp = path + ".part"
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(CHUNK):
                f.write(block)
    os.replace(tmp, path)
    return path


class RangeFile(io.RawIOBase):
    """A remote file read with HTTP range requests (enough for ``zipfile`` to open single members)."""

    def __init__(self, url: str):
        r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        self.url, self.pos = r.url, 0
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else (self.pos + offset if whence == 1 else self.size + offset)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, buffer) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(buffer)) - 1
        for attempt in range(5):                       # a short / non-206 answer is retried, never passed on
            try:
                r = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == end - self.pos + 1:
                    break
            except requests.RequestException:
                pass
            time.sleep(2 * (attempt + 1))
        else:
            raise OSError(f"range {self.pos}-{end} of {self.url} failed")
        data = r.content
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def extract_members(url: str, members: List[str], folder: str) -> None:
    archive = zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=CHUNK))
    for member in members:
        target = os.path.join(folder, os.path.basename(member))
        if os.path.exists(target):
            continue
        with archive.open(member) as src, open(target + ".part", "wb") as dst:
            for block in iter(lambda: src.read(CHUNK), b""):
                dst.write(block)
        os.replace(target + ".part", target)


def download(key: str, spec: Dict[str, Any]) -> Optional[str]:
    """:return: the sha256 of the downloaded data (file or folder), None for local data"""
    if spec.get("local"):
        return None
    folder = os.path.join(RAW, key)
    os.makedirs(folder, exist_ok=True)
    if spec.get("members"):
        extract_members(spec["url"], spec["members"], folder)
        return tree_sha256(folder)
    if spec.get("files"):
        for name in spec["files"]:
            path = os.path.join(folder, name)
            if not os.path.exists(path):
                fetch(spec["url"].format(name=name), path)
        return tree_sha256(folder)
    path = os.path.join(folder, spec["file"])
    if not os.path.exists(path):
        fetch(spec["url"], path)
    if not os.path.isdir(os.path.join(folder, "unzipped")):
        with zipfile.ZipFile(path) as z:
            z.extractall(os.path.join(folder, "unzipped"))
    return sha256(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default="", help="comma-separated data set ids")
    ap.add_argument("--record", action="store_true", help="write the sha256 of the downloads into datasets.yaml")
    args = ap.parse_args(argv)
    specs = registry()
    only = [k for k in args.only.split(",") if k] or list(specs)
    hashes, bad = {}, []
    for key in only:
        spec = specs[key]
        if spec.get("dropped"):
            print(f"{key}: dropped — {spec['dropped']}")
            continue
        digest = download(key, spec)
        if digest is None:
            print(f"{key}: local {spec['local']}")
            continue
        hashes[key] = digest
        expected = spec.get("sha256")
        state = "new" if not expected else ("ok" if expected == digest else "MISMATCH")
        if state == "MISMATCH":
            bad.append(key)
        print(f"{key}: {state} sha256={digest[:16]}…")
    if args.record:
        with open(REGISTRY, encoding="utf-8") as f:
            text = f.read()
        lines, current = [], None
        for line in text.splitlines():
            stripped = line.strip()
            if line.startswith("  ") and not line.startswith("    ") and stripped.endswith(":"):
                current = stripped[:-1]
            if stripped.startswith("sha256:") and current in hashes:
                line = line[:line.index("sha256:")] + f"sha256: {hashes[current]}"
            lines.append(line)
        with open(REGISTRY, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"recorded {len(hashes)} hashes in {os.path.relpath(REGISTRY, REPO)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
