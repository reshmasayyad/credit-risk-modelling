"""Download the pinned source snapshot and verify its SHA-256 digest."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from credit_risk.data import SOURCE

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "data/raw/sba-7a.csv"
EXPECTED_SHA256 = "39aa32b71fb5dbb4bfb178c9b3d597c92bb6903622027c2f8360d13e57d0abb2"


def download(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        with destination.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() != EXPECTED_SHA256:
                raise ValueError("Existing data differs from the pinned snapshot. Choose another destination.")
        return
    temporary = None
    try:
        with urlopen(SOURCE, timeout=90) as response, NamedTemporaryFile(
                dir=destination.parent, delete=False) as target:
            temporary = Path(target.name)
            checksum = hashlib.sha256()
            while chunk := response.read(1024 * 1024):
                checksum.update(chunk)
                target.write(chunk)
        if checksum.hexdigest() != EXPECTED_SHA256:
            raise ValueError("Downloaded data differs from the pinned snapshot.")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    download(args.output)
    print(f"Verified source data at {args.output}")
