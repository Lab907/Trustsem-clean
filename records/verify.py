"""Check every release artifact, optionally reproducing CSVs and checking all SHA-256 digests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import config as c


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Compute all CSVs again from the release observations.",
    )
    parser.add_argument(
        "--hash",
        action="store_true",
        help="Verify the release SHA-256 inventory including data and weights.",
    )
    args = parser.parse_args()
    mapping = json.loads((ROOT / "records/engine-files.json").read_text(encoding="utf8"))
    for target in set(mapping.values()):
        if not (ROOT / target).is_file():
            raise FileNotFoundError(target)
    formats = {".pdf": b"%PDF-", ".png": b"\x89PNG\r\n\x1a\n", ".eps": b"%!PS"}
    with tempfile.TemporaryDirectory() as directory:
        for stem in c.STEMS:
            online = ROOT / "02-online run" / (stem + ".py")
            plot = ROOT / "03-Figures" / online.name
            result = c.OUT / (stem + ".csv")
            for path in (online, plot, result):
                if not path.is_file():
                    raise FileNotFoundError(path)
            for ext, signature in formats.items():
                with result.with_suffix(ext).open("rb") as stream:
                    if stream.read(len(signature)) != signature:
                        raise ValueError(f"Invalid {stem}{ext}")
            if args.replay:
                subprocess.run(
                    [sys.executable, "-B", str(online), "--replay", "--output", directory],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                if result.read_bytes() != (Path(directory) / result.name).read_bytes():
                    raise ValueError(f"CSV differs from release: {stem}")
    if args.hash:
        with (ROOT / "records/sha256.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if digest(ROOT / row["path"]) != row["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {row['path']}")
    print(f"Validated {len(c.STEMS)} paper items.")


if __name__ == "__main__":
    main()
