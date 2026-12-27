"""Use independent subprocesses for the historical simulation and Wi-Fi import namespaces."""
import subprocess
import sys
from pathlib import Path

from _lib.evaluate import records, write


def replay(out):
    rows = []
    for kind in ("baselines", "trust"):
        path = out / (kind + ".csv")
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).with_name("capture_" + kind + ".py")),
                str(path),
            ],
            check=True,
        )
        rows.extend(records(path))
    write(out / "capture-scores.csv", rows)
    quality = []
    for kind in ("baselines", "trust"):
        path = out / ("images-" + kind + ".csv")
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).with_name("capture_images.py")),
                kind,
                str(path),
            ],
            check=True,
        )
        quality.extend(records(path))
    write(out / "capture-legal.csv", quality)
