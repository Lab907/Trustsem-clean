"""Mount library dependencies at the relative locations expected by the published receiver."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from common import config as c


def extended(path):
    if os.name == "nt" and not str(path).startswith("\\\\?\\"):
        return Path("\\\\?\\" + str(path.resolve()))
    return path


def prepare(capture=False):
    files = json.loads((c.ROOT / "records/engine-files.json").read_text(encoding="utf8"))
    for logical, store in files.items():
        src = extended(c.ROOT / store)
        dst = extended(c.ENGINE / logical)
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except FileExistsError:
            continue
        except OSError:
            # A separate volume may not support hard links. Publish only complete copies.
            fd, temp_name = tempfile.mkstemp(dir=dst.parent)
            os.close(fd)
            try:
                shutil.copy2(src, temp_name)
                os.replace(temp_name, dst)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
    os.environ["CIFAR100_TAR"] = str(c.DATA / "cifar100/cifar-100-python.tar.gz")
    os.environ.setdefault("MPLCONFIGDIR", str(c.WORK / "mpl"))
    sys.dont_write_bytecode = True
    entry = c.RESEARCH / "real_capture_compatibility" if capture else c.JOINT
    sys.path[:0] = [str(extended(entry)), str(extended(c.RESEARCH))]
