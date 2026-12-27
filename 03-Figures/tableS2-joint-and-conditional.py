from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib.render import draw

if __name__ == "__main__":
    draw(Path(__file__).stem)
