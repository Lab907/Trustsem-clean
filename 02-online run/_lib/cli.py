"""Entry points for fresh model inference and recomputation from fixed packet records."""
import argparse
from pathlib import Path

from common import config as c
from _lib.evaluate import run


def main(stem):
    parser = argparse.ArgumentParser(description="Recalculate this paper item.")
    parser.add_argument("--output", type=Path, default=c.OUT, help="Directory for the result CSV.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--inputs", type=Path, help="Evaluate the packet records in this directory.")
    source.add_argument("--replay", action="store_true", help="Use the archived paper observations.")
    needs_model = not stem.startswith(("fig1", "table1"))
    if needs_model:
        source.add_argument("--infer", action="store_true", help="Run fresh frozen-model inference (default).")
    args = parser.parse_args()
    if needs_model and args.inputs is None and not args.replay:
        from _lib.inference import infer

        inputs = infer(stem)
        print(f"Packet records: {inputs}", flush=True)
    else:
        inputs = args.inputs or c.INPUT
    run(stem, inputs, args.output)
    print(args.output / (stem + ".csv"))
