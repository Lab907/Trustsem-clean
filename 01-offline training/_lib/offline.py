import argparse
import sys
from pathlib import Path
from common import config as c
from common.runtime import prepare


def main(stem):
    p = argparse.ArgumentParser(
        description="Train into a separate directory; preserve the release checkpoints."
    )
    p.add_argument(
        "--smoke", action="store_true", help="Exercise forward/backward without a full training run"
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    out = args.output or c.WORK / "training" / stem
    if out.exists() and any(out.iterdir()):
        p.error("Select a new output directory.")
    out.mkdir(parents=True, exist_ok=True)
    if stem.startswith("table5"):
        import subprocess

        for method in ("baselines", "trust"):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("capture_training.py")),
                    method,
                    str(out),
                    *(["--smoke"] if args.smoke else []),
                ],
                check=True,
            )
        return
    prepare()
    from threadpoolctl import threadpool_limits
    import torch
    import joint_fit as fit

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if stem.startswith("fig1"):
            fit.OUT = out
            fit.SCALES, fit.STEPS, fit.SEED, fit.SNR = (
                c.SCALES,
                c.TRAIN_STEPS,
                c.TRAIN_SEED,
                c.REFERENCE_DB,
            )
            fit.t.seed(c.TRAIN_SEED)
            bank, _ = fit.t.images()
            fit.run_arm("rounded_55_40_05", bank, smoke=args.smoke, weights=c.WEIGHTS)
            if not args.smoke:
                (out / "rounded_55_40_05.json").replace(out / "training.json")
        else:
            from _lib.train_backbones import train

            train(out, args.smoke, design=stem.startswith("table3b"), chain=stem.startswith("table3-module"))
