"""Run fresh inference in a new scratch directory, leaving release evidence read-only."""
import tempfile
from common import config as c
from common.runtime import prepare


def infer(stem):
    capture = stem.startswith(("table5", "tableS1"))
    prepare(capture=capture)
    out = c.WORK / "inference"
    out.mkdir(parents=True, exist_ok=True)
    from pathlib import Path
    from threadpoolctl import threadpool_limits
    import torch

    run = Path(tempfile.mkdtemp(prefix=stem + "-", dir=out))
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        if capture:
            from _lib.capture import replay

            replay(run)
        elif stem.startswith(("fig2", "fig3", "fig4", "fig5", "table2", "tableS2", "tableS3")):
            from _lib.simulation import replay

            retest = stem.startswith("table2")
            grid = (
                c.RETEST_DB if retest else (c.REFERENCE_DB,) if stem.startswith("fig5") else c.SNR
            )
            replay(run, grid, retest)
        else:
            from _lib.controls import replay

            replay(stem, run)
    return run
