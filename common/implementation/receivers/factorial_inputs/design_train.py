"""Cross generation inputs on the 3017 receiver, with family-matched trained weights."""
import itertools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from input_budget_search import search as last

f, e, B, r = last.f, last.e, last.B, last.f.common
OUT = HERE / "results"
AXES = ("channel", "projection", "spectrum", "background515", "symbol_rx")
DEV_RX = list(range(1180, 1188))
TEST_RX = list(range(1240,1256))
TX, HW_SEED, CONTENT_SEED = 21700, 30781240, 30781241


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def menu():
    lookup = {}
    for folder in ("results","absolute_joint/search"):
        for arm, spec in read(ROOT/folder/"plan.json")["arms"].items():
            if spec["start"] == "full":
                lookup.setdefault(tuple(sorted(spec["factors"])), (folder, arm))
    arms = {}
    by_factors = {}
    def add(name, keys, group):
        key = tuple(sorted(keys))
        if key in by_factors:
            arms[by_factors[key]]["groups"].append(group)
            return
        loc, arm = lookup.get(key, ("new_weights",name))
        factors = list(key) if loc=="new_weights" else read(ROOT/loc/"plan.json")["arms"][arm]["factors"]
        arms[name] = dict(factors=factors, start="full", folder=loc, weight_key=arm, groups=[group])
        by_factors[key] = name
    for bits in itertools.product((0,1), repeat=len(AXES)):
        add("grid"+"".join(map(str,bits)), ["t"]+[k for k,b in zip(AXES,bits) if b], "factorial")
    design = read(ROOT/"results/plan.json")["arms"]
    for arm, spec in design.items():
        if arm.startswith("mix_") or arm=="all":
            add(arm,spec["factors"],"broad")
    leaders = read(ROOT/"absolute_joint/fresh/selection.json")["leaders"]
    for name in ("frozen","matched"):
        add("previous_"+name,leaders[name]["conditions"],"prior")
    assert len({tuple(sorted(v["factors"])) for v in arms.values()})==len(arms)
    return arms


def freeze_plan():
    arms = menu()
    history = read(f.OUT/"lock.json")
    assert e.sha(f.OUT/"thresholds.json")==history["cuts"]
    archive = {}
    for folder in {a["folder"] for a in arms.values()}-{"new_weights"}:
        for sd in f.SEEDS:
            path=ROOT/folder/f"weights_{sd}.pt"
            archive[f"{folder}/{sd}"]=e.sha(path)
            assert archive[f"{folder}/{sd}"]==read(path.with_suffix(".json"))["sha256"]
    r.freeze(OUT/"plan.json",dict(
        groups=arms, axes=list(AXES), screen=DEV_RX, confirmation=TEST_RX, new_tx=TX,
        hw_seed=HW_SEED, content_seed=CONTENT_SEED, primary_snr=5, descriptives=[15,25], seeds=list(f.SEEDS),
        fixed_inputs="Target pre-projection local I/Q, observed reference bands, coarse RGB, short RF support mean and pilot noise are shared. "
                     "The explicit projection switch controls generator input only. RF decisions always use pilot projection.",
        train="108 AdamW updates from family-specific full 3017 checkpoint, same training draws. Reuse same-method archived weights if available.",
        readout="Two shared initial noise vectors; mean semantic residual after 16 GDP steps per draw. Fixed RF, fixed32 control. "
                "Each group uses its own matching learned Gaussian. All comparisons use 32 observation gradient calls.",
        choose="5 dB. Primary: maximize minimum of diffusion minus Gaussian and diffusion minus fixed32. "
               "Secondary: maximize absolute diffusion joint count. Break ties by the other objective, then fewer switches, then ID. "
               "Retain all tied leaders in the report. Evaluate locked primary, secondary, and baseline grid00000 on fresh receivers.",
        stable="Primary candidate improves both controls at 5 dB in both seeds and both eight-RX halves, "
               "and both receiver-paired bootstrap lower 95% bounds exceed zero. Other ranks exploratory.",
        quality_mse=last.CUT, archive=archive, calibration=history["cuts"], backbone=e.sha(r.ROOT/"results/receivers.pt"),
        historic_features=e.sha(r.PREV/"full_context_results/historical_features.pt"),
        source={p.name:e.sha(p) for p in (Path(__file__),Path(r.__file__),r.PREV/"experiment.py")}))
    return arms


def historical_features():
    return torch.load(r.PREV/"full_context_results/historical_features.pt",map_location=e.DEV,weights_only=True)


def train_missing():
    arms = freeze_plan()
    folder=OUT/"new_weights"
    folder.mkdir(exist_ok=True)
    r.ARMS={k:v for k,v in arms.items() if v["folder"]=="new_weights"}
    r.OUT=folder
    bank,_=e.images()
    codec,rf=e.load_backbones()
    link,seg,stat=r.get_link(),e.segmentation(),historical_features()
    print("Combinations",len(arms),"newly fitted",len(r.ARMS),flush=True)
    for sd in f.SEEDS:
        e.seed(sd)
        models=r.new_models(sd)
        r.train(sd,models,bank,link,codec,rf,seg,stat)
        print("Finished seed",sd,flush=True)


if __name__=="__main__":
    train_missing()
