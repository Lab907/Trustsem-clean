"""Selected complete receiver with the hidden timestep and enrollment background."""
import copy
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from time_background import run_factorial as study


class CurrentReceiver(study.time_study.ActiveReceiver):
    def __init__(self, training_seed):
        super().__init__(training_seed)
        path = study.OUT / f"weights_{training_seed}.pt"
        cfg = study.f.read(ROOT / "current_receiver.json")
        if study.e.sha(path) != cfg["weights"][str(training_seed)]:
            raise ValueError("Selected enrollment-background checkpoint has changed")
        self.model.project = study.InputProjection(self.model.project)
        state = torch.load(path, map_location=study.e.DEV, weights_only=True)
        self.model.load_state_dict(state["background"])
        self.model.hide_time = True
        self.model.eval().requires_grad_(False)
        self.stat = study.d.historical_features()

    @torch.no_grad()
    def enrollment_background(self, support, support_raw):
        if len(support.bands) != 25:
            raise ValueError("Expected five packets per identity, grouped in enrollment order")
        desc = study.e.descriptors(support, support_raw, self.link.pilot)
        desc = ((desc-self.stat[0])/self.stat[1]).clamp(-8,8).reshape(5,5,2,128)
        bg = torch.stack((desc.mean((0,1)),desc.var(1,unbiased=True).mean(0).sqrt()),1).flatten()
        return torch.cat((bg,bg.new_tensor([math.log1p(25),math.log1p(5),1])))

    @torch.no_grad()
    def receive(self, observed, support_bands, roster, snr_stratum, sampling_seed, registration_background):
        if registration_background.shape != (515,) or not torch.isfinite(registration_background).all():
            raise ValueError("Expected the enrollment background returned by enrollment_background")
        bg = F.pad(registration_background,(0,29)).reshape(1,17,32)
        net = self.model

        class ConditionedModel:
            context = net.context

            def read(self, native, noise):
                return net.read(torch.cat((native,bg.expand(len(native),-1,-1)),1),noise)

        receiver = copy.copy(self)
        receiver.model = ConditionedModel()
        return study.time_study.ActiveReceiver.receive(receiver, observed, support_bands, roster,
                                                       snr_stratum, sampling_seed)
