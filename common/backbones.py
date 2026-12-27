import copy
import sys

import torch
from torch import nn

from common import config as c
from common.runtime import prepare, extended

prepare()
ROOT = extended(c.RESEARCH)
sys.path[:0] = [str(ROOT), str(ROOT / "journal_baselines/diffusion_only")]
from compact_inputs.model import CompactGenerator
from current_receiver import study
from generators import timestep_embedding

ARMS = c.ARCH
DEV = study.e.DEV


def design_models(base, seed):
    nets = make_models(base, seed)
    tied = copy.deepcopy(nets["shared"])
    tied.heads[1] = tied.heads[0]
    nets.update(tied_readout=tied, fixed_first_three=copy.deepcopy(nets["shared"]))
    return nets


def design_bands(arm):
    if arm in ("fixed_first_three", "independent_tied_first_three"):
        return [list(c.UNSELECTED_BANDS), list(c.UNSELECTED_BANDS)]
    return [list(c.SEMANTIC_BANDS), list(c.RF_BANDS)]


def chain_controls(base, seed):
    nets = make_models(base, seed)
    separate = nets["independent_joint_state"]
    separate.branches[1].head = separate.branches[0].head
    return {c.CHAIN_CONTROLS[0]: separate, c.CHAIN_CONTROLS[1]: copy.deepcopy(separate)}


class Branch(nn.Module):
    """All weights, including the registration projection, belong to this one task."""

    def __init__(self, state_channels, time_hidden):
        super().__init__()
        width, mid = 40, 48
        self.project = study.InputProjection(nn.Conv1d(state_channels + 30, width, 3, padding=1))
        self.time = nn.Sequential(
            nn.Linear(24, time_hidden), nn.SiLU(), nn.Linear(time_hidden, width)
        )
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.GroupNorm(8, width),
                nn.SiLU(),
                nn.Conv1d(width, mid, 3, padding=d, dilation=d),
                nn.GroupNorm(8, mid),
                nn.SiLU(),
                nn.Conv1d(mid, width, 1),
            )
            for d in (1, 2)
        )
        self.head = nn.Conv1d(width, 6, 1)

    def forward(self, state, cond, embedding):
        h = self.project(torch.cat((state, cond), dim=1)) + self.time(embedding)[:, :, None]
        for layer in self.blocks:
            h = h + layer(h)
        return self.head(h)


class Independent(CompactGenerator):
    def __init__(self, source, joint_state):
        nn.Module.__init__(self)
        self.family = "diffusion"
        self.hide_time, self.keep_channel = True, False
        self.joint_state = joint_state
        self.register_buffer("scale", source.scale.detach().clone())
        self.register_buffer("alpha", source.alpha.detach().clone())
        channels, time_hidden = (12, 38) if joint_state else (6, 48)
        self.branches = nn.ModuleList(Branch(channels, time_hidden) for _ in range(2))
        self.to(DEV)

    def forward(self, state, t, cond):
        embedding = timestep_embedding(torch.zeros_like(t), 24)
        states = (state, state) if self.joint_state else state.chunk(2, dim=1)
        return torch.cat(
            [branch(s, cond, embedding) for s, branch in zip(states, self.branches)], dim=1
        )

    def read(self, receiver_context, initial):
        assert receiver_context.shape[1:] == (53, 32)
        compact = torch.cat((receiver_context[:, :30], receiver_context[:, 36:]), dim=1)
        return study.e.TrialModel.read(self, compact, initial)


def make_models(base, seed):
    nets = {}
    for arm in ARMS:
        study.e.seed(seed)
        if arm == "shared":
            net = copy.deepcopy(base.model)
            for layer in net.modules():
                if isinstance(layer, (nn.Conv1d, nn.Linear, nn.GroupNorm)):
                    layer.reset_parameters()
            nn.init.zeros_(net.project.registration.weight)
        else:
            net = Independent(base.model, arm == "independent_joint_state")
        nets[arm] = net.requires_grad_(True)
    sizes = [sum(p.numel() for p in net.parameters()) for net in nets.values()]
    assert max(abs(n / sizes[0] - 1) for n in sizes) < 0.002, sizes
    return nets
