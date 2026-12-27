"""Smaller learned input layer for the 3017 receiver's projected-RF pipeline."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from current_receiver import study


class CompactGenerator(study.e.TrialModel):
    def __init__(self, source, keep_channel):
        super().__init__("diffusion")
        self.to(source.scale.device)
        self.keep_channel = keep_channel
        self.hide_time = source.hide_time
        self.alpha.copy_(source.alpha)
        self.scale.copy_(source.scale)
        for name in ("time", "blocks", "heads"):
            setattr(self, name, copy.deepcopy(getattr(source, name)))
        self.channel_gate = copy.deepcopy(source.channel_gate) if keep_channel else None

        # Native convolution sees 12 state channels plus observations, before registration is added.
        # The final six native columns were the explicit pilot direction.
        conv = source.project.original
        if conv.in_channels != 64:
            raise ValueError("Unexpected full receiver feature layout")
        columns = list(range(58)) if keep_channel else [*range(41), 57]
        slim = nn.Conv1d(len(columns), conv.out_channels, conv.kernel_size, padding=conv.padding).to(conv.weight)
        with torch.no_grad():
            slim.weight.copy_(conv.weight[:,columns])
            slim.bias.copy_(conv.bias)
        self.project = study.InputProjection(slim)
        self.project.registration.load_state_dict(source.project.registration.state_dict())

    def context(self, inputs, mode):
        if mode != "full":
            raise ValueError("The compact receiver uses the full receiver's input interface")
        if self.keep_channel:
            return super().context(inputs, mode)
        local, reference, support, rgb, _, noise = inputs
        level = noise.clamp_min(1e-12).log10()[:,None,None].expand(-1,1,local.size(-1))
        return torch.cat((local, reference, support, rgb, level),dim=1)

    def read(self, receiver_context, initial):
        # The historical receiver transports the six RF correction channels before the
        # 17 registration channels. Never feed that extra copy to the compact denoiser.
        width = self.project.original.in_channels - 12
        if receiver_context.shape[1] != width + 6 + 17:
            raise ValueError("Unexpected receiver context width")
        compact = torch.cat((receiver_context[:,:width], receiver_context[:,width+6:]),dim=1)
        return super().read(compact, initial)


def training_context(model, inputs, fixed, background):
    env = F.pad(background,(0,29)).reshape(1,17,32).expand(len(fixed),-1,-1)
    if isinstance(model,CompactGenerator):
        native = model.context(inputs,"full")
    else:
        native = study.f.get_context(model,inputs,fixed,"full")
    return torch.cat((native,env),dim=1)
