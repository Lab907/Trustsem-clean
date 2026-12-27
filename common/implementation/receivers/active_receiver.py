"""Fixed research receiver: pilot-projected RF and two terminally corrected semantic draws."""
from pathlib import Path

import torch

if __package__:
    from .fixed_projection_gdp import run_fixed as f
else:
    from fixed_projection_gdp import run_fixed as f


HERE = Path(__file__).resolve().parent


class ActiveReceiver:
    def __init__(self, training_seed):
        cfg = f.read(HERE / "active_method.json")
        bands = f.BANDS
        schedule = torch.linspace(f.e.P["diffusion_T"] - 1, 0, f.e.P["reverse_steps"]).round().long().tolist()
        if (cfg["method"] != "diff16" or cfg["observation_updates_during_sampling"] != 0
                or cfg["terminal_observation_updates_per_candidate"] != 16 or cfg["candidates"] != 2
                or schedule != cfg["reverse_schedule"] or f.e.P["cap_relative_rms"] != cfg["residual_rms_cap"]
                or bands.pick != [cfg["semantic_targets"], cfg["rf_targets"]]
                or bands.stable != cfg["reference_bands"]):
            raise ValueError("Active method differs from the frozen diff16 receiver")
        seed_key = str(training_seed)
        if seed_key not in cfg["weights_sha256"]:
            raise ValueError("Unknown frozen training seed")
        directory = HERE / cfg["artifact_directory"]
        checkpoint = directory / f"weights_{training_seed}.pt"
        thresholds = directory / "thresholds.json"
        if (f.e.sha(checkpoint) != cfg["weights_sha256"][seed_key]
                or f.e.sha(f.common.ROOT / "results/receivers.pt") != cfg["backbones_sha256"]
                or f.e.sha(thresholds) != cfg["thresholds_sha256"]):
            raise ValueError("Frozen model weights or thresholds changed")
        cuts = f.read(thresholds)
        self.thresholds = {snr: cuts[f"{training_seed}/{snr}/fixed"] for snr in f.SNRS}
        self.candidates = cfg["candidates"]
        self.corrections = cfg["terminal_observation_updates_per_candidate"]
        self.link = f.common.get_link()
        self.codec, self.rf = f.e.load_backbones()
        state = torch.load(checkpoint, map_location=f.e.DEV, weights_only=True)["diffusion", "full"]
        self.model = f.e.TrialModel("diffusion")
        self.model.hide_time = False
        # The trained full-context checkpoint has six additional RF-projection channels.
        base = self.model.project
        self.model.project = torch.nn.Conv1d(base.in_channels + 6, base.out_channels, base.kernel_size,
                                            padding=base.padding)
        self.model.to(f.e.DEV).load_state_dict(state)
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def receive(self, observed, support_bands, roster, snr_stratum, sampling_seed):
        """Support has five real packets per registered identity in roster order."""
        n = len(observed.bands)
        if support_bands.shape != (25, 2, 8, 2, 32) or len(roster) != 5 or len(set(roster)) != 5:
            raise ValueError("Expected five distinct identities with five real support packets each")
        if n < 1 or snr_stratum not in self.thresholds:
            raise ValueError("Missing observations or an uncalibrated SNR stratum")
        bands = f.BANDS
        c = observed.bands
        local, *background = f.e.features(observed, support_bands, bands, self.codec)
        extras = {}
        f.common.add_projection(extras, c, self.link)
        direction = extras["projection"].reshape(n, 6, 32)
        fixed = bands.cap(c, torch.cat((torch.zeros_like(direction), direction), 1))
        projected = bands.put(c, fixed)
        context = f.get_context(self.model, (local + fixed, *background), fixed, "full")
        rng = torch.Generator(device=c.device).manual_seed(sampling_seed)
        draws = torch.cat([torch.randn(self.candidates, min(64, n-i), 12, 32, device=c.device, generator=rng)
                           for i in range(0, n, 64)], 1)

        def apply_semantic(delta):
            out = bands.put(c, bands.cap(c, torch.cat((delta, fixed[:, 6:]), 1)))
            out[:, 1] = projected[:, 1]
            return out

        semantic = []
        for noise in draws:
            candidate = apply_semantic(self.model.read(context, noise)[:, :6])
            for _ in range(self.corrections):
                candidate, _ = f.e.observation_guide(candidate, observed, self.link.estimator, bands, self.codec)
            semantic.append(bands.gather(candidate - c, bands.pick)[:, :6])
        restored = apply_semantic(torch.stack(semantic).mean(0))
        anchors = self.rf(support_bands[:, 1]).reshape(5, 5, -1)
        scores = f.common.scores(self.rf, projected, anchors)
        threshold = self.thresholds[snr_stratum]
        return dict(image=self.codec.decode(f.e.inverse(restored[:, 0])), score=scores["score"],
                    valid=scores["valid"], winner_index=scores["winner"], threshold=threshold,
                    matched_identity=[roster[i] for i in scores["winner"].tolist()],
                    accepted=scores["valid"] & (scores["score"] > threshold))
