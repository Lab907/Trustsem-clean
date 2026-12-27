"""Re-evaluate the 13-SNR literature panel with the final distance check disabled."""
import contextlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
J = HERE.parent / "journal_baselines/journal_single_task"
sys.path.insert(0, str(J))
from low_snr_check import filter_coeffs, get_data, sweep, f
from train import load_selected, SNRS
from projected_rf_diffusion import CalibratedProjectedReceiver
from path_delay_sensitivity.paired_delay import EchoDelay
from physical_route.receiver import PilotEstimator

OUT = HERE / "runs"
DETAIL = (0, 2, 4, 8)

@torch.no_grad()
def cell(net, detector, link, group, snr, delay, taps, detail):
    rx, ids, registered, query, truth = group
    n = len(truth)
    tx = ids.repeat_interleave(32)
    nonce = 6000000 + 1000 * rx + round(10 * snr) // 5
    seed = sweep.sampling_seed(rx, snr, 1701)
    def observe(z, labels, draw):
        mode = EchoDelay(delay) if delay != 2 else contextlib.nullcontext()
        with mode:
            obs, _ = sweep.e.acquire(link, z, labels, rx, snr, draw)
        if delay != 2:
            assert mode.calls == 3
        return obs if taps == 7 else est.observe(*link.estimator.raw)
    est = link.estimator if taps == 7 else PilotEstimator(link.pilot, range(-(taps//2), taps//2+1))
    sup = observe(registered, ids[:5].repeat_interleave(5), nonce)
    bg = net.enrollment_background(sup, link.estimator.raw)
    obs = observe(query, tx, nonce + 1)
    def receive():
        return CalibratedProjectedReceiver.receive(net, obs, sup.bands, ids[:5].tolist(), 8, seed, bg, diagnostics=True)
    def mse(im):
        return (im[:n] - truth).square().mean((1, 2, 3))
    batch = []
    def capture(_, args):
        batch[:] = [args[0].detach()]
    hook = net.codec.decoder.register_forward_pre_hook(capture)
    try:
        with patch.object(net.link, "estimator", est) if taps != 7 else contextlib.nullcontext():
            no_gdp = None
            if detail:
                with patch.object(net, "corrections", 0):
                    no_gdp = mse(receive()["image"])
            out = receive()
    finally:
        hook.remove()
    encoded = batch[0].flatten(1)
    code = torch.complex(encoded[:,:256], encoded[:,256:])
    filtered, active = detector.apply(code, obs.normalized_noise)
    final = mse(net.codec.decode(filtered)) if active.any() else mse(out["image"])
    projection = out["projection_scores"]
    for p, k in (("score","score"),("valid","valid"),("winner","winner_index")):
        assert torch.equal(projection[p],out[k])
    result = dict(rx=torch.full_like(tx,rx), tx=tx, win=ids[out["winner_index"].long()],
                  valid=out["valid"], score=out["score"], legal=torch.arange(len(tx),device=tx.device)<n,
                  off=mse(out["image"]), on=final, active=active[:n])
    if detail:
        anchors = net.rf(sup.bands[:,1]).reshape(5,5,-1)
        raw = f.common.scores(net.rf,obs.bands,anchors)
        bands = sweep.e.wave(code)
        errors = (bands[:n] - sweep.e.wave(query[:n])).square().sum(2).mean(-1)
        result.update(raw_score=raw["score"],raw_win=ids[raw["winner"].long()],raw_valid=raw["valid"],
                      direct=mse(net.codec.decode(sweep.e.inverse(obs.bands[:,0]))), d=no_gdp, band_error=errors)
        prior=(detector.mean,detector.energy,detector.vectors)
        estimate=filter_coeffs(bands,obs.normalized_noise,prior)
        target=net.inference_bands.pick[0]
        for k, ind in (("target",target),("bypass",sorted(set(range(8))-set(target)))):
            local=bands.clone()
            local[:,ind]=estimate[:,ind]
            candidate = torch.where(active[:,None],sweep.e.inverse(local),code)
            result[k]=mse(net.codec.decode(candidate)) if active.any() else result["off"]
    return {k:v.cpu().numpy() for k,v in result.items()}

@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    sweep.e.seed(41219)
    net=load_selected(1701)
    detector=net.semantic_wiener
    del net.semantic_wiener
    datasets={key:get_data(key,net) for key in ("development","test")}
    configs=[("cal",8,2,7)]+[("test",s,2,7) for s in (*DETAIL,*(s for s in SNRS if s not in DETAIL))]
    configs += [("test",8,d,7) for d in (1,3,4)] + [("test",8,2,t) for t in (3,5,9)]
    for phase,snr,delay,taps in configs:
        dest=OUT/f"{phase}_{snr:g}_{delay}_{taps}.npz"
        if dest.is_file():
            continue
        link,groups,sources=datasets["development" if phase=="cal" else "test"]
        indices=range(4,8) if phase=="cal" else range(16)
        parts=[]
        for i in indices:
            values=cell(net,detector,link,groups[i],snr,delay,taps,
                        phase=="test" and snr in DETAIL and delay==2 and taps==7)
            values["source"]=np.tile(sources[i*37+5:(i+1)*37],13)
            parts.append(values)
        merged={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        if phase=="test" and delay==2 and taps==7:
            old=np.load(J/f"packets_{snr:g}.npz")["TrustSem"]
            for a,b in (("rx","rx"),("source","source"),("tx","tx"),("win","winner"),("score","score")):
                np.testing.assert_array_equal(merged[a],old[b])
            np.testing.assert_array_equal(merged["off"]<=sweep.original.CUT,old["image_ok"][merged["legal"]]==1)
        np.savez_compressed(dest,**merged)
        print(dest.name,int((merged["on"]<=sweep.original.CUT).sum()),flush=True)

if __name__ == "__main__":
    main()
