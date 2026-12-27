"""Four measured-data RF paths feeding the archived receiver-local Wi-Fi matcher."""
import argparse
import csv
import json
from zipfile import ZipFile

import numpy as np
import torch
from scipy.signal import resample
from threadpoolctl import threadpool_limits

import four_arm_capture as replay
import held_j4_site_match as site
from radio import inverse

cap, prior = replay.cap, replay.prior
OUT = replay.HERE / "four_arm_local_match_results"
PILOT = prior.base.PILOT


def tensor(x):
    return torch.as_tensor(x, device=cap.DEV)


class WaveformUpdate:
    """Write a change in the normalized common LTF back into both original repetitions."""
    def __init__(self, blocks, raw, downsample):
        self.raw = raw
        self.frames = tensor(blocks.astype(np.complex128))
        self.downsample = downsample
        _, gains = cap.aligned_symbols(blocks, PILOT)
        self.gain = tensor(abs(gains).mean(1)[:, None] * np.exp(1j*np.angle(gains)))
        shifts = np.stack([np.roll(PILOT, k) for k in range(64)])
        corr = blocks.reshape(-1, 2, 64) @ shifts.conj().T
        lag = np.sum(abs(corr)**2, axis=1).argmax(1)
        self.order = tensor((np.arange(64)[None, :] - lag[:, None]) % 64)

    def __call__(self, coeff):
        delta = inverse((coeff-self.raw).double()) @ self.downsample
        delta = delta.gather(1, self.order)
        return self.frames + (self.gain[:, :, None]*delta[:, None]).reshape(-1, 128)


class LocalMatcher:
    """A differentiable version of the two frozen site metrics for score protection."""
    def __init__(self, gallery, background, view, white):
        self.refs = [site.features(gallery[:5]), site.features(gallery[5:])]
        self.bg = site.features(background)
        self.view, self.white = view, white
        self.params = {}
        for field in site.GROUPS[view]:
            w = white[field]
            groups = [z[field] @ w for z in [*self.refs, self.bg]]
            center = np.stack([np.median(g, axis=0) for g in groups])
            spread = np.stack([np.median(abs(g-c),axis=0)**2 for g,c in zip(groups,center)])
            weight = np.clip(np.var(center,axis=0)/(.35+spread.mean(0)),.1,4.)
            denom = .4 + 1.32 * spread[:2]
            scale = [.15+np.median(np.average(np.log1p((g-c)**2/d), axis=1, weights=weight))
                     for g,c,d in zip(groups[:2],center[:2],denom)]
            self.params[field] = tuple(tensor(x) for x in (w,center[:2],denom,weight/weight.sum(),
                                                          np.asarray(scale,dtype=np.float64)))
        active, pilot = site.study.ACTIVE, site.study.PILOT
        self.active = tensor(active.astype(np.int64))
        self.pilot = tensor(pilot[active])
        self.adjacent = tensor(np.diff(active)==1)
        self.time = tensor(np.arange(128,dtype=float)/64)
        self.bins = tensor(np.fft.fftfreq(64)*64)
        self.fits = []
        signs = np.sign((pilot[-active].conj()/pilot[active]).real)
        for width,starts in [(13,(0,6,13,26,32,39)),(26,(0,26))]:
            t = np.linspace(-1,1,width)
            for start in starts:
                s = signs[start:start+width]
                weights = np.linalg.pinv(np.column_stack((np.ones(width),t,t*t,s,s*t)))
                self.fits.append((slice(start,start+width), tensor(weights[[0,3]].T.astype(complex))))

    def canonical(self, frames):
        d = site.distances(self.refs,self.bg,site.features(frames),self.view,self.white)
        return site.score(d)

    def rank(self, frames):
        phase = torch.angle((frames[:,64:]*frames[:,:64].conj()).sum(1))
        fft = torch.fft.fft((frames*torch.exp(-1j*phase[:,None]*self.time)).reshape(-1,2,64))
        tones = fft[:,:,self.active]
        h = tones.mean(1)/self.pilot
        slope = torch.angle((h[:,1:]*h[:,:-1].conj())[:,self.adjacent].sum(1))
        tones = tones*torch.exp(-1j*slope[:,None,None]*self.bins[self.active])
        gain = (tones.mean(1)/self.pilot).mean(1)
        tones = tones*(torch.exp(-1j*torch.angle(gain))/tones.abs().square().mean((1,2)).sqrt())[:,None,None]
        fields = {}
        if self.view=="repeat":
            dif = (tones[:,1]-tones[:,0])/2
            fields["repeat"] = torch.cat((phase[:,None], dif.reshape(-1,4,13).abs().square().mean(2).clamp_min(1e-10).log()),1)
        else:
            assert self.view=="waveform"
            h = tones.mean(1)/self.pilot.real.sign()
            shape = h.reshape(-1,13,4).mean(2)
            fields["shape"] = torch.cat((shape.real,shape.imag),1)
            mirrors = []
            for window, weights in self.fits:
                direct, mirror = (h[:,window] @ weights).unbind(1)
                mirrors.append(mirror*direct.conj()/(direct.abs().square()+.04))
            leaks = torch.stack(mirrors,1)
            fields["mirror"] = torch.cat((leaks.real,leaks.imag),1)
            a,b = torch.fft.fft(frames.reshape(-1,2,64))[:,:,self.active].unbind(1)
            align = torch.angle((b*a.conj()).sum(1))
            env = ((a+b*torch.exp(-1j*align[:,None]))/2).abs().clamp_min(1e-12).log()
            fields["ripple"] = env.reshape(-1,2,26).diff(n=2,dim=2).flatten(1)
        distances = []
        for field,(w,center,denom,weight,scale) in self.params.items():
            error = (fields[field]@w)[:,None,:] - center
            distances.append(((error.square()/denom).log1p()*weight).sum(2)/scale)
        d = torch.stack(distances).mean(0)
        value, winner = d.min(1)
        return -value, winner, d[:,0]!=d[:,1]


def compare_reference(match, frames, dims):
    predicted = match.rank(frames)
    truth = match.canonical(frames.detach().cpu().numpy())
    np.testing.assert_allclose(predicted[0].detach().cpu().numpy(),truth[0],rtol=2e-8,atol=2e-10,
                               err_msg=str(dims))
    for got,ref in zip(predicted[1:],truth[1:]):
        np.testing.assert_array_equal(got.cpu().numpy(),ref)
    return truth


@torch.no_grad()
def run(*, original=False, wavelet_adapter=False, shared_heads=False):
    if shared_heads:
        from measured_shared_release import run as shared_run
        return shared_run()
    if not original and not wavelet_adapter:
        from measured_semantic_wiener import main as wiener_run
        return wiener_run()
    target = OUT if original else replay.HERE/"simulation_design_transfer_results"/"four_arm_selected"
    target.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    lock = cap.read_json(site.OUT/"site_frozen.json")
    assert cap.sha(site.OUT/"site_whiteners.npz")==lock["white_sha256"]
    assert cap.sha(prior.paired.transfer.ARCHIVE)==lock["archive"]
    with np.load(site.OUT/"site_whiteners.npz") as fp:
        white = dict(fp)
    image_folder = replay.HERE/"round_joint_results/constrained_rf/1701"
    img_plan = cap.read_json(image_folder/"results.json")
    assert cap.sha(prior.paired.LEDGER)==img_plan["ledger_sha256"]
    images = {(r["rx"],r["tx"],r["id"],r["rf_block"]):r["image_metrics"]
              for r in prior.paired.load_rows(image_folder/"events.jsonl") if r["known"]}
    if not original:
        from simulation_design_transfer import SharedHeads
        from simulation_frontend_transfer import payloads
        settings = target.parent/"selected.lock.json"
        spec = cap.read_json(settings)
        assert spec["seeds"]==list(replay.SEEDS)
        assert cap.sha(target.parent/"measured_three_band_adapter.pt")==spec["adapter_sha256"]
        assert cap.sha(replay.HERE/"measured_components/measured_mask_denoiser.pt")==spec["base_image_model_sha256"]
        candidates = target.parent/"trained_band_rounds.json"
        assert cap.sha(candidates)==spec["image_rounds_sha256"]
        predictions = cap.read_json(candidates)
        key_to_member = {(int(r["rx"][1:]),int(r["tx"][1:]),r["rf_start_0based"]):r["payload_member"]
                         for r in prior.paired.load_rows(replay.HERE/"capture_layout_missing_rounds.jsonl")}
        for (rx,tx,_,block), metrics in images.items():
            member = key_to_member.get((rx,tx,block))
            if member is not None:
                metrics["diffusion_obs16"] = predictions[member]
    history = {}
    with (site.OUT/"site_events.csv").open(newline="",encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["method"]=="local":
                history[r["id"],int(r["block"])] = (float(r["score"]),int(r["winner"]),r["accepted"]=="True")
    _, verifier = replay.plain.e.load_backbones()
    meta = prior.read_target_meta()
    downsample = tensor(resample(np.eye(256,dtype=complex),64,axis=1))
    events, limits = [], {}
    with ZipFile(prior.paired.transfer.ARCHIVE) as archive:
        streams, coarse = prior.Streams(archive), replay.RoundImages(archive)
        for rx in (5,6):
            cfg = lock["sites"][str(rx)]
            cut = cfg["cuts"]["local"]
            limits[str(rx)] = {str(sd):dict.fromkeys(replay.ARMS,cut) for sd in replay.SEEDS}
            gallery = prior.material(streams,cfg["gallery"])
            bgrows = [r for r in meta[rx] if r["role"]=="local" and r["tx"]==3 and r["block"] in cfg["fit_j3"]]
            assert len(bgrows)==28 and [r["tx"] for r in cfg["gallery"]]==[1]*5+[2]*5
            local = LocalMatcher(gallery,prior.material(streams,bgrows),cfg["view"],white)
            rows = [r for r in meta[rx] if r["role"] in ("test","extra_unknown") and r["tx"] in (1,2,5)]
            assert min(r["source"] for r in rows)>20
            for sd in replay.SEEDS:
                model = replay.FourArms(sd,gallery,verifier)
                if not original:
                    shared = SharedHeads(sd,gallery,model.full)
                for start in range(0,len(rows),64):
                    batch = rows[start:start+64]
                    x = prior.material(streams,batch)
                    rgb = coarse.coarse(batch)
                    raw,proj,_ = cap.native_features(x,PILOT,prior.base.BASIS)
                    wave = WaveformUpdate(x,raw,downsample)
                    assert torch.equal(wave(raw),wave.frames)
                    def rank(c):
                        return local.rank(wave(c))
                    base = rank(proj)
                    overrides = None
                    if not original:
                        subset = [i for i,r in enumerate(batch)
                                  if len(set(coarse.ledger[r["id"]]["frame_ids_receive_order"]))<55]
                        if subset:
                            z,is_partial=payloads(coarse,[batch[i] for i in subset])
                            assert is_partial.all()
                            _,common_rf=shared.draw(z,x[subset],rgb[subset],(raw[subset],proj[subset]),return_rf=True)
                            overrides=(subset,common_rf)
                    _, trace = model.full.receive(x,raw,proj,(model.support,model.background),model.bank,cut,base,
                        coarse_rgb=rgb,local_rank=rank,return_coefficients=True,generated_overrides=overrides)
                    kept = trace["coefficients"]
                    base_np = compare_reference(local,wave(proj),(rx,sd,"proj"))
                    candidate = compare_reference(local,wave(kept),(rx,sd,"kept"))
                    same = np.logical_and.reduce([a==b for a,b in zip(base_np,candidate)])
                    kept[~tensor(same)] = proj[~tensor(same)]
                    coeffs = {"direct":raw, **{k:v[:,1] for k,v in model.control_coefficients(x,rgb,raw).items()},
                              "full":kept}
                    for arm,coeff in coeffs.items():
                        score,win,unique = compare_reference(local,wave(coeff),(rx,sd,arm))
                        if arm=="full":
                            assert all(np.array_equal(a,b) for a,b in zip(base_np,(score,win,unique)))
                        review = np.ones(len(x),dtype=bool)
                        if arm=="full":
                            d2 = (model.review_features(raw)-model.centers[tensor(win)]).square().sum(1)
                            review = (d2<=model.full.receiver.review_limit).cpu().numpy()
                        changed = (coeff!=raw).flatten(1).any(1).tolist()
                        delivered = (coeff!=proj).flatten(1).any(1).tolist()
                        for j,r in enumerate(batch):
                            eligible = bool(unique[j] and review[j])
                            accepted = bool(eligible and score[j]>cut)
                            if arm=="direct":
                                val,ident,dec = history[r["id"],r["block"]]
                                assert abs(val-score[j])<1e-8 and (ident,dec)==(win[j]+1,accepted)
                            events.append(dict(rx=rx,tx=r["tx"],id=r["id"],block=r["block"],seed=sd,arm=arm,
                                score=float(score[j]),winner=int(win[j])+1,eligible=eligible,accepted=accepted,
                                before_review=bool(unique[j] and score[j]>cut),rf_changed=changed[j],
                                diffusion_generated=bool(trace["generated_changed"][j]) if arm=="full" else None,
                                diffusion_kept=delivered[j] if arm=="full" else None))
                            if not original:
                                events[-1]["payload_conditions_in_rf"] = arm=="full" and j in subset
                print("Verified",rx,sd,flush=True)
    keys = [(r["rx"],r["tx"],r["id"],r["block"],r["seed"],r["arm"]) for r in events]
    assert len(set(keys))==len(keys)==1816*2*4
    expected = cap.read_json(site.OUT/"excluding_tx_J4_image_methods.json")
    compare = lambda subset: replay.summarize(subset,images,limits,img_plan["image_mse_max"])
    summary = {str(sd):compare([r for r in events if r["seed"]==sd]) for sd in replay.SEEDS}
    for table in summary.values():
        for arm,m in replay.ARMS.items():
            assert table[arm]["image_pass"]==expected["methods"][m]["image_pass"]
        assert [table["direct"][k] for k in ("correct_accept","unknown_accept","joint")]==[990,0,821]
    # Pair each arm against direct on identical queries; count changes independently of the labels.
    baseline = {(r["id"],r["block"],r["seed"]):r for r in events if r["arm"]=="direct"}
    audit={}
    for sd in replay.SEEDS:
        audit[str(sd)]={}
        for arm in replay.ARMS:
            subset=[r for r in events if (r["seed"],r["arm"])==(sd,arm)]
            pairs=[(r,baseline[r["id"],r["block"],sd]) for r in subset]
            audit[str(sd)][arm]=dict(changed_coefficients=sum(r["rf_changed"] for r in subset),
                score_changed_over_1e_8=sum(abs(r["score"]-b["score"])>1e-8 for r,b in pairs),
                winner_changed=sum(r["winner"]!=b["winner"] for r,b in pairs),
                decision_changed=sum(r["accepted"]!=b["accepted"] for r,b in pairs),
                extra_review_reject=sum(r["before_review"] and not r["accepted"] for r in subset),
                generated=sum(bool(r["diffusion_generated"]) for r in subset),
                delivered_beyond_projection=sum(bool(r["diffusion_kept"]) for r in subset))
    if not original:
        reference = cap.read_json(OUT/"results.json")
        for sd,table in summary.items():
            earlier=reference["seed_results"][sd]
            assert all(table[arm]==earlier[arm] for arm in replay.ARMS if arm!="full")
            for k in ("image_pass","correct_accept","joint","psnr","ssim"):
                assert table["full"][k]>=earlier["full"][k],(sd,k)
            for k in ("unknown_accept","lpips"):
                assert table["full"][k]<=earlier["full"][k],(sd,k)
        with (OUT/"events.csv").open(newline="",encoding="utf8") as f:
            previous={(r["id"],r["block"],r["seed"],r["arm"]):r for r in csv.DictReader(f)}
        for r in events:
            p=previous[r["id"],str(r["block"]),str(r["seed"]),r["arm"]]
            assert r["winner"]==int(p["winner"]) and r["accepted"]==(p["accepted"]=="True")
    with (target/"events.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(events[0]))
        writer.writeheader()
        writer.writerows(events)
    by_receiver={str(rx):{str(sd):compare([r for r in events if (r["rx"],r["seed"])==(rx,sd)])
                          for sd in replay.SEEDS} for rx in (5,6)}
    result=dict(unique_legal=1254,unique_unknown=562,excluded_tx=4,unknown_tx=[5],measured_air_snr=None,
        image_psnr_cut=-10*np.log10(img_plan["image_mse_max"]),seed_results=summary,pooled=compare(events),
        by_receiver=by_receiver,thresholds=limits,audit=audit,site_lock_sha=cap.sha(site.OUT/"site_frozen.json"),
        image_ledger_sha=img_plan["ledger_sha256"],events_sha=cap.sha(target/"events.csv"))
    if not original:
        result["selected_settings_sha256"]=cap.sha(settings)
        result["image_branch"]=spec["image_branch"]
        result["payload_conditioned_queries_per_seed"]=sum(r["payload_conditions_in_rf"] for r in events if r["seed"]==1701)
    (target/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    versions=parser.add_mutually_exclusive_group()
    versions.add_argument("--original",action="store_true",help="Replay the earlier receiver-local measured design")
    versions.add_argument("--wavelet-adapter",action="store_true",help="Replay the independent measured image denoiser")
    versions.add_argument("--shared-heads",action="store_true",help="Replay the archived shared two-head receiver")
    with threadpool_limits(limits=1):
        run(**vars(parser.parse_args()))
