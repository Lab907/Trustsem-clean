"""Replay image and RF readouts on the same 8 dB events before applying score gates."""
import json
import math
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from replay import J, OUT, get_data, load_selected, sweep
from adapt import load_models
from commin import Degradation, draw
from fingerprint_readout import ComplexInputID, ImageReadout, payload_features
from iq_check import paired, score_record
from evaluate_yin import packet
from semantic_guidance import Models, guo
from semantic_preamble_comparison import DEST, guided_rf
from train import DEV, EnvelopeDDPM, PilotFrontend, iq as pilot_iq, latent

def weights(path):
    return torch.load(path,map_location=DEV,weights_only=True)

@torch.no_grad()
def main(calibration_only=False):
    sweep.e.seed(41219)
    trust=load_selected(1701)
    models,_,pilot_scale=load_models()
    models.requires_grad_(False)
    guo_model=Models().to(DEV)
    guo_model.load_state_dict(weights(J/"semantic_guidance/weights.pt"))
    inn=Degradation().to(DEV)
    inn.load_state_dict(weights(J/"composed_receivers/commin/inn.pt"))
    iq=weights(J/"iq_weights.pt")
    ident=ComplexInputID().to(DEV)
    ident.load_state_dict(iq["identity"])
    augment=EnvelopeDDPM().to(DEV)
    augment.load_state_dict(iq["aug"])
    rf_params=weights(DEST/"weights.pt")
    rf_inn=Degradation(8).to(DEV)
    rf_inn.load_state_dict(rf_params["inn"])
    read=ImageReadout().to(DEV)
    read.load_state_dict(weights(J/"fingerprint_readout/readout.pt"))
    for model in (guo_model,inn,ident,read,rf_inn,augment):
        model.eval().requires_grad_(False)
    lp=None if calibration_only else sweep.e.lpips_model()
    link,groups,sources=get_data("development" if calibration_only else "test",trust)
    front=PilotFrontend(link.pilot)
    output=defaultdict(list)
    packets=defaultdict(list)
    chosen=json.loads((J/"composed_receivers/commin/selection.json").read_text())
    assert json.loads((J/"semantic_guidance/development.json").read_text())["selected"]["Guo"]["payload"]=="8x2"
    rf_choices=json.loads((J/"composed_receivers/direct_preamble_matching/selection.json").read_text())["chosen"]
    mscbam_metric=json.loads((J/"iq_choice.json").read_text())["selected"]
    indices=range(4,8) if calibration_only else range(len(groups))
    for index in indices:
        rx,ids,support,query,truth=groups[index]
        seed=sweep.sampling_seed(rx,8,1701)
        nonce=6000000+1000*rx+16
        sup,_=sweep.e.acquire(link,support,ids[:5].repeat_interleave(5),rx,8,nonce)
        bg=trust.enrollment_background(sup,link.estimator.raw)
        enrolled,_,enrolled_level=front.observations(link.estimator.raw)
        obs,_=sweep.e.acquire(link,query,ids.repeat_interleave(32),rx,8,nonce+1)
        raw=link.estimator.raw
        pre,y,level=front.observations(raw)
        n=len(truth)
        if not calibration_only:
            eq=front.equalize(y[:n],front.channel(pre[:n]),level[:n])
            answer=trust.receive(obs,sup.bands,ids[:5].tolist(),8,seed,bg,diagnostics=True)
            ims={"Guo":guo(guo_model,"payload",latent(eq),level[:n].clamp(.012,6),8,2,seed),
                 "CommIN":draw(models["decoder"](eq),level[:n],models,inn,chosen["steps"],chosen["strength"],seed),
                 "MSCBAM":read(payload_features(ident,iq["input_scale"],front,raw)[:n]),
                 "TrustSem":answer["image"][:n]}
        signals=pilot_iq(torch.cat((enrolled,pre)),front)
        levels=torch.cat((enrolled_level,level))
        guo_config,guo_metric=rf_choices["Guo"]
        restored=guo(guo_model,"preamble",signals/guo_model.rf_scale,
                     (levels/(math.sqrt(2)*guo_model.rf_scale)).clamp(.012,6),*guo_config,seed+1).flatten(1)
        matrices={"Guo":paired.match(restored[:25],restored[25:])[guo_metric]}
        commin_config,commin_metric=rf_choices["CommIN"]
        restored=guided_rf(signals/pilot_scale,(levels/math.sqrt(2)/pilot_scale).clamp(.012,6),
                           models["rf_prior"],rf_inn,*commin_config,rf_params["limit"],seed+1).flatten(1)
        matrices["CommIN"]=paired.match(restored[:25],restored[25:])[commin_metric]
        features=ident(signals/iq["input_scale"])
        changes=augment.draw(500,torch.Generator(device=DEV).manual_seed(seed+2)).reshape(25,20,52)
        generated=F.normalize(features[:25,None]+changes*iq["std"],dim=-1)
        gallery=torch.cat((features[:25,None],generated),1).reshape(5,105,52)
        matrices["MSCBAM"]=paired.match(gallery,features[25:])[mscbam_metric]
        ranks={m:score_record(scores,ids,torch.isfinite(scores).all(1)) for m,scores in matrices.items()}
        if calibration_only:
            source=sources[index*37+5:(index+1)*37]
            for method,rank in ranks.items():
                records=packet(rx,ids,source,rank,None,truth)
                assert (records["image_ok"]>=0).sum()==160
                packets[method].append(records[records["image_ok"]>=0][["rx","tx","source","winner","valid","score"]].copy())
            continue
        ranks["TrustSem"]=dict(score=answer["score"].cpu().numpy(),winner=ids[answer["winner_index"].long()].cpu().numpy(),
                               valid=answer["valid"].cpu().numpy())
        dist=answer["review_distance_squared"]
        packets["distance_squared"].append(dist.cpu().numpy())
        torch.testing.assert_close(answer["accepted"],answer["accepted_before_review"] & (dist<=trust.review_limit))
        for method,image in ims.items():
            source=sources[index*37+5:(index+1)*37]
            packets[method].append(packet(rx,ids,source,ranks[method],image,truth))
            for key,val in sweep.e.quality(lp,image,truth).items():
                output[f"{method}_{key}"].append(val.cpu().numpy())
    fresh={k:np.concatenate(v) for k,v in packets.items()}
    if calibration_only:
        return fresh
    combined={k:np.concatenate(v) for k,v in output.items()}
    for name in ims:
        if name in ("Guo","CommIN"):
            rec=np.load(J/f"composed_receivers/direct_preamble_matching/{name}_8.npz")["packets"]
        elif name=="MSCBAM":
            rec=np.load(J/"fingerprint_readout/rf_8.npz")["rf"]
        else:
            rec=np.load(J/"packets_8.npz")["TrustSem"]
        np.testing.assert_array_equal(combined[name+"_mse"]<=sweep.original.CUT,rec["image_ok"][rec["image_ok"]>=0]==1)
        curr=fresh[name]
        for k in ("rx","tx","source","winner","image_ok"):
            np.testing.assert_array_equal(curr[k],rec[k],err_msg=name+" "+k)
        np.testing.assert_allclose(curr["score"],rec["score"],rtol=1e-6,atol=1e-6,err_msg=name)
        valid=curr["valid"]
        if name=="TrustSem":
            np.testing.assert_array_equal(valid,np.load(OUT/"test_8_2_7.npz")["valid"])
            valid=valid & (fresh["distance_squared"]<=trust.review_limit)
        np.testing.assert_array_equal(valid,rec["valid"],err_msg=name)
    np.savez_compressed(OUT/"four_methods_8db.npz",**fresh)
    np.savez_compressed(OUT/"quality8.npz",**combined)
    print("Verified image readouts, RF scores, winning identities and validity for all four methods.", flush=True)

if __name__=="__main__":
    main()
