"""CSI-RFF sensitivity with twenty same-source pilot observations per fingerprint."""
import json

import numpy as np
import torch

from evaluate_paired import SNRS, csi_extractor, csi_fingerprint, rank_csi
from semantic import HERE, sweep
from snr_operating_point import preamble_distance_gate as gate
from snr_operating_point.pilot_review import load_reviewed


def multiple(link,group,snr,net):
    rx,ids,reg,queries,_ = group
    support, _, obs, _, _ = sweep.observe(link,group,snr,net)
    extract = csi_extractor(link)
    enrolled = [extract(support.bands).reshape(5,5,52)]
    packets = [extract(obs.bands)]
    base = 400000000 + rx*10000 + round(snr*10)*32
    for i in range(1,20):
        if i <= 3:
            sup = sweep.e.acquire(link,reg,ids[:5].repeat_interleave(5),rx,snr,base+24+i)[0]
            enrolled.append(extract(sup.bands).reshape(5,5,52))
        added = sweep.e.acquire(link,queries,ids.repeat_interleave(32),rx,snr,base+i)[0]
        packets.append(extract(added.bands))
    return rank_csi(csi_fingerprint(torch.cat(enrolled,1)),csi_fingerprint(torch.stack(packets,1)))


@torch.no_grad()
def main():
    sweep.e.seed(72)
    net = load_reviewed(1701)
    link, groups = sweep.encode_groups(sweep.fit_groups(),net)
    cuts = []
    for group in groups:
        scores = multiple(link,group,7.9,net)
        unknown = scores["score"][160:][scores["valid"][160:]]
        cuts.append(unknown.topk(6).values[-1].item())
    threshold = max(cuts)
    pics, _ = gate.new_images()
    link,groups = gate.simulated_groups(net,range(33000,33016),350000,2026121503,pics)
    rows = []
    exports = []
    for snr in SNRS:
        for group in groups:
            rx,ids,_,_,truth = group
            scores = multiple(link,group,snr,net)
            _,_,obs,_,_ = sweep.observe(link,group,snr,net)
            image = net.codec.decode(sweep.e.inverse(obs.bands[:160,0]))
            good = (image-truth).square().mean((1,2,3))<=sweep.original.CUT
            passed = scores["valid"] & (scores["score"]>threshold)
            right = passed[:160] & (scores["winner"][:160]==sweep.LABELS)
            rows.append(dict(rx=rx,snr=snr,legal=160,unknown=256,tar=int(right.sum()),
                             far=int(passed[160:].sum()),image=int(good.sum()),joint=int((right&good).sum()),
                             rf_only=int((right&~good).sum()),image_only=int((good&~right).sum())))
            exports.append(np.column_stack([np.full(416,snr),np.full(416,rx),np.arange(416),
                                            ids[scores["winner"].long()].cpu(),scores["score"].cpu(),passed.cpu()]))
        print("20-measurement CSI",snr,flush=True)
    np.savez_compressed(HERE/"multiple_csi_packets.npz", columns=["snr","rx","query_index_in_batch",
                        "winning_id","score","accepted"],records=np.concatenate(exports))
    (HERE/"multiple_csi.json").write_text(json.dumps(dict(cut=threshold,per_calibration_rx=cuts,rows=rows),indent=2))


if __name__=="__main__":
    main()
