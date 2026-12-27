"""Frozen RGB decoder for matching, fully reassembled application payloads."""
import json
from pathlib import Path
import numpy as np
import torch
from .encoder import MODEL_CONFIG_PATH,sha256_file,inverse_complex_mapping
from .model import LatentDecoder

class FrozenPayloadDecoder:
    def __init__(self,checkpoint:Path,device='cuda'):
        cfg=json.loads(MODEL_CONFIG_PATH.read_text(encoding='utf-8'))
        self.checkpoint_sha256=sha256_file(checkpoint)
        if self.checkpoint_sha256!=cfg['checkpoint_sha256'] or cfg.get('decoder',{}).get('out_ch')!=3:
            raise ValueError('Matching RGB checkpoint/config required')
        self.device=torch.device(device)
        self.model=LatentDecoder()
        try:state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        except TypeError:state=torch.load(checkpoint,map_location='cpu') # checksum verified before old-JetPack fallback
        self.model.load_state_dict({k[8:]:v for k,v in state.items() if k.startswith('decoder.')},strict=True)
        self.model.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def decode(self,payload):
        if isinstance(payload,(bytes,bytearray,memoryview)):
            if len(payload)!=65536:raise ValueError('Expected one complete 65536-byte RGB-model payload')
            payload=np.frombuffer(payload,dtype='<c8')
        latent=torch.from_numpy(inverse_complex_mapping(payload)).unsqueeze(0).to(self.device)
        if not torch.isfinite(latent).all():raise ValueError('Payload contains NaN/Inf')
        # h=1 describes the digital application domain, NOT measured RF CSI.
        prediction=self.model(torch.cat([latent,torch.ones_like(latent)],dim=1))
        return prediction[0].cpu().numpy()
