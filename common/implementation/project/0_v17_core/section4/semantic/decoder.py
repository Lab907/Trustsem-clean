"""Frozen grayscale/RGB application-payload decoder. Batch 20260919-215256.

Wire evidence: encoder.py in the sibling grey/color transmitter packages.
Network evidence: model.py + strict decoder.* weights. No RF input or training.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from section4.ingest.artifacts import file_hash,read_json


class ResBlock(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(channels,channels,3,padding=1),nn.SiLU(),nn.Conv2d(channels,channels,3,padding=1))
    def forward(self,x):return x+self.net(x)


class LatentDecoder(nn.Module):
    def __init__(self,out_ch):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(32,256,3,padding=1),nn.SiLU(),
            ResBlock(256),ResBlock(256),ResBlock(256),ResBlock(256),
            nn.Conv2d(256,out_ch,3,padding=1),nn.Sigmoid())
    def forward(self,x):return self.body(x)


@dataclass
class DecodedPayload:
    image: np.ndarray
    normalized_latent: np.ndarray
    latent_valid_mask: np.ndarray
    metadata: dict


def unpack_payload(values,valid_mask=None,missing_policy='error'):
    """65536 bytes -> [16,32,32] using channel pairs, NOT flat real/imag reshape.

    Each float32 component is usable only if all four of its bytes are present.
    Missing components are zeroed in the *derived* latent only after opt-in.
    """
    if isinstance(values,(bytes,bytearray,memoryview)):
        raw=np.frombuffer(values,dtype=np.uint8)
    else:
        raw=np.asarray(values)
    if raw.dtype!=np.uint8 or raw.shape!=(65536,):raise ValueError('expected exactly 65536 uint8 payload bytes after header removal')
    mask=np.ones(65536,dtype=bool) if valid_mask is None else np.asarray(valid_mask)
    if mask.dtype!=np.bool_ or mask.shape!=raw.shape:raise ValueError('byte valid_mask must be bool[65536]')
    if missing_policy not in ('error','zero'):raise ValueError('missing_policy must be error or zero')
    if missing_policy=='error' and not mask.all():raise ValueError('incomplete payload; merge valid rounds or explicitly request zero-fill diagnostic')
    components=np.ascontiguousarray(raw).view('<f4').reshape(8,32,32,2).copy()
    component_mask=mask.reshape(8,32,32,2,4).all(axis=-1)
    if not np.isfinite(components[component_mask]).all():raise ValueError('received payload contains nonfinite float32 values')
    components[~component_mask]=0
    latent=np.empty((16,32,32),dtype=np.float32);latent_mask=np.empty_like(latent,dtype=bool)
    latent[0::2]=components[...,0]*np.sqrt(np.float32(2))
    latent[1::2]=components[...,1]*np.sqrt(np.float32(2))
    latent_mask[0::2]=component_mask[...,0];latent_mask[1::2]=component_mask[...,1]
    if not np.isfinite(latent).all():raise ValueError('latent overflow while reversing complex mapping')
    latent.flags.writeable=latent_mask.flags.writeable=False
    return latent,latent_mask


class FrozenPayloadDecoder:
    def __init__(self,checkpoint,model_config,expected_sha256,profile,device='cpu'):
        if profile not in ('grey','rgb'):raise ValueError('explicit grey/rgb model profile required')
        cfg=read_json(model_config);path=Path(checkpoint).resolve(strict=True)
        actual=file_hash(path)
        if actual!=expected_sha256 or actual!=cfg['checkpoint_sha256']:raise ValueError('checkpoint SHA256 does not match selected transmitter profile')
        self.out_ch=1 if profile=='grey' else 3
        if cfg['encoder']['in_ch']!=self.out_ch or cfg['encoder']['output_shape']!=[16,32,32]:raise ValueError('encoder/decoder profile mismatch')
        if cfg.get('payload_wire_bytes')!=65536 or cfg.get('flatten_order')!='C:[pair,y,x]':raise ValueError('unsupported transmitter wire layout')
        if cfg.get('complex_mapping')!='(normalized[2m]+1j*normalized[2m+1])/sqrt(2)':raise ValueError('unsupported complex channel mapping')
        if device.startswith('cuda') and not torch.cuda.is_available():raise ValueError('CUDA unavailable; select cpu')
        self.device=torch.device(device)
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['encoder.net.0.weight'].shape[1]!=self.out_ch or state['decoder.body.6.weight'].shape[0]!=self.out_ch:raise ValueError('checkpoint channel count mismatch')
        self.model=LatentDecoder(self.out_ch)
        decoder_state={k[len('decoder.'):]:v for k,v in state.items() if k.startswith('decoder.')}
        self.model.load_state_dict(decoder_state,strict=True)
        self.model.eval().requires_grad_(False).to(self.device)
        self.profile=profile;self.checkpoint_sha256=actual
        self.provenance=dict(profile=profile,checkpoint=str(path),checkpoint_sha256=actual,
            model_config=str(Path(model_config).resolve()),model_config_sha256=file_hash(model_config),
            decoder_architecture='Conv32->256, SiLU, four residual blocks, Conv256->out, sigmoid',
            latent_shape=[16,32,32],output_shape=[self.out_ch,32,32],
            mapping='sqrt(2)*real/imag -> alternating latent channels; C:[pair,y,x]',
            channel_side_input='ones in digital application domain; not measured RF CSI',
            scale_handling='decode normalized latent directly; no re-normalization or raw RMS multiplication',
            checkpoint_origin='existing transmitter full state_dict; strict matching decoder.*; no training')

    def decode_latent(self,normalized_latent):
        value=np.asarray(normalized_latent)
        if value.shape!=(16,32,32) or value.dtype!=np.float32 or not np.isfinite(value).all():raise ValueError('finite float32[16,32,32] normalized latent required')
        tensor=torch.from_numpy(np.array(value,copy=True)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            prediction=self.model(torch.cat([tensor,torch.ones_like(tensor)],dim=1))
        image=prediction[0].cpu().numpy().copy()
        if image.shape!=(self.out_ch,32,32) or not np.isfinite(image).all():raise ValueError('invalid decoder output')
        image.flags.writeable=False
        return image

    def decode(self,values,valid_mask=None,missing_policy='error',model_binding='unconfirmed_candidate'):
        if model_binding not in ('user_confirmed','sender_manifest_confirmed','unconfirmed_candidate'):
            raise ValueError('explicit model binding status required')
        latent,mask=unpack_payload(values,valid_mask,missing_policy)
        image=self.decode_latent(latent)
        raw=bytes(values) if not isinstance(values,np.ndarray) else values.tobytes()
        metadata=dict(self.provenance,model_binding=model_binding,complete_payload=bool(mask.all()),
            valid_latent_components=int(mask.sum()),total_latent_components=mask.size,
            missing_policy=missing_policy,crc_status='offline_unavailable',
            layout_sha256=hashlib.sha256(raw).hexdigest(),
            payload_sha256=hashlib.sha256(raw).hexdigest() if mask.all() else None,
            output_status='reconstruction' if mask.all() and model_binding!='unconfirmed_candidate' else 'diagnostic_reconstruction',
            source_reference_status='unknown; no ground truth image attached',
            rf_preamble_intervention_supported=False)
        return DecodedPayload(image,latent,mask,metadata)


def decode_attempts(decoder,attempts,missing_policy='error',model_binding='unconfirmed_candidate'):
    from section4.ingest.api import merge_payload_rounds
    layout,provenance=merge_payload_rounds(attempts,fill_policy='zero')
    result=decoder.decode(layout.values,layout.valid_mask,missing_policy,model_binding)
    result.metadata.update(attempt_ids=[r.attempt_id for r in attempts],valid_payload_bytes=int(layout.valid_mask.sum()),
        received_fragment_occurrences=len([r for r in provenance if 'frame_id' in r]),
        image_index_scope='receiver_session_local',round_merge_provenance=provenance)
    return result
