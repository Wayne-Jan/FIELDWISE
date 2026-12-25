"""Frozen TESSERA v2 Nano encoder. Pixels without usable optical data retain a NaN row."""
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import DIM, WEIGHTS_SHA256


@dataclass
class ModelPaths:
    """Folder of the official student module and path to student_nano.pt."""
    tessera_code: Path
    tessera_weights: Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


class Encoder:
    def __init__(self, paths, device='cpu', batch=1024):
        self.device, self.batch = torch.device(device), batch
        self.weights_sha256 = sha(paths.tessera_weights)
        if self.weights_sha256 != WEIGHTS_SHA256:
            raise ValueError('Expected the TESSERA v2 Nano checkpoint used by FieldWise v8.2')
        sys.path.insert(0, str(paths.tessera_code))
        try:
            from model import load_model
            from infer import encode_pixels
        finally:
            sys.path.pop(0)
        self.net = load_model(str(paths.tessera_weights), self.device).eval()
        self.net.requires_grad_(False)
        self._encode_pixels, self.dim = encode_pixels, int(self.net.repr_dim)
        if self.dim != DIM:
            raise ValueError(f'Expected {DIM} TESSERA features, got {self.dim}')

    @torch.inference_mode()
    def encode(self, v):
        out = np.full((len(v['positions']), self.dim), np.nan, np.float32)
        keep = np.flatnonzero(v['has_observation'])
        if not len(keep):
            return out
        kw = {}
        for name in ('asc', 'desc'):
            b = v[f's1_{name}_bands']
            kw[f's1_{name}_bands'] = b[keep] if b.shape[1] else None
            kw[f's1_{name}_doys'] = v[f's1_{name}_doys'] if b.shape[1] else None
        out[keep] = self._encode_pixels(self.net, v['s2_bands'][keep], v['s2_doys'], s2_masks=v['s2_masks'][keep],
                                   device=self.device, batch_pixels=self.batch, **kw)
        return out
