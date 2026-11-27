"""Frozen four-channel Ext2 + C3 X×S baseline."""

import numpy as np

from .dsp import HOP, RATE
from .stream import Ext2XS

__all__ = ["Ext2XS", "HOP", "RATE", "enhance"]


def enhance(pcm):
    """Return the aligned mono waveform from a finite real array of shape (4, samples)."""
    pcm = np.asarray(pcm)
    if pcm.ndim != 2 or pcm.shape[0] != 4 or np.iscomplexobj(pcm):
        raise ValueError("expected real PCM of shape (4, samples)")
    pcm = pcm.astype(np.float64, copy=False)
    if not np.isfinite(pcm).all():
        raise ValueError("PCM contains a non-finite sample")
    length = pcm.shape[1]
    if not length:
        return np.empty(0, dtype=np.float64)
    padding = (-length) % HOP
    padded = np.pad(pcm, ((0, 0), (0, padding + HOP)))
    stream = Ext2XS()
    rendered = np.empty(padded.shape[1], dtype=np.float64)
    for frame, start in enumerate(range(0, padded.shape[1], HOP)):
        rendered[start:start + HOP] = stream.process_hop(frame, padded[:, start:start + HOP])
    return rendered[HOP:HOP + length].copy()
