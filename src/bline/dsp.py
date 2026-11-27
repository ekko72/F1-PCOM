"""Waveform and filter primitives from the frozen Ext2 mainline."""

import numpy as np

RATE, FFT, HOP = 16000, 512, 256
FREQ = np.fft.rfftfreq(FFT, 1 / RATE)
WINDOW = np.hanning(FFT + 1)[:-1] ** .5
FLOOR = 1e-10
SPP_PRIOR_SNR = 10 ** 1.5
PRIOR = np.full(4, .25)


def outer(z):
    return z[...,None]*z[...,None,:].conj()


def adj(a):
    return a.swapaxes(-1,-2).conj()


def psd(a):
    v,u=np.linalg.eigh((a+adj(a))*.5)
    return (u*np.maximum(v,0)[...,None,:])@adj(u)


def prior_weights(prior, mask):
    base = prior * mask
    mass = base.sum(-1, keepdims=True)
    return np.divide(base, mass, out=np.zeros_like(base), where=mass>0)


def ext_solve(m, n, mask):
    """Re-evaluate the frozen Ext2 solve with explicitly supplied M and N."""
    out = np.zeros_like(n)
    for t, live in enumerate(mask):
        ids = np.flatnonzero(live)
        if not len(ids):
            continue
        ix = np.ix_(np.arange(n.shape[1]), ids, ids)
        nn = n[t][ix]
        s = psd(m[t][ix]-nn)
        eig = np.linalg.eigvalsh(nn)
        val = np.maximum(.01*np.trace(nn, axis1=-2, axis2=-1).real/len(ids) + FLOOR,
                         (eig[:, -1]-30*eig[:, 0])/29)
        rn = nn + val[:, None, None]*np.eye(len(ids))
        out[t][ix] = np.linalg.solve(s+rn, s)
    return out
