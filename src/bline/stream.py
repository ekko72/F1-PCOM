"""Bounded-state streaming implementation of the frozen Ext2 extension."""

from itertools import combinations

import numpy as np

from .consensus import Consensus
from .dsp import FFT, FLOOR, FREQ, HOP, PRIOR, RATE, SPP_PRIOR_SNR, WINDOW, ext_solve, prior_weights


class Ext2Phase:
    """Frame recurrence from external_baselines.present_frames and align_phase."""

    def __init__(self, ports):
        self.run = np.zeros(ports,int)
        self.last = None
        self.band = (FREQ>=300)&(FREQ<=4000)
        self.i,self.j = np.array(tuple(combinations(range(ports),2))).T
        self.grid = np.arange(-24,25,dtype=float)
        self.dictionary = np.exp(2j*np.pi*FREQ[self.band,None]*self.grid[None]/RATE)
        self.decay = np.exp(-HOP/RATE/.20)
        self.cross = np.zeros((len(self.i), self.band.sum()),complex)
        self.lag = np.zeros(ports)

    def step(self, mix):
        audible = np.max(abs(mix),axis=0)>1e-8
        self.run = np.where(audible,self.run+1,0)
        last = audible if self.last is None else self.last
        present = audible & (last | (self.run>=4))
        i,j = self.i,self.j
        joint = present[i] & present[j]
        if joint.any():
            persisted = last[i] & last[j]
            products = (mix[self.band][:,i]*mix[self.band][:,j].conj()).T
            self.cross = np.where((joint&persisted)[:,None],
                                  self.decay*self.cross+(1.-self.decay)*products,products)
            phat = self.cross[joint]/np.maximum(abs(self.cross[joint]),FLOOR)
            corr = (phat@self.dictionary).real
            delay = self.grid[np.argmax(corr,axis=1)]
            conf = np.sqrt(np.maximum(corr.max(-1)/self.band.sum(),.03))
            a = np.zeros((len(conf)+1,len(present)))
            a[np.arange(len(conf)),i[joint]] = conf
            a[np.arange(len(conf)),j[joint]] = -conf
            common = present&last
            common = common if common.any() else present
            a[-1,common] = 1/common.sum()
            self.lag[present] = np.linalg.lstsq(a[:,present],np.r_[conf*delay,self.lag[common].mean()],
                                                 rcond=None)[0]
        phase = np.exp(-2j*np.pi*FREQ[:,None]*self.lag/RATE)
        phase[[0,-1]] = 1.
        self.last = present
        return present,phase


class SppState:
    """The original Ext2 covariance update, one frame at a time."""

    def __init__(self):
        self.m = None

    def step(self, mix, active):
        seen = mix*active
        x = seen[..., :,None]*seen[...,None,:].conj()
        inst = x.diagonal(axis1=-2,axis2=-1).real
        if self.m is None:
            self.m = x.copy()
            self.n_num = x.copy()
            self.n_mass = np.ones(mix.shape[0])
            self.noise_diag = np.maximum(inst,FLOOR)
            self.spp_smooth = np.full(mix.shape[0],.5)
        if active.any():
            normalized = (inst[:,active]/self.noise_diag[:,active]).mean(-1)
            snr = SPP_PRIOR_SNR
            ratio = np.exp(np.minimum(normalized*snr/(1+snr),60))
            likelihood = ratio/(1+snr)
            spp = likelihood/(1+likelihood)
        else:
            spp = np.zeros(mix.shape[0])
        self.spp_smooth = .9*self.spp_smooth+.1*spp
        spp = np.minimum(spp,np.where(self.spp_smooth>.99,.99,1.))
        gain = 1-spp
        self.n_num = .90*self.n_num+.10*x*gain[:,None,None]
        self.n_mass = .90*self.n_mass+.10*gain
        n = self.n_num/np.maximum(self.n_mass,FLOOR)[:,None,None]
        self.noise_diag = np.maximum(n.diagonal(axis1=-2,axis2=-1).real,FLOOR)
        self.m = .90*self.m+.10*x
        return self.m,n


class Ext2XS:
    """Streaming entry point measured by the benchmark."""

    def __init__(self):
        ports = len(PRIOR)
        self.c3 = Consensus(ports)
        self.coord = Ext2Phase(ports)
        self.spp = SppState()
        self.buffer = np.zeros((ports,FFT))
        self.tail = np.zeros(HOP)
        self.norm = np.maximum(WINDOW[:HOP]**2+WINDOW[HOP:]**2,1e-12)
        self.active = self.ext_present = self.phase = self.field = None

    def process_hop(self, t, pcm):
        self.buffer[:,:HOP] = self.buffer[:,HOP:]
        self.buffer[:,HOP:] = pcm
        mix = np.fft.rfft(self.buffer*WINDOW).T
        accept,_,present,_,_,_ = self.c3.step(t,mix)
        active = present & (accept>=.5)
        if not active.any():
            active = present if present.any() else np.ones_like(present)
        self.active = active
        self.ext_present,self.phase = self.coord.step(mix)
        m,n = self.spp.step(mix,active)
        bank = ext_solve(m[None],n[None],active[None])[0]
        weights = prior_weights(PRIOR,active[None])[0]
        self.field = np.einsum("fij,fj->fi",bank,weights[None,:]*self.phase)
        y = np.einsum("fi,fi->f",mix,self.field.conj())
        block = np.fft.irfft(y,n=FFT)*WINDOW
        result = (self.tail+block[:HOP])/self.norm
        self.tail = block[HOP:].copy()
        return result
