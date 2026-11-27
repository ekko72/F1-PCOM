"""The streaming C3 V2.1 consensus recurrence with local DSP dependencies."""

from collections import deque
from itertools import combinations

import numpy as np

from .dsp import FREQ, HOP, RATE, outer

ALL = (FREQ >= 150) & (FREQ <= 7000)
PBAND = (FREQ >= 300) & (FREQ <= 3500)
EMA64 = np.exp(-HOP / RATE / .064)
GAIN_EX, GAIN_PH = (1. - np.exp(-HOP / RATE / x) for x in (.8, .64))
RAMP = (1.0 - np.cos(np.pi * np.arange(1, 4) / 3.0)) / 2.0


def _band_coh_matrix(cov):
    """Energy-weighted pairwise magnitude-squared coherence matrix (T, 4, 4)."""
    diag = np.maximum(np.diagonal(cov, axis1=-2, axis2=-1).real, 1e-24)
    mass = np.sqrt(diag[..., :, None] * diag[..., None, :])
    msc = np.minimum(np.abs(cov) ** 2 / np.maximum(mass ** 2, 1e-30), 1.0)
    num = np.sum(msc * mass, axis=1)
    den = np.maximum(np.sum(mass, axis=1), 1e-30)
    return num / den


def _fresh_pair_coh(spec_win, k, peers):
    """3-frame fresh energy-weighted MSC between mic k and peers."""
    x = spec_win[..., k]
    y = spec_win[..., peers]
    px = np.sum(np.abs(x) ** 2, axis=0)[:, None]
    py = np.sum(np.abs(y) ** 2, axis=0)
    cp = np.abs(np.einsum('tf,tfm->fm', x, y.conj())) ** 2
    mass = np.sqrt(px * py)
    val = np.minimum(cp / np.maximum(mass ** 2, 1e-30), 1.0)
    return np.sum(val * mass, axis=0) / np.maximum(np.sum(mass, axis=0), 1e-30)


def _fresh_phase_rho(spec_win_pb, ph_base, k, peers):
    """3-frame fresh phase-consistent coherence between mic k and peers against frozen template."""
    x = spec_win_pb[..., k]          # (W, F_pb)
    y = spec_win_pb[..., peers]      # (W, F_pb, P)
    px = np.mean(np.abs(x) ** 2, axis=0)[:, None]
    py = np.mean(np.abs(y) ** 2, axis=0)
    cross = np.mean(x[:, :, None] * y.conj(), axis=0)  # (F_pb, P)
    u = ph_base[:, k, peers]
    u = u / np.maximum(np.abs(u), 1e-20)
    mass = np.sqrt(np.maximum(px * py, 1e-30))
    proj = np.real(cross * u.conj())
    return np.sum(proj, axis=0) / np.maximum(np.sum(mass, axis=0), 1e-24)


def lfilter_step(old, current, a):
    old = current if old is None else old
    return (1.-a)*current + a*old


class Consensus:
    """Frame recursion of consensus_m.run_consensus with collect=False."""
    def __init__(self, ports):
        self.state = np.ones(ports)
        self.held = np.zeros(ports, bool)
        self.active_ex = self.held.copy()
        self.active_ph = self.held.copy()
        self.confirmed = np.zeros(ports, int)
        self.last_silent = np.full(ports, -1, int)
        self.fresh = np.ones(ports, bool)
        self.anchor_exc = np.zeros(ports)
        self.short = self.cov_all = self.cov_pb = self.ph_base = None
        self.ring = deque(maxlen=3)
        self.power_ring = deque(maxlen=3)
        self.fade_age = np.full(ports, len(RAMP), int)
        self.quiet_flags = np.zeros(ports, bool)

    def step(self, t, x):
        p = abs(x)**2
        silent = p.max(0) <= 1e-18
        quiet = silent.all()
        exact = silent & ~quiet
        power = p[ALL].mean(0)
        self.ring.append(x)
        self.power_ring.append(power)
        self.short = lfilter_step(self.short, power, EMA64)
        level = 10*np.log10(np.maximum(self.short, 1e-12))
        full = outer(x[ALL])
        pb = outer(x[PBAND])
        self.cov_all = lfilter_step(self.cov_all, full, EMA64)
        self.cov_pb = lfilter_step(self.cov_pb, pb, EMA64)
        if self.ph_base is None:
            self.ph_base = self.cov_pb.copy()
        coh = _band_coh_matrix(self.cov_all[None])[0]
        self.held |= exact
        self.last_silent[exact | quiet] = t
        hard = np.zeros(len(level), bool)
        if quiet:
            self.confirmed.fill(0)
            flags = self.quiet_flags
        else:
            hard = self.step_states(t, exact, level, coh, pb)
            flags = self.active_ex | self.active_ph
        present = ~(self.held | exact)
        safe = present & ~flags
        self.fade_age[hard] = 0
        self.fade_age[self.held] = len(RAMP)
        fade = self.fade_age < len(RAMP)
        ramp = np.ones(len(level))
        ramp[fade] = RAMP[self.fade_age[fade]]
        self.fade_age[fade] += 1
        return self.state, np.minimum(self.state, ramp), present, safe, hard, ramp

    def step_states(self, t, exact, level, coh, pb):
        n = len(level)
        audible = np.flatnonzero(~exact)
        reset = self.fresh & ~exact
        ph_base = self.ph_base
        diag = np.maximum(self.cov_pb.diagonal(axis1=-2, axis2=-1).real, 1e-24)
        pair_mass = np.sqrt(diag[:, :, None] * diag[:, None, :])
        unit = ph_base/np.maximum(abs(ph_base), 1e-20)
        rho = np.sum(np.real(self.cov_pb*unit.conj()), axis=0)/np.maximum(pair_mass.sum(0), 1e-24)
        if len(audible) >= 2:
            floor = float(np.sort(level[audible])[1])
            relative = level - floor
        else:
            floor = float(level[audible[0]]) if len(audible) else -120.
            relative = np.zeros(n)
        jump = np.maximum(0., relative-np.maximum(0., self.anchor_exc))
        candidate = list(combinations(audible, 2))
        best = max(candidate, key=lambda p: (.5*float(coh[p]) + .5*max(0., float(rho[p]))
                                             - .6*(jump[p[0]]+jump[p[1]])/10.)) if candidate else None
        target = np.ones(n)
        target[exact] = 0.
        suspect = np.zeros(n, bool)
        reference = floor
        if best is not None:
            i, j = best
            cstar, rstar = float(coh[best]), float(rho[best])
            reference = max(.5 * (level[i]+level[j]), floor)
            self.anchor_exc[reset] = level[reset]-reference
            if t >= 12:
                for k in audible:
                    ck = cstar if k in best else .5*(coh[k, i] + coh[k, j])
                    rk = rstar if k in best else .5*(rho[k, i] + rho[k, j])
                    exc = level[k]-reference
                    rise = exc-self.anchor_exc[k]
                    dcoh = max(0., cstar-ck)
                    if not self.held[k] and not self.fresh[k]:
                        begin = exc >= 4. and rise >= 2.5 and (dcoh >= .15 or exc >= 6.)
                        stay = exc >= 2.5 and rise >= 1.
                        self.active_ex[k] = stay if self.active_ex[k] else begin
                    else:
                        self.active_ex[k] = False
                    if t >= 18 and k not in best and not self.held[k] and not self.fresh[k]:
                        other = [p for p in audible if p != k and not self.held[p]]
                        rmax = max((float(rho[k, p]) for p in other), default=rk)
                        suspect[k] = rstar >= .45 and rstar-rmax >= .22 and rk <= .45
                        begin = rstar >= .45 and rstar-rmax >= .35 and rk <= .25 and exc >= -3.
                        stay = rstar >= .35 and rstar-rmax >= .22 and rk <= .35
                        self.active_ph[k] = stay if self.active_ph[k] else begin
                    else:
                        self.active_ph[k] = False
                    if self.active_ex[k]:
                        strength = max(max(0., exc)/4.5, dcoh/.25)
                        target[k] = min(target[k], 1.-np.clip((strength-.4)/.6, 0., 1.))
                    if self.active_ph[k]:
                        strength = max(0., rstar-rk)/.45
                        target[k] = min(target[k], 1.-np.clip((strength-.35)/.45, 0., 1.))
        step = np.where(target < self.state, .50, .18)
        self.state = (1.-step)*self.state + step*target
        self.state[exact | self.held] = 0.
        self.active_ex[exact] = self.active_ph[exact] = False
        hard = np.zeros(n, bool)
        if best is not None and t >= 3:
            hard = self.confirm(t, audible, best)
        ok = ~exact & ~self.held & ~self.active_ex & ~self.active_ph & (self.state >= .5)
        if best is not None:
            exc = level-reference
            upd = ok & ~reset & (exc-self.anchor_exc < 2.) & (exc < 3.)
            self.anchor_exc[upd] += GAIN_EX*(exc[upd]-self.anchor_exc[upd])
        ok = ok & ~suspect
        for i in range(n):
            if ok[i]:
                ph_base[:, i, i] += GAIN_PH*(pb[:, i, i]-ph_base[:, i, i])
            for j in range(i+1, n):
                if ok[i] and ok[j]:
                    ph_base[:, i, j] += GAIN_PH*(pb[:, i, j]-ph_base[:, i, j])
                    ph_base[:, j, i] = ph_base[:, i, j].conj()
        self.fresh = exact.copy()
        return hard

    def confirm(self, t, audible, best):
        hard = np.zeros(len(self.state), bool)
        ring = np.stack(self.ring)
        p = np.stack(self.power_ring)
        for k in audible:
            if not (self.held[k] or self.state[k] < .8) or (
                    self.held[k] and t-self.last_silent[k] < 3):
                self.confirmed[k] = 0
                continue
            peers = np.array([i for i in best if i != k])
            pk, ref = p[:, k].mean(), p[:, peers].mean()
            level = 10*np.log10(max(pk, 1e-20)/max(ref, 1e-20))
            coh = float(np.mean(_fresh_pair_coh(ring[:, ALL], k, peers)))
            if self.held[k]:
                good = -18. <= level <= 3.5 and coh >= .25
            else:
                good = -12. <= level <= 3. and level-self.anchor_exc[k] <= 2. and coh >= .35
                if good:
                    val = np.mean(_fresh_phase_rho(ring[:, PBAND], self.ph_base, k, peers))
                    good = val >= .30
            self.confirmed[k] = self.confirmed[k] + 1 if good else 0
            if self.confirmed[k] >= 2:
                hard[k] = self.held[k]
                if hard[k]:
                    self.anchor_exc[k] = level
                self.state[k] = 1.
                self.held[k] = self.active_ex[k] = self.active_ph[k] = False
                self.confirmed[k] = 0
        return hard
