#!/usr/bin/env python3
"""Record test of P1 §5.2 (Eqs. 13-16; S3.2; S4) on a published experimental stationary trace (design and its
validity conditions: P1 §7.1 and Supplement S4).

Data (CC-BY 4.0): Zenodo 10.5281/zenodo.19881932 (Dingeldein, Lyons, Cossio, Woodside, Covino, arXiv:2508.02509), file
30R50T4_hairpin_analysis/data/30R50T4_ConstantForce.dat: 20 columns x 2,000,000 samples of the bead-separation extension q (nm),
1 us step, of the 30R50/T4 DNA hairpin in a passive optical force clamp at 13.9 pN (Lyons et al., PRX 14, 011017 (2024)).

Usage:  python3 hairpin_record_test.py <30R50T4_ConstantForce.dat | cached .npy of shape (2000000, 20)> [n_surrogates=200]
Writes  hairpin_out.txt, results_hairpin.json beside this script. Seeded; run time ~20-30 min (surrogates dominate).

Quantities (OUTCOME-AVERAGED stationary correlations unless stated; core dwell means are stationary time averages):
  record  Pi(t) = 1[q_w(t) > q_dag] on q block-averaged over w us; R = unfolded; q_dag = minimum of the smoothed pooled histogram
          (100-us-averaged q) between its peaks q_F < q_U.
  units   each 2-s record is one unit (no cross-record lag pairs); joining records whose junction jump is small is a sensitivity
          only (the junction evidence is weak: rec1, A5).
  c(t)    normalized ACF C_PiPi(t)/C_PiPi(0) pooled over records with the GLOBAL mean (primary); kappa_eff(t) = -d ln c/dt on a
          coarse log grid (4 per decade); 1 - c(20 us) = decay before 20 us.  Also the RECORD-CENTRED estimator (each record its
          own mean; removes between-record occupation differences), whose finite-length bias is calibrated on the surrogates.
  T1      kappa_eff non-increasing on [20 us, t_max]: largest increase vs the surrogates' 95th percentile (non-rejection only).
  T1b     detailed balance: antisymmetric part of the record x block-mean-q cross-correlation, max over [20 us, 1 ms] and
          [1 ms, t_max]; null = exact sign flips of the 20 per-record contributions (10^4 draws; rec4, fable); the surrogates'
          95th percentile is reported for comparison only (added after rec3).
  fast    1 - c(100 us) e^{kappa 100 us}: correlation lost faster than the fitted tail, at a common lag (added after rec3).
  T2      tail fit ln c = ln(1-f) - kappa t, weighted LS (weights 1/sd of ln c from the surrogates) on a uniform lag grid over
          [t_a, t_b]; t_b = t_max; t_a = first coarse lag >= 20 us from which kappa_eff stays within max(5 %, 2 surrogate sd) of
          its median on [1 ms, t_max] for every coarse lag up to t_max (amended rule; "no window" is reported as a failure).
  qty     tau_int = int_0^t_b c dt + (1-f) e^{-kappa t_b}/kappa; Eq. (16) gap kappa*tau_int - (1-f) with paired bootstrap
          and surrogate bias.
  T5      kappa_core = 1/tau_A + 1/tau_B (last core visited, q smoothed over 100 us; cores q_F + d, q_U - d), ratio to kappa_tail;
          w_dag from the empirical next-core committor on 0.5 nm bins of smoothed q (approximate: q is a projection).
  T8      KS statistic of complete core dwells > 1 ms vs an exponential of the same mean; null distribution from surrogates.
  T7      per-record occupation spread vs surrogates; slope of logit C* on the per-record folded-peak position.
  illus.  threshold dwell rate 1/tau_R + 1/tau_O at w = 1, 10, 100 us.
Uncertainty: bootstrap over records (2000 resamples, at the primary tail window); consistency flags use the larger of the
bootstrap SE and the surrogates' sd; chain-cluster bootstrap as sensitivity. Calibration: reversible 1D SQRA
(square-root approximation) diffusion on the measured landscape, kappa matched to the data, 20 independent 2-s records, white noise
equal to the measured 10-us residual in the folded well; exact kappa and exact f (noise-free and with the noise) computed.
Surrogates calibrate estimator bias, spread and test nulls only; they are not evidence about the molecule.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm, eigh

HERE = Path(__file__).resolve().parent
DT0 = 1e-6          # s, raw sampling step
NREC = 20
NBOOT = int(__import__("os").environ.get("NBOOT", 2000))
SEED = 20261209
W_PRIMARY = 10      # us
W_SENS = (1, 10, 30, 100)
SMOOTH_CORE = 100   # us
SMOOTH_SENS = (30, 100, 300)
DCORE = 3.0         # nm
DCORE_SENS = (1.5, 3.0, 6.0)
QDAG_SHIFTS = (-3.0, 0.0, 3.0)
TMIN = 20e-6        # s, shortest lag used (~10 filter times)
TMAX_CAP = 0.5      # s
DWELL_MIN = 1e-3    # s, dead time for T8
T_FAST = 100e-6     # s, common lag for the fast part 1 - c(t) e^{kappa t} (data and surrogates; added after rec3);
                    # rounded to the block grid (90 us at w = 30 us)
XC_SPLIT = 1e-3     # s, detailed-balance cross-correlation test: lags [20 us, 1 ms] and [1 ms, t_max]
LNC_VAR = None      # (t, var ln c) from the surrogates; set in main() before the calibrated analyses
KEFF_SD = None      # (t, sd of kappa_eff) from the surrogates; tail-window tolerance
PILOT_EXCLUDED = [] # pilot draws excluded from the weights (c <= 0 somewhere up to the cap)


# ----------------------------------------------------------------------------------------------- data and structure
def load(path):
    p = Path(path)
    a = np.load(p) if p.suffix == ".npy" else np.fromfile(p, sep=" ", dtype=np.float64).reshape(-1, NREC)
    a = np.asarray(a, dtype=np.float64)
    assert a.ndim == 2 and a.shape[1] == NREC and np.isfinite(a).all(), "unexpected data shape or non-finite values"
    return a


def find_chains(a):
    """Join column j to j+1 when the junction jump is within 3 sd of the 1-us step distribution (contiguous acquisition)."""
    sd = np.std(np.diff(a, axis=0))
    jumps = np.abs(a[-1, :-1] - a[0, 1:])
    chains, cur = [], [0]
    for j in range(1, NREC):
        if jumps[j - 1] <= 3 * sd:
            cur.append(j)
        else:
            chains.append(cur)
            cur = [j]
    chains.append(cur)
    return chains, float(sd), jumps.tolist()


def block_avg(x, w):
    n = (x.shape[0] // w) * w
    return x[:n].reshape(-1, w, *x.shape[1:]).mean(axis=1)


def moving_avg(x, m):
    """Centred moving average over m samples along axis 0 (edges: shorter windows)."""
    if m <= 1:
        return x.copy()
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x]), axis=0)
    n = x.shape[0]
    i = np.arange(n)
    lo = np.clip(i - m // 2, 0, n)
    hi = np.clip(i - m // 2 + m, 0, n)
    return (c[hi] - c[lo]) / (hi - lo).reshape((-1,) + (1,) * (x.ndim - 1))


def landmarks(q100, binw=0.5):
    lo, hi = np.floor(q100.min()), np.ceil(q100.max())
    h, e = np.histogram(q100.ravel(), bins=np.arange(lo, hi + binw, binw))
    c = 0.5 * (e[1:] + e[:-1])
    hs = np.convolve(h, np.ones(5) / 5, mode="same")
    mid = np.median(q100)
    iF = int(np.argmax(np.where(c < mid, hs, -1)))
    iU = int(np.argmax(np.where(c > mid, hs, -1)))
    iD = iF + int(np.argmin(hs[iF:iU + 1]))
    return float(c[iF]), float(c[iD]), float(c[iU])


# ----------------------------------------------------------------------------------------------- correlation machinery
class ChainSums:
    """Per-chain raw lag sums so the pooled, globally-centred ACF can be formed for any resample of chains.
    For x in {0,1}, centred sum = R - m(A + B) + m^2 N, with R = sum x_t x_{t+k}, A = sum_{t<N-k} x_t, B = sum_{t>=k} x_t."""

    def __init__(self, series_list, kmax):
        self.kmax = kmax
        self.R, self.A, self.B, self.N, self.S1, self.L = [], [], [], [], [], []
        for x in series_list:
            n = len(x)
            k = np.arange(kmax + 1)
            m = 1 << int(np.ceil(np.log2(2 * n)))
            F = np.fft.rfft(x, m)
            self.R.append(np.fft.irfft(F * np.conj(F), m)[: kmax + 1])
            cs = np.concatenate([[0.0], np.cumsum(x)])
            self.A.append(cs[n - k])
            self.B.append(cs[n] - cs[k])
            self.N.append((n - k).astype(float))
            self.S1.append(cs[n])
            self.L.append(n)
        self.R, self.A, self.B, self.N = map(np.array, (self.R, self.A, self.B, self.N))
        self.S1, self.L = np.array(self.S1), np.array(self.L, dtype=float)

    def acf(self, idx, centre="global"):
        """Pooled normalized ACF over the units idx (with multiplicity). centre='global': one mean for all units;
        'record': each unit centred on its own mean (removes between-unit occupation differences; finite-length bias)."""
        idx = np.asarray(idx)
        m = self.S1[idx].sum() / self.L[idx].sum()
        if centre == "global":
            num = self.R[idx].sum(0) - m * (self.A[idx].sum(0) + self.B[idx].sum(0)) + m * m * self.N[idx].sum(0)
        else:
            mj = (self.S1[idx] / self.L[idx])[:, None]
            num = (self.R[idx] - mj * (self.A[idx] + self.B[idx]) + mj * mj * self.N[idx]).sum(0)
        cov = num / self.N[idx].sum(0)
        return cov / cov[0], float(m)


def coarse_grid(step, tmin, tmax, per_decade=4):
    """Log-spaced lag indices from max(tmin, step) to tmax; never lag 0 (S4.1 holds only for lags >= the block length)."""
    tmin = max(tmin, step)
    t = np.logspace(np.log10(tmin), np.log10(tmax), int(per_decade * np.log10(tmax / tmin)) + 1)
    k = np.unique(np.round(t / step).astype(int))
    return k[k >= 1]


def keff_coarse(c, step, kgrid):
    """kappa_eff between consecutive coarse lags; NaN where c <= 0 (no silent clipping)."""
    cg = c[kgrid]
    lc = np.where(cg > 0, np.log(np.where(cg > 0, cg, 1.0)), np.nan)
    t = kgrid * step
    tm = np.sqrt(t[1:] * t[:-1])
    return tm, -(lc[1:] - lc[:-1]) / (t[1:] - t[:-1])


NAN_FIT = dict(kappa_tail=np.nan, f=np.nan, tau_int=np.nan, kappa_tau=np.nan, one_minus_f=np.nan, eq16_gap=np.nan,
               decay_before_ta=np.nan, tau_int_tail_share=np.nan, fast_part=np.nan)


def analyse_acf(c, step, tmax, weighted=True, ta_scale=1.0, tb_scale=1.0, window=None):
    """Tail analysis of a normalized ACF c (index = lag / step). Returns NaN fit quantities and valid=False when no window
    qualifies or c <= 0 inside the window."""
    kgrid = coarse_grid(step, TMIN, tmax)
    tm, ke = keff_coarse(c, step, kgrid)
    plate = (tm >= 1e-3) & (tm <= tmax) & np.isfinite(ke)
    kplat = float(np.median(ke[plate])) if plate.any() else float("nan")
    sd = np.interp(np.log(tm), np.log(KEFF_SD[0]), KEFF_SD[1]) if KEFF_SD is not None else np.zeros_like(tm)
    tol = np.maximum(0.05 * kplat, 2.0 * sd)
    inside = np.isfinite(ke) & (np.abs(ke - kplat) <= tol)
    # first index from which every later coarse lag (up to t_max) is inside the tolerance
    tail_ok = np.flip(np.logical_and.accumulate(np.flip(inside)))
    cand = np.where(tail_ok)[0]
    out = dict(kappa_plateau=kplat, keff_t=tm.tolist(), keff=ke.tolist(),
               max_keff_rise=float(np.nanmax(np.diff(ke))) if len(ke) > 1 else float("nan"))
    k20 = int(round(TMIN / step))
    out["decay_before_20us"] = float(1 - c[k20]) if k20 >= 1 else float("nan")
    if window is not None:   # forced window (record-centred estimator and bootstrap use the primary estimator's window)
        if not (np.isfinite(window[0]) and np.isfinite(window[1]) and step <= window[0] < window[1]
                and window[1] / step < len(c) - 1):
            out.update(NAN_FIT, t_a=np.nan, t_b=tmax, valid=False, reason="forced window out of range")
            return out
        cand = np.array([0]); tm = tm.copy(); tm[0] = window[0] / ta_scale
    elif KEFF_SD is None:   # provisional pass only (before any surrogate exists): fixed window [1 ms, t_max]
        cand = np.where(tm >= 1e-3)[0]
    if len(cand) == 0 or not np.isfinite(kplat):
        out.update(NAN_FIT, t_a=np.nan, t_b=tmax, valid=False, reason="no qualifying tail window")
        return out
    t_a = float(tm[cand[0]]) * ta_scale
    t_b = window[1] if window is not None else tmax * tb_scale
    kk = np.unique(np.round(np.linspace(t_a, t_b, 200) / step).astype(int))
    if np.any(c[kk] <= 0):
        out.update(NAN_FIT, t_a=t_a, t_b=t_b, valid=False, reason="c <= 0 in window")
        return out
    kk = kk[kk * step >= max(TMIN, step)]
    if len(kk) < 10 or not (t_a < t_b) or not np.all(np.isfinite(c[kk])):
        out.update(NAN_FIT, t_a=t_a, t_b=t_b, valid=False, reason="too few / non-finite fit points or empty window")
        return out
    y = np.log(c[kk])
    t = kk * step
    if weighted and LNC_VAR is not None:   # inverse-sd weights for ln c, from the surrogates (design v2: weighted LS)
        coef = np.polyfit(t, y, 1, w=1.0 / np.sqrt(np.interp(t, LNC_VAR[0], LNC_VAR[1])))
    else:
        coef = np.polyfit(t, y, 1)
    kappa, f = float(-coef[0]), float(1 - np.exp(coef[1]))
    if not (np.isfinite(kappa) and np.isfinite(f) and kappa > 0):
        out.update(NAN_FIT, t_a=t_a, t_b=t_b, valid=False, reason="non-finite or non-positive fitted rate")
        return out
    nb = int(round(t_b / step))
    t_b = nb * step   # one common endpoint for the integral, the tail completion and the reported window (rec4, A1)
    tau = float(np.trapezoid(c[: nb + 1], dx=step) + (1 - f) * np.exp(-kappa * t_b) / kappa)
    if not (np.isfinite(tau) and tau > 0 and np.all(np.isfinite(c[: nb + 1]))):
        out.update(NAN_FIT, t_a=t_a, t_b=t_b, valid=False, reason="non-finite correlation in the integration range")
        return out
    tail_share = float((1 - f) * np.exp(-kappa * t_b) / kappa / tau)
    kf = int(round(T_FAST / step))
    fast_part = float(1 - c[kf] * np.exp(kappa * kf * step)) if 1 <= kf < len(c) else float("nan")
    out.update(kappa_tail=kappa, f=f, tau_int=tau, kappa_tau=kappa * tau, one_minus_f=1 - f, eq16_gap=kappa * tau - (1 - f),
               t_a=t_a, t_b=t_b, valid=True, reason="", decay_before_ta=float(1 - c[int(round(t_a / step))]),
               tau_int_tail_share=tail_share, fast_part=fast_part)
    return out


# ----------------------------------------------------------------------------------------------- detailed balance
def xcorr_asym(series_q, qdag, step, tmax, nflip=0):
    """Time-reversal test (fable, rec3): for reversible X and reversal-invariant block functionals A (record) and B (block
    mean of q), Cov(A_0, B_m) = Cov(B_0, A_m) for m >= 1. Returns D(t) = [Cov(A_0,B_t) - Cov(B_0,A_t)] / (sd_A sd_B) on the
    coarse grid (global means, pooled over records, no cross-record pairs) and max|D| on [20 us, 1 ms] and [1 ms, t_max]."""
    kmax = int(round(tmax * 1.05 / step))
    A = [(x > qdag).astype(float) for x in series_q]
    mA = np.concatenate(A).mean(); mB = np.concatenate(series_q).mean()
    sA = np.concatenate(A).std(); sB = np.concatenate(series_q).std()
    num_ab = np.zeros(kmax + 1); num_ba = np.zeros(kmax + 1); npair = np.zeros(kmax + 1)
    per = []
    for a_, b_ in zip(A, series_q):
        a0, b0 = a_ - mA, b_ - mB
        n = len(a0)
        m = 1 << int(np.ceil(np.log2(2 * n)))
        Fa, Fb = np.fft.rfft(a0, m), np.fft.rfft(b0, m)
        ab = np.fft.irfft(np.conj(Fa) * Fb, m)[: kmax + 1]   # sum_t a(t) b(t+k)
        ba = np.fft.irfft(np.conj(Fb) * Fa, m)[: kmax + 1]   # sum_t b(t) a(t+k)
        num_ab += ab; num_ba += ba; per.append(ab - ba)
        npair += n - np.arange(kmax + 1)
    D = (num_ab - num_ba) / npair / (sA * sB)
    kg = coarse_grid(step, TMIN, tmax)
    tg = kg * step
    lo, hi = tg <= XC_SPLIT, tg > XC_SPLIT
    out = dict(t=tg.tolist(), D=D[kg].tolist(), max_short=float(np.max(np.abs(D[kg][lo]))),
               max_long=float(np.max(np.abs(D[kg][hi]))) if hi.any() else float("nan"),
               n_short=int(lo.sum()), n_long=int(hi.sum()))
    if nflip:
        # Exact null (fable, rec4): under reversibility each time-reversed record has the law of the record and reverses the
        # sign of its contribution D_i, so independent sign flips of the per-record contributions give the null distribution
        # (global means, variances and pair counts are invariant under the reversal of a record, which only flips the sign of
        # its numerator). Separate RNG stream: other results are unchanged.
        Di = np.array(per)[:, kg] / npair[kg] / (sA * sB)
        sg = np.random.default_rng(SEED + 1).choice([-1.0, 1.0], size=(nflip, len(per)))
        Df = sg @ Di
        ms, ml = np.max(np.abs(Df[:, lo]), axis=1), np.max(np.abs(Df[:, hi]), axis=1)
        out.update(flip_p95_short=float(np.percentile(ms, 95)), flip_p95_long=float(np.percentile(ml, 95)),
                   flip_pct_short=float(100 * np.mean(ms < out["max_short"])),
                   flip_pct_long=float(100 * np.mean(ml < out["max_long"])), nflip=int(nflip))
    return out


# ----------------------------------------------------------------------------------------------- cores
def core_label(qs, qA, qB):
    """Last core visited: 0 = folded core (qs <= qA), 1 = unfolded core (qs >= qB), -1 before the first core."""
    n = len(qs)
    lab = np.full(n, -1, dtype=np.int8)
    hit = np.where((qs <= qA) | (qs >= qB))[0]
    if len(hit) == 0:
        return lab
    val = (qs[hit] >= qB).astype(np.int8)
    pos = np.searchsorted(hit, np.arange(n), side="right") - 1
    m = pos >= 0
    lab[m] = val[pos[m]]
    return lab


def next_core(qs, qA, qB):
    n = len(qs)
    hit = np.where((qs <= qA) | (qs >= qB))[0]
    out = np.full(n, -1, dtype=np.int8)
    if len(hit) == 0:
        return out
    val = (qs[hit] >= qB).astype(np.int8)
    pos = np.searchsorted(hit, np.arange(n), side="left")
    m = pos < len(hit)
    out[m] = val[pos[m]]
    return out


def core_sums(qs, qA, qB, step):
    """Per-series: time in each label, switches out of each label, complete dwell durations."""
    lab = core_label(qs, qA, qB)
    v = lab[lab >= 0]
    TA, TB = np.count_nonzero(v == 0) * step, np.count_nonzero(v == 1) * step
    d = np.diff(v.astype(np.int16))
    sw = np.where(d != 0)[0]
    nAB, nBA = int(np.count_nonzero(d == 1)), int(np.count_nonzero(d == -1))
    dw = np.diff(sw) * step if len(sw) > 1 else np.array([])
    return TA, TB, nAB, nBA, dw


def committor_w(qs_list, qA, qB):
    xs, ys = [], []
    for qs in qs_list:
        nc = next_core(qs, qA, qB)
        m = nc >= 0
        xs.append(qs[m]); ys.append(nc[m])
    x, y = np.concatenate(xs), np.concatenate(ys).astype(float)
    bins = np.arange(np.floor(x.min()), np.ceil(x.max()) + 0.5, 0.5)
    k = np.digitize(x, bins)
    nb = np.bincount(k, minlength=len(bins) + 1).astype(float)
    sb = np.bincount(k, weights=y, minlength=len(bins) + 1)
    qb = np.divide(sb, nb, out=np.zeros_like(sb), where=nb > 0)
    qc = qb[k]
    mq = qc.mean()
    return float(np.mean(qc * (1 - qc)) / (mq * (1 - mq)))


def ks_exp(dw):
    dw = np.sort(dw[dw > DWELL_MIN]) - DWELL_MIN
    if len(dw) < 5:
        return float("nan"), len(dw)
    F = 1 - np.exp(-dw / dw.mean())
    i = np.arange(1, len(dw) + 1)
    return float(max(np.max(i / len(dw) - F), np.max(F - (i - 1) / len(dw)))), len(dw)


# ----------------------------------------------------------------------------------------------- one full analysis
def analyse(series_q, step, qdag, qF, qU, tmax, boot=0, rng=None, dcore=DCORE, smooth_us=SMOOTH_CORE, want_ks=True,
            clusters=None, weighted=True, ta_scale=1.0, tb_scale=1.0):
    """series_q: list of 1-D q arrays (one per unit) at sampling step `step` (s). clusters: optional list of index lists
    (bootstrap resamples whole clusters instead of units)."""
    kmax = int(round(min(tmax * 1.05, TMAX_CAP * 1.05) / step))
    Pi = [(x > qdag).astype(np.float64) for x in series_q]
    cs = ChainSums(Pi, kmax)
    allidx = np.arange(len(series_q))
    c, m = cs.acf(allidx)
    res = analyse_acf(c, step, tmax, weighted, ta_scale, tb_scale)
    res["occupation"] = m
    cr, _ = cs.acf(allidx, centre="record")
    win = (res["t_a"], res["t_b"]) if res["valid"] else None
    rr = analyse_acf(cr, step, tmax, weighted, window=win) if win else dict(kappa_tail=np.nan, f=np.nan, valid=False, t_a=np.nan)
    res["rec"] = {k: rr[k] for k in ("kappa_tail", "f", "valid", "t_a")}
    kg = coarse_grid(step, step, tmax, per_decade=10)
    res["acf_t"] = (kg * step).tolist()
    res["acf_c"] = c[kg].tolist()
    ms = max(1, int(round(smooth_us * 1e-6 / step)))
    qsm = [moving_avg(x, ms) for x in series_q]
    per = [core_sums(x, qF + dcore, qU - dcore, step) for x in qsm]
    TA = sum(p[0] for p in per); TB = sum(p[1] for p in per)
    nAB = sum(p[2] for p in per); nBA = sum(p[3] for p in per)
    kc = (nAB / TA + nBA / TB) if (TA > 0 and TB > 0) else float("nan")
    res.update(kappa_core=kc, n_core_transitions=nAB + nBA, ratio_core_tail=kc / res["kappa_tail"])
    res["w_dag"] = committor_w(qsm, qF + dcore, qU - dcore)
    if want_ks:
        res["xc"] = xcorr_asym(series_q, qdag, step, tmax, nflip=10000 if boot else 0)
        dw = np.concatenate([p[4] for p in per]) if per else np.array([])
        res["ks_D"], res["ks_n"] = ks_exp(dw)
    if boot:
        units = clusters if clusters is not None else [[i] for i in allidx]
        keys = ("kappa_tail", "f", "kappa_tau", "eq16_gap", "kappa_core", "ratio_core_tail", "kappa_rec", "fast_part")
        B = {k: [] for k in keys}
        nfail = 0
        for _ in range(boot):
            pick = rng.integers(0, len(units), len(units))
            idx = np.concatenate([units[i] for i in pick])
            # bootstrap at the primary's window (window choice is covered by the sensitivity rows; re-selecting it per
            # resample fails on noisy resamples and biases the SE by dropping them)
            r = analyse_acf(cs.acf(idx)[0], step, tmax, weighted, window=win) if win else dict(NAN_FIT, valid=False)
            rrb = analyse_acf(cs.acf(idx, centre="record")[0], step, tmax, weighted, window=win) if win else dict(kappa_tail=np.nan)
            nfail += int(not r["valid"])
            ta = sum(per[i][0] for i in idx); tb = sum(per[i][1] for i in idx)
            na = sum(per[i][2] for i in idx); nb = sum(per[i][3] for i in idx)
            kcb = (na / ta + nb / tb) if (ta > 0 and tb > 0 and na + nb > 0) else np.nan
            for k in ("kappa_tail", "f", "kappa_tau", "eq16_gap", "fast_part"):
                B[k].append(r[k])
            B["kappa_core"].append(kcb); B["ratio_core_tail"].append(kcb / r["kappa_tail"]); B["kappa_rec"].append(rrb["kappa_tail"])

        def summ(v):
            v = np.asarray(v, float); v = v[np.isfinite(v)]
            return dict(se=float(np.std(v, ddof=1)), p16=float(np.percentile(v, 16)), p84=float(np.percentile(v, 84)),
                        p2_5=float(np.percentile(v, 2.5)), p97_5=float(np.percentile(v, 97.5)), n=int(len(v)))
        res["boot"] = {k: summ(v) for k, v in B.items()}
        res["boot_invalid_fits"] = nfail
    return res


# ----------------------------------------------------------------------------------------------- surrogate
def build_surrogate(q100, qF, qU, kappa_target, h=0.5, min_count=20):
    """SQRA generator on a 0.5 nm grid of U = -ln p(q100); D chosen so the slow eigenvalue equals kappa_target."""
    lo, hi = np.floor(q100.min()), np.ceil(q100.max())
    cnt, e = np.histogram(q100.ravel(), bins=np.arange(lo, hi + h, h))
    keep = np.where(cnt >= min_count)[0]
    keep = np.arange(keep[0], keep[-1] + 1)
    p = np.maximum(cnt[keep].astype(float), 0.5)
    U = -np.log(p / p.sum())
    x = 0.5 * (e[keep] + e[keep + 1])
    n = len(x)

    def gen(D):
        L = np.zeros((n, n))
        for i in range(n - 1):
            L[i, i + 1] = D / h**2 * np.exp(-(U[i + 1] - U[i]) / 2)   # rate i -> i+1 (row = from)
            L[i + 1, i] = D / h**2 * np.exp(-(U[i] - U[i + 1]) / 2)
        L[np.diag_indices(n)] = -L.sum(1)
        return L

    pi = np.exp(-U); pi /= pi.sum()
    s = np.sqrt(pi)

    def slow(D):
        L = gen(D)
        Ssym = (s[:, None] * L) / s[None, :]
        w, V = eigh(0.5 * (Ssym + Ssym.T))
        return -w[-2], w, V

    k1, _, _ = slow(1.0)
    D = kappa_target / k1
    lam, w, V = slow(D)
    return dict(x=x, U=U, pi=pi, D=D, L=gen(D), kappa=lam, w=w, V=V, s=s)


def surrogate_truth(sur, qdag, noise_sd=0.0):
    """Exact slow rate and fast fraction of the surrogate's record (Eq. 13 weights). With noise_sd > 0 the record is
    1[x + eta > qdag] with independent Gaussian eta per sample, i.e. g(x) = P(x + eta > qdag); its positive-lag ACF is that of
    g(X), normalized by the record's own variance p(1-p), so f includes the zero-lag (infinitely fast) weight."""
    from scipy.special import ndtr
    x, s, V, w = sur["x"], sur["s"], sur["V"], sur["w"]
    g = (x > qdag).astype(float) if noise_sd == 0 else ndtr((x - qdag) / noise_sd)
    p = float(sur["pi"] @ g)
    ck2 = (V.T @ ((g - p) * s)) ** 2 / (p * (1 - p))
    order = np.argsort(w)[::-1]          # 0 = stationary, 1 = slow
    return dict(kappa=float(-w[order[1]]), f=float(1 - ck2[order[1]]), occupation=p)


def simulate(sur, units, step, noise_sd, rng, nrep, nsteps_rec):
    """nrep replicates, each with the unit structure of the data (unit = list of consecutive records simulated as one
    continuous trajectory). Returns list (rep) of lists (unit) of q series."""
    P = expm(sur["L"] * step)
    assert np.all(P > -1e-12), "negative transition probability beyond round-off"
    P = np.clip(P, 0, None); P /= P.sum(1, keepdims=True)
    n = P.shape[0]
    cum = np.cumsum(P, 1); cum[:, -1] = 1.0
    flat = (cum + np.arange(n)[:, None]).ravel()
    lens = [len(u) * nsteps_rec for u in units]
    M = nrep * len(units)
    Lmax = max(lens)
    state = rng.choice(n, size=M, p=sur["pi"])
    traj = np.empty((Lmax, M), dtype=np.int16)
    for t in range(Lmax):
        traj[t] = state
        u = rng.random(M)
        state = np.searchsorted(flat, state + u, side="right") - state * n
        np.clip(state, 0, n - 1, out=state)
    out = []
    for r in range(nrep):
        reps = []
        for ci, L in enumerate(lens):
            col = r * len(units) + ci
            reps.append(sur["x"][traj[:L, col]] + noise_sd * rng.standard_normal(L))
        out.append(reps)
    return out


def pilot_weights(sur, units, step, noise_sd, rng, nper, qD, npilot=50, batch=25):
    """Pilot replicates (discarded afterwards): t_max = largest coarse lag with surrogate relative SE of c <= 10 %;
    var(ln c) per lag (fit weights); sd of kappa_eff per coarse lag (tail-window tolerance)."""
    kmax = int(round(TMAX_CAP * 1.05 / step))
    kg = coarse_grid(step, TMIN, TMAX_CAP)
    sum_lc, sum_lc2, cg_all, ke_all = np.zeros(kmax), np.zeros(kmax), [], []
    nvalid = 0
    for b in range(0, npilot, batch):
        for reps in simulate(sur, units, step, noise_sd, rng, min(batch, npilot - b), nper):
            c = ChainSums([(x > qD).astype(float) for x in reps], kmax).acf(np.arange(len(reps)))[0]
            cg_all.append(c[kg])
            ke_all.append(keff_coarse(c, step, kg)[1])
            if np.all(c[1:kmax + 1] > 0):   # weights need ln c at every lag up to 1.05 x the cap
                lc = np.log(c[1:kmax + 1]); sum_lc += lc; sum_lc2 += lc * lc; nvalid += 1
    cg_all, ke_all = np.array(cg_all), np.array(ke_all)
    rel = cg_all.std(0) / np.abs(cg_all.mean(0))
    good = np.where(rel <= 0.10)[0]
    tmax = float(kg[good[-1]] * step) if len(good) else 0.1
    assert nvalid >= 10, f"only {nvalid} pilot draws with positive c up to the cap"
    PILOT_EXCLUDED.append(npilot - nvalid)
    var_lc = sum_lc2 / nvalid - (sum_lc / nvalid) ** 2
    kf = np.arange(1, kmax + 1)
    tm = np.sqrt((kg[1:] * step) * (kg[:-1] * step))
    return tmax, (kf * step, var_lc * nvalid / (nvalid - 1) + 1e-12), (tm, np.nanstd(ke_all, axis=0, ddof=1))


# ----------------------------------------------------------------------------------------------- main
def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    nsur = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    rng = np.random.default_rng(SEED)
    a = load(sys.argv[1])
    n = a.shape[0]
    chains, step_sd, jumps = find_chains(a)
    records = [[j] for j in range(NREC)]
    q100 = block_avg(a, 100)
    qF, qD, qU = landmarks(q100)
    out = dict(data=dict(n_records=NREC, T_record_s=n * DT0, junction_chains_sensitivity_only=chains, step_sd_nm=step_sd,
                         junction_jumps_nm=jumps),
               landmarks_nm=dict(q_F=qF, q_dag=qD, q_U=qU))
    L = [f"landmarks: q_F={qF:.2f}  q_dag={qD:.2f}  q_U={qU:.2f} nm; units = 20 records "
         f"(junction chains, sensitivity only: {chains})"]

    def unit_series(w, units):
        aw = block_avg(a, w)
        return [aw[:, u].T.ravel() for u in units]

    s10 = unit_series(W_PRIMARY, records)
    step = W_PRIMARY * DT0
    nper = int(round(n * DT0 / step))
    resid_F, resid_U = [], []
    for x in s10:   # 10-us residual about the 100-us moving mean, folded well (used) and unfolded well (reported)
        sm = moving_avg(x, 10)
        mF, mU = sm < qD - 8, sm > qD + 4
        resid_F.append(np.var(x[mF] - sm[mF])); resid_U.append(np.var(x[mU] - sm[mU]))
    noise_sd = float(np.sqrt(np.mean(resid_F)))
    noise_sd_U = float(np.sqrt(np.mean(resid_U)))
    # Calibration passes: (0) unweighted provisional kappa -> surrogate -> pilot weights/tolerance; (1) weighted kappa ->
    # surrogate re-matched -> final pilot. Pilots are discarded; the calibration set below is fresh.
    global LNC_VAR, KEFF_SD
    prov = analyse_acf(ChainSums([(x > qD).astype(float) for x in s10], int(round(0.21 / step))).acf(np.arange(NREC))[0],
                       step, 0.2, weighted=False)
    sur = build_surrogate(q100, qF, qU, prov["kappa_tail"])
    tmax, LNC_VAR, KEFF_SD = pilot_weights(sur, records, step, noise_sd, rng, nper, qD)
    k_w = analyse(s10, step, qD, qF, qU, tmax, want_ks=False)["kappa_tail"]
    sur = build_surrogate(q100, qF, qU, k_w)
    truth = surrogate_truth(sur, qD)
    truth_noisy = surrogate_truth(sur, qD, noise_sd)
    tmax, LNC_VAR, KEFF_SD = pilot_weights(sur, records, step, noise_sd, rng, nper, qD)
    # calibration set (nsur fresh replicates), analysed in batches and discarded (memory)
    sres, occ_sd_sur = [], []
    batch = 25
    for b in range(0, nsur, batch):
        for reps in simulate(sur, records, step, noise_sd, rng, min(batch, nsur - b), nper):
            sres.append(analyse(reps, step, qD, qF, qU, tmax))
            occ_sd_sur.append(np.std([(x > qD).mean() for x in reps], ddof=1))

    def dist(vals):
        v = np.asarray(vals, float); v = v[np.isfinite(v)]
        assert len(v) >= 10, "fewer than 10 valid surrogate values"
        return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), p95=float(np.percentile(v, 95)),
                    p5=float(np.percentile(v, 5)), n_valid=int(len(v)))
    ckeys = ("kappa_tail", "f", "kappa_tau", "eq16_gap", "kappa_core", "ratio_core_tail", "max_keff_rise", "ks_D", "w_dag",
             "decay_before_20us", "decay_before_ta", "tau_int_tail_share", "fast_part")
    calib = {k: dist([r[k] for r in sres]) for k in ckeys}
    calib["kappa_rec"] = dist([r["rec"]["kappa_tail"] for r in sres])
    calib["xc_max_short"] = dist([r["xc"]["max_short"] for r in sres])
    calib["xc_max_long"] = dist([r["xc"]["max_long"] for r in sres])
    calib["n_invalid_fits"] = int(sum(not r["valid"] for r in sres))
    calib["pilot_draws_excluded"] = list(PILOT_EXCLUDED)
    calib["truth_noise_free"] = truth
    calib["truth_with_noise"] = truth_noisy
    calib["surrogate"] = dict(D_nm2_per_s=sur["D"], kappa_exact=sur["kappa"], noise_sd_nm=noise_sd,
                              noise_sd_unfolded_well_nm=noise_sd_U, n_states=len(sur["x"]), n_rep=nsur)
    calib["occupation_sd_per_record"] = dict(mean=float(np.mean(occ_sd_sur)), p95=float(np.percentile(occ_sd_sur, 95)))
    calib["tmax_s"] = tmax
    ke_all = np.array([r["keff"] for r in sres])
    calib["keff_band"] = dict(t=sres[0]["keff_t"], p5=np.nanpercentile(ke_all, 5, axis=0).tolist(),
                              p50=np.nanpercentile(ke_all, 50, axis=0).tolist(), p95=np.nanpercentile(ke_all, 95, axis=0).tolist())
    rec_bias = calib["kappa_rec"]["mean"] / sur["kappa"]
    calib["kappa_rec_bias_factor"] = rec_bias
    out["calibration"] = calib
    L.append(f"surrogate: kappa_exact={sur['kappa']:.4g} s^-1, exact f noise-free={truth['f']:.2e}, exact f with noise="
             f"{truth_noisy['f']:.5f}, noise_sd={noise_sd:.2f} nm (unfolded well {noise_sd_U:.2f}), t_max={tmax:.4g} s, "
             f"n_rep={nsur}, invalid fits={calib['n_invalid_fits']}")
    for k in ckeys + ("kappa_rec", "xc_max_short", "xc_max_long"):
        L.append(f"  surrogate {k}: mean={calib[k]['mean']:.5g} sd={calib[k]['sd']:.3g} [5%,95%]=[{calib[k]['p5']:.5g},"
                 f"{calib[k]['p95']:.5g}]")

    # ---- primary result, bootstrap over records
    prim = analyse(s10, step, qD, qF, qU, tmax, boot=NBOOT, rng=rng)
    prim["rec"]["kappa_bias_corrected"] = prim["rec"]["kappa_tail"] / rec_bias
    out["primary_w10us"] = prim
    L.append("PRIMARY (w=10 us, global mean, records): " + fmt(prim))
    L.append("  bootstrap SE: " + ", ".join(f"{k}={v['se']:.3g}" for k, v in prim["boot"].items())
             + f"; invalid bootstrap fits={prim['boot_invalid_fits']}")
    L.append(f"  Eq.16 gap kappa*tau_int-(1-f) = {prim['eq16_gap']:.5f} +- {prim['boot']['eq16_gap']['se']:.5f} (bootstrap); "
             f"surrogate mean {calib['eq16_gap']['mean']:.2e}, sd {calib['eq16_gap']['sd']:.5f}, 5th pct {calib['eq16_gap']['p5']:.5f}; "
             f"z_boot={(prim['eq16_gap'] - calib['eq16_gap']['mean']) / prim['boot']['eq16_gap']['se']:.2f}, "
             f"z_sur={(prim['eq16_gap'] - calib['eq16_gap']['mean']) / calib['eq16_gap']['sd']:.2f}")
    L.append(f"  pilot draws excluded from weights: {PILOT_EXCLUDED}")
    L.append(f"  record-centred: kappa={prim['rec']['kappa_tail']:.4g} (+-{prim['boot']['kappa_rec']['se']:.3g}), "
             f"surrogate bias factor {rec_bias:.4f} -> corrected {prim['rec']['kappa_bias_corrected']:.4g} "
             f"+- {prim['boot']['kappa_rec']['se'] / rec_bias:.3g} s^-1")
    L.append(f"  T1 max kappa_eff rise = {prim['max_keff_rise']:.3g} s^-1 (surrogate 95th pct {calib['max_keff_rise']['p95']:.3g})")
    L.append(f"  T8 KS D = {prim['ks_D']:.3f} (n={prim['ks_n']}; surrogate 95th pct {calib['ks_D']['p95']:.3f})")
    L.append(f"  fast part 1-c(100us)e^(kappa 100us) = {prim['fast_part']:.5f} +- {prim['boot']['fast_part']['se']:.5f} "
             f"(surrogate mean {calib['fast_part']['mean']:.5f}, 95th pct {calib['fast_part']['p95']:.5f})")
    X = prim["xc"]
    L.append(f"  T1b detailed balance, max|D| antisymmetric cross-correlation record x block-mean q: "
             f"[20us,1ms] ({X['n_short']} lags) {X['max_short']:.4g}: sign-flip null pct {X['flip_pct_short']:.1f}, "
             f"95th {X['flip_p95_short']:.4g} (surrogate 95th {calib['xc_max_short']['p95']:.4g}); "
             f"[1ms,t_max] ({X['n_long']} lags) {X['max_long']:.4g}: sign-flip pct {X['flip_pct_long']:.1f}, "
             f"95th {X['flip_p95_long']:.4g} (surrogate 95th {calib['xc_max_long']['p95']:.4g}); n_flip={X['nflip']}")

    # ---- T7 homogeneity: occupation spread and the force-proxy regression
    from scipy.stats import pearsonr
    occ = np.array([(x > qD).mean() for x in s10])
    peakF = np.array([np.median(q100[:, j][q100[:, j] < qD]) for j in range(NREC)])
    lg = np.log(occ / (1 - occ))
    slope = float(np.polyfit(peakF, lg, 1)[0])
    pr = pearsonr(peakF, lg)
    out["T7"] = dict(occupation_per_record=occ.tolist(), occupation_sd=float(np.std(occ, ddof=1)),
                     surrogate_sd_mean=calib["occupation_sd_per_record"]["mean"], surrogate_sd_p95=calib["occupation_sd_per_record"]["p95"],
                     logit_vs_peakF_slope_per_nm=slope, logit_vs_peakF_r=float(pr.statistic), logit_vs_peakF_p=float(pr.pvalue),
                     peakF_nm=peakF.tolist())
    L.append(f"T7: occupation sd={np.std(occ, ddof=1):.3f} (surrogate mean {calib['occupation_sd_per_record']['mean']:.3f}, "
             f"95th {calib['occupation_sd_per_record']['p95']:.3f}); logit C* vs folded-peak position: slope={slope:.2f}/nm, "
             f"r={pr.statistic:.3f}, p={pr.pvalue:.3g}")

    # ---- sensitivity
    S = out["sensitivity"] = {}

    def sens(name, r):
        S[name] = {k: r[k] for k in ("kappa_tail", "f", "kappa_tau", "eq16_gap", "decay_before_20us", "decay_before_ta", "t_a", "t_b", "valid",
                                     "kappa_core", "n_core_transitions", "ratio_core_tail", "w_dag") if k in r}
        S[name]["kappa_rec"] = r["rec"]["kappa_tail"]
        L.append(f"sens {name}: " + fmt(r))

    for w in W_SENS:
        if w != W_PRIMARY:
            sens(f"w={w}us", analyse(unit_series(w, records), w * DT0, qD, qF, qU, tmax, want_ks=False))
    for sh in QDAG_SHIFTS:
        if sh != 0:
            sens(f"q_dag{sh:+.0f}nm", analyse(s10, step, qD + sh, qF, qU, tmax, want_ks=False))
    sens("unweighted fit", analyse(s10, step, qD, qF, qU, tmax, want_ks=False, weighted=False))
    sens("t_a x0.5", analyse(s10, step, qD, qF, qU, tmax, want_ks=False, ta_scale=0.5))
    sens("t_a x2", analyse(s10, step, qD, qF, qU, tmax, want_ks=False, ta_scale=2.0))
    sens("t_b = t_max/2", analyse(s10, step, qD, qF, qU, tmax, want_ks=False, tb_scale=0.5))
    sch = analyse(unit_series(W_PRIMARY, chains), step, qD, qF, qU, tmax, want_ks=False)
    sens("junction chains joined", sch)
    pc = analyse(s10, step, qD, qF, qU, tmax, want_ks=False, boot=NBOOT // 4, rng=rng,
                 clusters=[list(ch) for ch in chains])
    S["cluster bootstrap (junction chains)"] = {k: v["se"] for k, v in pc["boot"].items()}
    L.append("sens cluster-bootstrap SE (junction chains): " + ", ".join(f"{k}={v['se']:.3g}" for k, v in pc["boot"].items()))
    for d in DCORE_SENS:
        for sm in SMOOTH_SENS:
            if d == DCORE and sm == SMOOTH_CORE:
                continue
            r = analyse(s10, step, qD, qF, qU, tmax, dcore=d, smooth_us=sm, want_ks=False)
            S[f"core d={d} smooth={sm}us"] = {k: r[k] for k in ("kappa_core", "n_core_transitions", "ratio_core_tail", "w_dag")}
            L.append(f"sens cores d={d}nm smooth={sm}us: kappa_core={r['kappa_core']:.4g} n={r['n_core_transitions']} "
                     f"ratio={r['ratio_core_tail']:.3f} w_dag={r['w_dag']:.2g}")
    # ---- illustration: threshold dwell rate vs resolution (per record, no cross-record pairs)
    out["threshold_dwell_rate"] = {}
    for w in (1, 10, 100):
        P = block_avg(a, w) > qD
        flips = int(np.count_nonzero(np.diff(P.astype(np.int8), axis=0)))
        TR, TO = P.sum() * w * DT0, (~P).sum() * w * DT0
        rate = (flips / 2) / TR + (flips / 2) / TO
        out["threshold_dwell_rate"][f"{w}us"] = dict(flips=flips, rate=float(rate), ratio_to_kappa=float(rate / prim["kappa_tail"]))
        L.append(f"threshold dwell rate at {w} us: {rate:.4g} s^-1 ({flips} flips; {rate / prim['kappa_tail']:.3g} x kappa_tail)")
    # ---- conclusions (computed from the rows above; names say what is tested)
    se_r = max(prim["boot"]["ratio_core_tail"]["se"], calib["ratio_core_tail"]["sd"])
    se_g = max(prim["boot"]["eq16_gap"]["se"], calib["eq16_gap"]["sd"])   # same rule as the core/tail ratio
    concl = dict(
        T1_monotonicity_not_rejected=bool(prim["max_keff_rise"] <= calib["max_keff_rise"]["p95"]),
        T1b_crosscorr_symmetry_short_not_rejected_signflip=bool(prim["xc"]["max_short"] <= prim["xc"]["flip_p95_short"]),
        T1b_crosscorr_symmetry_long_not_rejected_signflip=bool(prim["xc"]["max_long"] <= prim["xc"]["flip_p95_long"]),
        T2_tail_window_found=bool(prim["valid"]),
        T5_core_tail_consistent_2se=bool(abs(prim["ratio_core_tail"] - calib["ratio_core_tail"]["mean"]) < 2 * se_r),
        Eq16_gap_consistent_2se=bool(abs(prim["eq16_gap"] - calib["eq16_gap"]["mean"]) < 2 * se_g),
        T8_core_dwells_exponential_not_rejected=bool(prim["ks_D"] <= calib["ks_D"]["p95"]),
        T7_occupation_spread_within_null=bool(out["T7"]["occupation_sd"] <= calib["occupation_sd_per_record"]["p95"]),
        T7_force_proxy_correlation_significant=bool(out["T7"]["logit_vs_peakF_p"] < 0.05))
    out["conclusion"] = concl
    L.append("CONCLUSION: " + json.dumps(concl))
    (HERE / "results_hairpin.json").write_text(json.dumps(out, indent=1, default=float))
    (HERE / "hairpin_out.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def fmt(r):
    keys = ("kappa_tail", "f", "tau_int", "kappa_tau", "one_minus_f", "eq16_gap", "decay_before_20us", "decay_before_ta",
            "tau_int_tail_share", "fast_part", "t_a", "t_b",
            "kappa_core", "n_core_transitions", "ratio_core_tail", "w_dag", "occupation")
    s = ", ".join(f"{k}={r[k]:.5g}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in keys if k in r)
    return s + f", kappa_rec={r['rec']['kappa_tail']:.4g}" + ("" if r.get("valid", True) else f", INVALID ({r.get('reason')})")


if __name__ == "__main__":
    main()
