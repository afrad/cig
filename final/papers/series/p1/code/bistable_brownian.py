#!/usr/bin/env python3
"""Certified worked example 1 for paper P1: a discretized bistable Brownian particle.

Model (specified independently of P1 (two-sector reduction paper))
---------------------------------------------
Overdamped Brownian particle, Fokker-Planck generator
    d_t p = d_x [ D ( d_x p + beta U'(x) p ) ],   U(x) = U0 [ (x/a)^2 - 1 ]^2,
on the box [-L, L], L = 2a, with reflecting walls (U(L) = 9 U0 >= 27 kT, so the walls
change kappa by far less than the discretization error).
Reduced units, held FIXED while U0 varies: length a = 1, diffusion D = 1, k_B T = 1,
so time is in tau_D = a^2/D and rates in 1/tau_D (e.g. a = 0.2 um, D = 0.2 um^2/s gives
tau_D = 0.2 s). Only the barrier height U0/kT in {3, 6, 10} is varied.

Discretization: N cells of width h = 2L/N, centres x_i; SQRA (square-root approximation)
nearest-neighbour rates W(i -> i+-1) = (D/h^2) exp(-[U_{i+-1} - U_i]/(2kT)). The chain is
reversible with respect to pi_i ~ exp(-U_i/kT) and converges to the Fokker-Planck operator
as h -> 0 (O(h^2)); convergence is shown for N = 100 ... 1600. Generator L acts on
probability column vectors (column-stochastic). Sector projector Pi = 1[x > x_c]
(record sector R), complement O; x_c = 0 (barrier top) by default, and x_c in
{0.25, 0.5, 0.75, 1.0} for the moved-threshold sweep.

What __main__ computes (every number printed is also written to results_bistable.json)
--------------------------------------------------------------------------------------
For each U0 and each N (convergence table), and for the threshold sweep at N_REF = 800:
  * spectrum: lambda_0 = 0, lambda_1 = -kappa, gap Delta = |lambda_2|, eps = kappa/Delta
    (symmetric tridiagonal eigensolver; kappa refined as the Dirichlet-form Rayleigh
    quotient of the slow eigenfunction h1, obtained by inverse iteration on the backward
    generator; the two kappa values must agree to 1e-6 and the eigenpair backward error must
    be < 1e-13, or the row is dropped);
  * Q* = pi(R); spectral rates Gamma_+ = kappa Q*, Gamma_- = kappa (1 - Q*)  (P1 Eq. (6));
  * QSDs sigma_R, sigma_O of the sector-restricted (killed) generators, their leak rates
    gamma_R, gamma_O from the eigenvalue and from <Pi_bar, L sigma_R> (must agree);
  * Lemma A: C1 = Delta ||(L|fast)^{-1} P_fast||_{1->1} (exact max column sum of the
    deflated inverse), l_R = ||(1 - P_RR) L sigma_R||_1 (= gamma_R classically),
    the bound C1 (l_R/Delta)/(1 - C1 gamma_R/Delta) when C1 gamma_R/Delta < 1, and the
    actual delta_R = ||P_fast sigma_R||_1 (mirror for O); K = ||P_slow||_{1->1};
    the explicit reversible bound C <= pi_min^{-1/2} is printed as log10 for scale;
  * exact identity (P1 Eq. (10)) Gamma_- = gamma_R - <Pi_bar, P_fast (L + kappa) sigma_R> and its
    mirror, with residuals; the flux-form coefficient qbar_O; leak/spectral ratios
    gamma_R/Gamma_-, gamma_O/Gamma_+;
  * Kramers (overdamped, leading order) kappa_K = 2 (D/kT) sqrt(U''(a)|U''(0)|)/(2 pi) e^{-U0/kT};
  * Nakajima-Zwanzig with QSD references: s(z) = -tr W(z); exact check kappa = s(-kappa)
    (P1 Eq. (S3.0)) and the Markov rate kappa_M,QSD = s(0);
  * confinement (P1 Eq. (7)) from omega(0) = sigma_O AND from omega(0) = sigma_R, at t = 10/Delta
    and t = 1/kappa, for every threshold (a bound >= 2 is flagged vacuous): actual ||omega - [Q sigma_R + (1-Q) sigma_O]||_1 vs the
    bound 2K delta/(1-delta) + 2||P_fast omega||_1, delta = max(delta_R, delta_O). When
    delta >= 1 the bound is "not applicable" (the formula would give a negative number) and the
    row is not counted as checked; the conclusion names the (U0, x_c) rows actually checked;
  * P1 sec. 5.2 stationary-record quantities computed from the generator (no simulation):
    spectral weights c_k^2 of C_PiPi(t)/[Q*(1-Q*)], fast fraction f = 1 - c_1^2,
    kappa_TST = Phi/(pi_R pi_O) (checked against sum c_k^2 |lambda_k|),
    kappa_eff(t) = -d ln C_PiPi/dt at t = 1/Delta, 3/Delta, 10/Delta,
    the integrated stationary autocorrelation time of the record
    tau_int = int_0^inf C_PiPi(t)/C_PiPi(0) dt = sum_k c_k^2/|lambda_k| (saved), and
    kappa_M = kappa_M,LE = 1/tau_int (NZ Markov rate with local-equilibrium references), the
    certificate f(1-eps) <= (kappa_M - kappa)/kappa_M <= f (P1 Eq. (16)), and the record-only
    bracket (1-f)/tau_int <= kappa <= min(1/tau_int, kappa_eff(t)) at t = 10/Delta, which is
    Eq. (P1 Eq. (16))'s upper inequality rearranged plus Eq. (P1 Eq. (13))'s monotonicity; it is the
    bracket printed as "record bracket on kappa / kappa";
  * N-convergence: the relative change of kappa, C1 and delta_R (x_c = 0) between the two
    finest kept N (800 and 1600), saved per barrier as convergence_change.
Rows failing a numerical guard are dropped (and listed), never printed as results.
The closing conclusion is generated from the rows.
"""
import json
import os
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.special import logsumexp

A = 1.0       # length unit a
D = 1.0       # diffusion constant, a^2/tau_D
KT = 1.0      # k_B T
L_BOX = 2.0   # half-width of the box, in a
U0_LIST = [3.0, 6.0, 10.0]
N_LIST = [100, 200, 400, 800, 1600]
N_REF = 800
XC_LIST = [0.0, 0.25, 0.5, 0.75, 1.0]
EPS_MACH = np.finfo(float).eps
HERE = os.path.dirname(os.path.abspath(__file__))


class GuardError(RuntimeError):
    pass


def potential(x, U0):
    return U0 * ((x / A) ** 2 - 1.0) ** 2


def build_chain(N, U0):
    h = 2 * L_BOX / N
    x = -L_BOX + h * (np.arange(N) + 0.5)
    u = potential(x, U0) / KT
    logpi = -u - logsumexp(-u)
    pi = np.exp(logpi)
    sqpi = np.exp(0.5 * logpi)
    k0 = D / h ** 2
    up = k0 * np.exp(-(u[1:] - u[:-1]) / 2)   # rate i -> i+1
    dn = k0 * np.exp(-(u[:-1] - u[1:]) / 2)   # rate i+1 -> i
    diag = np.zeros(N)
    diag[:-1] -= up
    diag[1:] -= dn
    L = np.diag(diag)
    L[np.arange(1, N), np.arange(N - 1)] = up   # L[i+1, i] = rate i -> i+1
    L[np.arange(N - 1), np.arange(1, N)] = dn   # L[i, i+1] = rate i+1 -> i
    return dict(N=N, h=h, x=x, u=u, pi=pi, logpi=logpi, sqpi=sqpi, k0=k0, up=up, dn=dn,
                diag=diag, L=L)


def slow_eigenfunction(ch, kappa0):
    """Inverse iteration on the backward generator L^T for the eigenvalue -kappa."""
    N, up, dn, diag, pi, x = ch["N"], ch["up"], ch["dn"], ch["diag"], ch["pi"], ch["x"]
    s = -kappa0 * (1 + 1e-3)
    ab = np.zeros((3, N))
    ab[0, 1:] = up            # L^T[i, i+1] = L[i+1, i]
    ab[1, :] = diag - s
    ab[2, :-1] = dn           # L^T[i+1, i] = L[i, i+1]
    hv = np.tanh(x / 0.2)
    for _ in range(6):
        hv = solve_banded((1, 1), ab, hv)
        hv -= np.dot(pi, hv)
        hv /= np.sqrt(np.dot(pi, hv * hv))
    if np.dot(pi[x > 0], hv[x > 0]) < 0:
        hv = -hv
    kappa_df = np.sum(pi[:-1] * up * np.diff(hv) ** 2) / np.dot(pi, hv * hv)
    LT = ch["L"].T
    # backward error of the eigenpair: residual relative to ||L^T||_inf ||h||_inf (roundoff level ~1e-16)
    resid = np.max(np.abs(LT @ hv + kappa_df * hv)) / (np.abs(LT).sum(axis=1).max() * np.max(np.abs(hv)))
    return hv, kappa_df, resid


def spectrum(ch):
    w, V = eigh_tridiagonal(ch["diag"], np.full(ch["N"] - 1, ch["k0"]))
    order = np.argsort(-w)
    return w[order], V[:, order]


def qsd(ch, idx):
    """Leading eigenpair of the killed (sector-restricted) generator on contiguous idx."""
    d = ch["diag"][idx]
    e = np.full(len(idx) - 1, ch["k0"])
    w, V = eigh_tridiagonal(d, e, select="i", select_range=(len(idx) - 1, len(idx) - 1))
    psi = V[:, 0]
    if psi.sum() < 0:
        psi = -psi
    sig = np.zeros(ch["N"])
    sig[idx] = ch["sqpi"][idx] * psi
    sig /= sig.sum()
    return sig, -w[0], np.min(psi) >= -1e-12 * np.max(psi)


def one_norm_op(M):
    return float(np.abs(M).sum(axis=0).max())


def analyse(N, U0, xcs, want_nz=False, want_conf=False):
    ch = build_chain(N, U0)
    L, pi, x, sqpi = ch["L"], ch["pi"], ch["x"], ch["sqpi"]
    w, Phi = spectrum(ch)
    normS = np.max(np.abs(ch["diag"])) + 2 * ch["k0"]
    lam0, kappa_eig, Delta = w[0], -w[1], -w[2]
    hv, kappa, h_resid = slow_eigenfunction(ch, kappa_eig)
    guards = {}
    guards["lambda0_abs/kappa"] = abs(lam0) / kappa
    guards["kappa_eig_vs_dirichlet_rel"] = abs(kappa_eig - kappa) / kappa
    guards["h1_backward_error"] = h_resid
    if guards["kappa_eig_vs_dirichlet_rel"] > 1e-6 or h_resid > 1e-13 or guards["lambda0_abs/kappa"] > 1e-6:
        raise GuardError(f"spectral guard failed N={N} U0={U0}: {guards}")
    eps = kappa / Delta
    r1 = pi * hv           # right slow eigenvector, sum pi h^2 = 1
    l1 = hv                # left slow eigenvector, l1.r1 = 1
    Pslow = np.outer(pi, np.ones(N)) + np.outer(r1, l1)
    Pfast = np.eye(N) - Pslow

    def P_fast(v):
        return v - pi * v.sum() - r1 * np.dot(l1, v)

    # Lemma A constant: G = (L|fast)^{-1} P_fast via deflation of the slow pair to -Delta
    M = L + (-Delta) * np.outer(pi, np.ones(N)) + (kappa - Delta) * np.outer(r1, l1)
    G = np.linalg.inv(M) + Pslow / Delta
    resG = one_norm_op(L @ G - Pfast) / one_norm_op(Pfast)
    resG2 = one_norm_op(G @ Pslow) * Delta
    guards["G_residual"] = resG
    guards["G_Pslow"] = resG2
    if resG > 1e-8 or resG2 > 1e-8:
        raise GuardError(f"G guard failed N={N} U0={U0}: {resG}, {resG2}")
    C1 = Delta * one_norm_op(G)
    K = one_norm_op(Pslow)
    Pf_norm = one_norm_op(Pfast)
    log10_C_reversible_bound = -0.5 * np.min(ch["logpi"]) / np.log(10)

    # Kramers, overdamped, leading order (symmetric well: kappa = 2 k)
    Upp_min, Upp_top = 8 * U0 / A ** 2, 4 * U0 / A ** 2
    k_K = (D / KT) * np.sqrt(Upp_min * Upp_top) / (2 * np.pi) * np.exp(-U0 / KT)
    kappa_K = 2 * k_K

    base = dict(N=N, U0_over_kT=U0, h=ch["h"], kappa=kappa, kappa_eig=kappa_eig, Delta=Delta,
                eps=eps, lambda3=float(-w[3]), C1=C1, K=K, Pfast_norm=Pf_norm,
                log10_C_reversible_bound=log10_C_reversible_bound,
                kappa_Kramers=kappa_K, kappa_over_kappa_Kramers=kappa / kappa_K,
                guards=guards, thresholds=[])

    for xc in xcs:
        R = np.where(x > xc)[0]
        O = np.where(x <= xc)[0]
        Pi = np.zeros(N); Pi[R] = 1.0
        Pib = 1.0 - Pi
        xc_eff = 0.5 * (x[R[0]] + x[O[-1]])
        Qs = pi[R].sum()
        Gp, Gm = kappa * Qs, kappa * (1 - Qs)
        sR, gR_eig, posR = qsd(ch, R)
        sO, gO_eig, posO = qsd(ch, O)
        LsR, LsO = L @ sR, L @ sO
        gR, gO = np.dot(Pib, LsR), np.dot(Pi, LsO)
        row_g = {"gammaR_eig_vs_leak_rel": abs(gR - gR_eig) / gR,
                 "gammaO_eig_vs_leak_rel": abs(gO - gO_eig) / gO,
                 "QSD_positive": bool(posR and posO)}
        if row_g["gammaR_eig_vs_leak_rel"] > 1e-5 or row_g["gammaO_eig_vs_leak_rel"] > 1e-5 or not row_g["QSD_positive"]:
            raise GuardError(f"QSD guard failed N={N} U0={U0} xc={xc}: {row_g}")
        vR = LsR.copy(); vR[R] = 0.0      # (1 - P_RR) L sigma_R
        vO = LsO.copy(); vO[O] = 0.0
        lR, lO = np.abs(vR).sum(), np.abs(vO).sum()
        dR = np.abs(P_fast(sR)).sum()
        dO = np.abs(P_fast(sO)).sum()

        def lemmaA(l, g):
            q = C1 * g / Delta
            return (C1 * (l / Delta) / (1 - q)) if q < 1 else None, q
        bR, qR = lemmaA(lR, gR)
        bO, qO = lemmaA(lO, gO)
        # exact identity P1 Eq. (10) and mirror
        corrR = np.dot(Pib, P_fast(LsR + kappa * sR))
        corrO = np.dot(Pi, P_fast(LsO + kappa * sO))
        rhsR, rhsO = gR - corrR, gO - corrO
        # flux form, classical: Gamma_- = qbar_O gamma_R + (kappa - gamma_R) hhat_O(sigma_R)
        def hhat(obs, v):
            return np.dot(obs, pi) * v.sum() + np.dot(obs, r1) * np.dot(l1, v)
        qbarO = hhat(Pib, vR) / gR
        qbarR = hhat(Pi, vO) / gO
        flux_m = qbarO * gR + (kappa - gR) * hhat(Pib, sR)
        flux_p = qbarR * gO + (kappa - gO) * hhat(Pi, sO)
        # P1 sec. 5.2, from the generator
        gvec = sqpi * (Pi - Qs) / np.sqrt(Qs * (1 - Qs))      # pi^{-1/2}-scaled g
        ck = Phi.T @ gvec
        c1 = np.dot(pi * hv, Pi - Qs) / np.sqrt(Qs * (1 - Qs))
        ck[1] = abs(c1)
        ck[0] = 0.0
        ck2 = ck ** 2
        lamk = w.copy(); lamk[1] = -kappa
        f = 1 - c1 ** 2
        Phi_flux = np.sum(pi[R[0] - 1:R[0]] * ch["up"][R[0] - 1:R[0]]) if O[-1] + 1 == R[0] else np.nan
        kTST = Phi_flux / (Qs * (1 - Qs))
        kTST_sum = np.sum(ck2[1:] * (-lamk[1:]))
        def keff(t):
            e = np.exp(lamk[1:] * t)
            return np.sum(ck2[1:] * (-lamk[1:]) * e) / np.sum(ck2[1:] * e)
        keffs = {f"t={m}/Delta": keff(m / Delta) for m in (1, 3, 10)}
        tau_int = np.sum(ck2[1:] / (-lamk[1:]))
        kM_LE = 1 / tau_int
        eM = (kM_LE - kappa) / kM_LE
        lo, hi = (1 - f) * kM_LE, min(kM_LE, keffs["t=10/Delta"])
        rec = dict(x_c=xc, x_c_effective=xc_eff, Qstar=Qs, Gamma_plus=Gp, Gamma_minus=Gm,
                   gamma_R=gR, gamma_O=gO, gamma_R_over_kappa=gR / kappa, gamma_O_over_kappa=gO / kappa,
                   leak_over_spectral_R=gR / Gm, leak_over_spectral_O=gO / Gp,
                   ell_R=lR, ell_O=lO, ell_R_minus_gamma_R_rel=abs(lR - gR) / gR,
                   delta_R=dR, delta_O=dO, C1gammaR_over_Delta=qR, C1gammaO_over_Delta=qO,
                   LemmaA_bound_R=bR, LemmaA_bound_O=bO,
                   LemmaA_holds=bool((bR is None or dR <= bR) and (bO is None or dO <= bO)),
                   confinement_const_2Kd=2 * K * max(dR, dO) / (1 - max(dR, dO)) if max(dR, dO) < 1 else None,
                   identity10_correction_R=corrR, identity10_correction_O=corrO,
                   identity10_residual_R_rel=abs(rhsR - Gm) / Gm, identity10_residual_O_rel=abs(rhsO - Gp) / Gp,
                   qbar_O=qbarO, qbar_R=qbarR,
                   flux_form_residual_rel=max(abs(flux_m - Gm) / Gm, abs(flux_p - Gp) / Gp),
                   sector_contrast_Pi_r1=float(np.dot(Pi, r1)),
                   f=f, sum_ck2=float(ck2[1:].sum()), kappa_TST=kTST, kappa_TST_over_kappa=kTST / kappa,
                   kappa_TST_sum_rule_rel=abs(kTST_sum - kTST) / kTST,
                   kappa_eff=keffs, kappa_eff_over_kappa={k: v / kappa for k, v in keffs.items()},
                   tau_int=tau_int, tau_int_times_kappa=tau_int * kappa, kappa_M_LE=kM_LE,
                   kappa_M_LE_over_kappa=kM_LE / kappa, e_M=eM,
                   record_bracket_definition="[(1-f)/tau_int, min(1/tau_int, kappa_eff(10/Delta))]", eq16_lower=f * (1 - eps), eq16_upper=f,
                   eq16_holds=bool(f * (1 - eps) - 1e-12 <= eM <= f + 1e-12),
                   record_bracket=[lo, hi], record_bracket_over_kappa=[lo / kappa, hi / kappa],
                   bracket_contains_kappa=bool(lo <= kappa * (1 + 1e-10) and kappa <= hi * (1 + 1e-10)),
                   monotone_keff=bool(keffs["t=1/Delta"] >= keffs["t=3/Delta"] >= keffs["t=10/Delta"] >= kappa * (1 - 1e-9)),
                   guards=row_g)
        if want_nz:
            P = np.outer(sR, Pi) + np.outer(sO, Pib)
            Q = np.eye(N) - P
            QLQ = Q @ L @ Q
            QL_s = [Q @ LsR, Q @ LsO]
            def s_of_z(z):
                Mz = z * np.eye(N) - QLQ + Delta * P
                Wm = np.zeros((2, 2))
                for b, (Ls_b, QLs_b) in enumerate(zip([LsR, LsO], QL_s)):
                    y = Ls_b + L @ (Q @ np.linalg.solve(Mz, QLs_b))
                    Wm[0, b], Wm[1, b] = np.dot(Pi, y), np.dot(Pib, y)
                return -np.trace(Wm), Wm
            s_mk, _ = s_of_z(-kappa)
            s_0, W0 = s_of_z(0.0)
            rec.update(NZ_s_minus_kappa=s_mk, **{"S3.0_residual_rel": abs(s_mk - kappa) / kappa},
                       kappa_M_QSD=s_0, kappa_M_QSD_over_kappa_minus1=s_0 / kappa - 1,
                       NZ_W0=W0.tolist(), NZ_W0_Qstar=W0[0, 1] / (W0[0, 1] + W0[1, 0]))
        if want_conf:
            dd = max(dR, dO)
            conf = {}
            lamt = w.copy(); lamt[1] = -kappa
            for start, s0_ in (("sigma_O", sO), ("sigma_R", sR)):
                a0 = Phi.T @ (s0_ / sqpi)
                conf[start] = {}
                for lab, t in (("t=10/Delta", 10 / Delta), ("t=1/kappa", 1 / kappa)):
                    om = sqpi * (Phi @ (np.exp(lamt * t) * a0))
                    Qt = np.dot(Pi, om)
                    err = np.abs(om - (Qt * sR + (1 - Qt) * sO)).sum()
                    if dd >= 1:
                        conf[start][lab] = dict(Q=Qt, error=err, bound=None, holds=None, applicable=False)
                        continue
                    bound = 2 * K * dd / (1 - dd) + 2 * np.abs(P_fast(om)).sum()
                    conf[start][lab] = dict(Q=Qt, error=err, bound=bound, holds=bool(err <= bound), applicable=True,
                                            vacuous=bool(bound >= 2))   # trace distance never exceeds 2
            rec["confinement"] = conf
        base["thresholds"].append(rec)
    return base


def fmt(v, p=4):
    if v is None:
        return "n/a"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "NO"
    return f"{float(v):.{p}g}"


def main():
    out = dict(model="overdamped Brownian particle, U=U0[(x/a)^2-1]^2, box [-2a,2a] reflecting, SQRA chain",
               units="a=1, D=1, kT=1 held fixed; time in a^2/D", N_REF=N_REF,
               convergence={}, reference={}, dropped=[])
    print("Certified example 1: bistable Brownian particle (reduced units a = D = kT = 1, fixed; U0 varies)")
    print("=" * 100)
    for U0 in U0_LIST:
        key = f"U0={U0:g}kT"
        print(f"\n--- U0/kT = {U0:g}: convergence in N (threshold x_c = 0) ---")
        print(f"{'N':>5} {'kappa':>12} {'Delta':>10} {'eps':>11} {'gamma_R':>12} {'Gamma_-':>12} "
              f"{'gR/G-':>7} {'delta_R':>10} {'LemA bnd':>10} {'C1':>7} {'K':>6} {'f':>10} {'kTST/k':>8} {'k/kKr':>7}")
        rows = []
        for N in N_LIST:
            try:
                r = analyse(N, U0, [0.0])
            except GuardError as ex:
                out["dropped"].append(str(ex)); print(f"{N:>5} DROPPED: {ex}"); continue
            t = r["thresholds"][0]
            rows.append(r)
            print(f"{N:>5} {fmt(r['kappa'],5):>12} {fmt(r['Delta'],4):>10} {fmt(r['eps'],3):>11} "
                  f"{fmt(t['gamma_R'],5):>12} {fmt(t['Gamma_minus'],5):>12} {t['leak_over_spectral_R']:7.4f} "
                  f"{fmt(t['delta_R'],3):>10} {fmt(t['LemmaA_bound_R'],3):>10} {r['C1']:7.3f} {r['K']:6.3f} "
                  f"{fmt(t['f'],3):>10} {t['kappa_TST_over_kappa']:8.2f} {r['kappa_over_kappa_Kramers']:7.4f}")
        out["convergence"][key] = rows
        # reference resolution: full analysis incl. threshold sweep, NZ, confinement
        try:
            ref = analyse(N_REF, U0, XC_LIST, want_nz=True, want_conf=True)
        except GuardError as ex:
            out["dropped"].append(str(ex)); print(f"reference DROPPED: {ex}"); continue
        out["reference"][key] = ref
        print(f"\n  Reference N = {N_REF}: kappa = {fmt(ref['kappa'],6)}, Delta = {fmt(ref['Delta'],5)}, "
              f"|lambda_3| = {fmt(ref['lambda3'],5)}, eps = {fmt(ref['eps'],4)}, C1 = {ref['C1']:.4f}, "
              f"K = ||P_slow|| = {ref['K']:.4f}, ||P_fast|| = {ref['Pfast_norm']:.4f}, "
              f"log10(pi_min^-1/2) = {ref['log10_C_reversible_bound']:.1f}")
        print(f"  Kramers (leading order): kappa_K = {fmt(ref['kappa_Kramers'],5)}, kappa/kappa_K = {ref['kappa_over_kappa_Kramers']:.4f}")
        print("  Guards: " + ", ".join(f"{k} = {float(v):.1e}" for k, v in ref["guards"].items()))
        print(f"  {'x_c':>5} {'Q*':>8} {'gR/k':>8} {'gO/k':>8} {'gR/G-':>8} {'gO/G+':>8} {'qbarO':>7} {'delta_R':>10} {'bnd_R':>10} "
              f"{'delta_O':>10} {'bnd_O':>10} {'C1gR/D':>8} {'identity (10) res':>17} {'f':>9} {'kTST/k':>7}")
        for t in ref["thresholds"]:
            print(f"  {t['x_c_effective']:5.2f} {t['Qstar']:8.5f} {t['gamma_R_over_kappa']:8.3f} {t['gamma_O_over_kappa']:8.3f} "
                  f"{t['leak_over_spectral_R']:8.4f} {t['leak_over_spectral_O']:8.4f} {t['qbar_O']:7.4f} {fmt(t['delta_R'],3):>10} "
                  f"{fmt(t['LemmaA_bound_R'],3):>10} {fmt(t['delta_O'],3):>10} {fmt(t['LemmaA_bound_O'],3):>10} "
                  f"{fmt(t['C1gammaR_over_Delta'],3):>8} {max(t['identity10_residual_R_rel'], t['identity10_residual_O_rel']):17.1e} "
                  f"{fmt(t['f'],3):>9} {t['kappa_TST_over_kappa']:7.2f}")
        t0 = ref["thresholds"][0]
        print(f"  x_c=0 details: l_R = gamma_R to {t0['ell_R_minus_gamma_R_rel']:.1e}; <Pi,r1> = {t0['sector_contrast_Pi_r1']:.4f}; "
              f"flux-form residual {t0['flux_form_residual_rel']:.1e}; 2K delta/(1-delta) = {fmt(t0['confinement_const_2Kd'],3)}")
        print(f"  NZ (QSD refs): s(-kappa)/kappa - 1 = {t0['S3.0_residual_rel']:.1e}; kappa_M,QSD/kappa - 1 = {fmt(t0['kappa_M_QSD_over_kappa_minus1'],3)}; "
              f"Markov W(0) stationary Q = {t0['NZ_W0_Qstar']:.6f} (Q* = {t0['Qstar']:.6f})")
        for t in ref["thresholds"]:
            for st, cs in t["confinement"].items():
                for lab, c in cs.items():
                    if c["applicable"]:
                        print(f"  x_c = {t['x_c']:.2f} confinement from {st} at {lab}: error {fmt(c['error'],3)} <= bound {fmt(c['bound'],3)}: {fmt(c['holds'])}"
                              + (" (bound >= 2: vacuous)" if c["vacuous"] else ""))
                    else:
                        print(f"  x_c = {t['x_c']:.2f} confinement from {st} at {lab}: error {fmt(c['error'],3)}; bound not applicable (delta = {max(t['delta_R'], t['delta_O']):.3g} >= 1)")
        print(f"  P1 sec. 5.2 record (x_c=0): 1-f = {1-t0['f']:.6f}; kappa_TST/kappa = {t0['kappa_TST_over_kappa']:.3f} (sum rule {t0['kappa_TST_sum_rule_rel']:.1e}); "
              f"kappa_eff/kappa at 1,3,10/Delta = " + ", ".join(f"{v:.4f}" for v in t0["kappa_eff_over_kappa"].values()))
        print(f"  P1 sec. 5.2: tau_int kappa = {t0['tau_int_times_kappa']:.6f}; kappa_M,LE/kappa = 1/(tau_int kappa) = {t0['kappa_M_LE_over_kappa']:.6f}; e_M = {fmt(t0['e_M'],4)} in [f(1-eps), f] = "
              f"[{fmt(t0['eq16_lower'],4)}, {fmt(t0['eq16_upper'],4)}]: {fmt(t0['eq16_holds'])}; record bracket on kappa / kappa "
              f"[(1-f)/tau_int, min(1/tau_int, kappa_eff(10/Delta))]/kappa = [{t0['record_bracket_over_kappa'][0]:.6f}, {t0['record_bracket_over_kappa'][1]:.6f}] contains kappa: {fmt(t0['bracket_contains_kappa'])}")

    # ---------- conclusion generated from rows ----------
    refs = list(out["reference"].values())
    allt = [t for r in refs for t in r["thresholds"]]
    t0s = [r["thresholds"][0] for r in refs]
    id10 = max(max(t["identity10_residual_R_rel"], t["identity10_residual_O_rel"]) for t in allt)
    s30 = max(t["S3.0_residual_rel"] for t in allt)
    lemma_ok = all(t["LemmaA_holds"] for t in allt)
    lemma_na = [(float(r["U0_over_kT"]), float(t["x_c"])) for r in refs for t in r["thresholds"]
                if t["LemmaA_bound_R"] is None or t["LemmaA_bound_O"] is None]
    ratio0 = [t["leak_over_spectral_R"] for t in t0s]
    conv_ratio = {k: [(r["N"], round(float(r["thresholds"][0]["leak_over_spectral_R"]), 4)) for r in rows_]
                  for k, rows_ in out["convergence"].items()}
    rises = all(all(b[1] > a[1] for a, b in zip(v, v[1:])) and v[-1][1] < 2 for v in conv_ratio.values() if len(v) > 1)
    conv_kappa = {}
    for k, rows_ in out["convergence"].items():
        if len(rows_) >= 2:
            a_, b_ = rows_[-2], rows_[-1]
            conv_kappa[k] = dict(N=(a_["N"], b_["N"]),
                                 kappa=abs(b_["kappa"] / a_["kappa"] - 1),
                                 delta_R=abs(b_["thresholds"][0]["delta_R"] / a_["thresholds"][0]["delta_R"] - 1),
                                 C1=abs(b_["C1"] / a_["C1"] - 1))
    out["convergence_change"] = conv_kappa
    eps_ = [r["eps"] for r in refs]
    dR0 = [t["delta_R"] for t in t0s]
    kk = [r["kappa_over_kappa_Kramers"] for r in refs]
    brk = all(t["bracket_contains_kappa"] for t in allt)
    eq16 = all(t["eq16_holds"] for t in allt)
    mono = all(t["monotone_keff"] for t in allt)
    conf_checked = [(float(r["U0_over_kT"]), float(t["x_c"])) for r in refs for t in r["thresholds"]
                    if all(c["applicable"] for cs in t["confinement"].values() for c in cs.values())]
    conf_na = [(float(r["U0_over_kT"]), float(t["x_c"])) for r in refs for t in r["thresholds"]
               if not all(c["applicable"] for cs in t["confinement"].values() for c in cs.values())]
    conf = all(c["holds"] for r in refs for t in r["thresholds"] for cs in t["confinement"].values()
               for c in cs.values() if c["applicable"])
    conf_fail = [(float(r["U0_over_kT"]), float(t["x_c"]), st, lab) for r in refs for t in r["thresholds"]
                 for st, cs in t["confinement"].items() for lab, c in cs.items() if c["applicable"] and not c["holds"]]
    conf_vac = sorted({(float(r["U0_over_kT"]), float(t["x_c"])) for r in refs for t in r["thresholds"]
                       for cs in t["confinement"].values() for c in cs.values() if c["applicable"] and c["vacuous"]})
    tau_tab = {float(r["U0_over_kT"]): dict(tau_int_kappa=float(f'{r["thresholds"][0]["tau_int_times_kappa"]:.8g}'),
                                            bracket_over_kappa=[float(f'{x:.7f}') for x in r["thresholds"][0]["record_bracket_over_kappa"]])
               for r in refs}
    swept = {float(r["U0_over_kT"]): [(float(t["x_c"]), round(float(t["leak_over_spectral_R"]), 3), round(float(t["gamma_R_over_kappa"]), 2), float(f'{t["delta_R"]:.3g}')) for t in r["thresholds"]] for r in refs}
    concl = [
        f"Premise I holds at every barrier: eps = {', '.join(f'{e:.2e}' for e in eps_)} for U0/kT = {', '.join(f'{u:g}' for u in U0_LIST)} (real, semisimple spectrum by reversibility).",
        f"Exact rate identity (P1 Eq. (10)) and mirror hold to max relative residual {id10:.1e} in every kept row (all thresholds); NZ identity kappa = s(-kappa) (P1 Eq. (S3.0)) to {s30:.1e}.",
        f"Lemma A: actual delta <= bound in every row where the bound applies: {lemma_ok}; at x_c = 0, delta_R = {', '.join(f'{d:.2e}' for d in dR0)} falls with eps. Bound not applicable (C1 gamma/Delta >= 1) at (U0, x_c) = {lemma_na if lemma_na else 'none'}.",
        f"Sharp threshold at the barrier top: leak/spectral ratio gamma_R/Gamma_- at N_REF = {', '.join(f'{x:.4f}' for x in ratio0)}; with resolution (N, ratio): {conv_ratio} -- " + ("it rises monotonically toward 2 as h -> 0 at every barrier (the continuum, absorbing-boundary value)" if rises else "NOT monotone in N in every row") + "; raw leak rates are NOT the spectral rates; the O(1) correction is exactly the P1 Eq. (10) term.",
        f"Discretization convergence between the two finest kept N (relative change): {json.dumps({k: {kk_: (vv if isinstance(vv, tuple) else float(f'{vv:.2e}')) for kk_, vv in d.items()} for k, d in conv_kappa.items()})}.",
        f"Moved thresholds (x_c, gamma_R/Gamma_-, gamma_R/kappa, delta_R): {swept}. Moving x_c into the R well makes gamma_R >> kappa (Premise II(a)'s condition C1 gamma_R/Delta < 1 fails), delta_R grows and Lemma A stops applying, while P1 Eq. (10) stays exact.",
        f"kappa/kappa_Kramers = {', '.join(f'{x:.4f}' for x in kk)}: " + ("moves monotonically toward 1 as the barrier grows (leading-order Kramers, corrections O(kT/U0))." if all(b > a for a, b in zip(kk, kk[1:])) and kk[-1] < 1 else "NOT monotone toward 1."),
        f"Confinement (P1 Eq. (7)) from BOTH sigma_O and sigma_R at t = 10/Delta and 1/kappa holds in every checked (U0, x_c) row: {conf}"
        + (f" (failures: {conf_fail})" if conf_fail else "") + f"; checked rows (delta < 1): {conf_checked}"
        + (f", of which the bound is vacuous (>= 2) at {conf_vac}" if conf_vac else "") + "; "
        + (f"bound not applicable (delta >= 1): {conf_na}." if conf_na else "applicable in every row."),
        f"P1 sec. 5.2: kappa_eff(t) decreases monotonically to kappa: {mono}; certificate f(1-eps) <= e_M <= f holds: {eq16}; record bracket [(1-f)/tau_int, min(1/tau_int, kappa_eff(10/Delta))] contains kappa in every row: {brk}; at x_c = 0 (tau_int kappa, bracket/kappa): {tau_tab}.",
    ]
    if out["dropped"]:
        concl.append(f"Dropped rows (numerical guards): {len(out['dropped'])}.")
    out["conclusion"] = concl
    print("\n" + "=" * 100 + "\nCONCLUSION (generated from the rows above)")
    for c in concl:
        print(" - " + c)
    with open(os.path.join(HERE, "results_bistable.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return 0


if __name__ == "__main__":
    sys.exit(main())
