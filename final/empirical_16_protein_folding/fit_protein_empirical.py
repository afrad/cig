"""
Two-State Protein Folding: kinetic-equilibrium consistency tests
================================================================
Source: Maxwell et al., Protein Science 14, 602-616 (2005), Table 1 (29 of 30 proteins
report both kinetic and equilibrium parameters; Protein G has no equilibrium entry).

The chi = 1 result f_N = sigma(ln(k_f/k_u)) is an algebraic identity for any two-state
system; it is NOT a fit and cannot yield a meaningful R^2. What is tested here is whether
two INDEPENDENTLY measured routes to the same quantities agree:

TEST 1: Delta G consistency. Delta G_kin = RT ln(k_f/k_u) (chevron extrapolation to water) vs
        Delta G_eq (equilibrium denaturation). Reported: per-protein ratios (mean +- SD over
        proteins), the descriptive R^2 = 1 - SS_res/SS_tot about the identity line y = x
        (not a fitted regression R^2), Pearson r, and the slope of y = a x by
        (i) weighted least squares with y-errors only (absolute_sigma=True), with its reduced
            chi-square and the slope error scaled by sqrt(reduced chi-square);
        (ii) orthogonal distance regression (scipy.odr) with errors in BOTH variables, whose
            slope error is scaled by the residual variance (i.e. carries the excess scatter).
        Also y = a x + b by weighted least squares, with its reduced chi-square.
TEST 2: m-value decomposition. m_eq vs (m_f - m_u); the same statistics as TEST 1.
TEST 3: per-protein agreement counts: |kin - eq| < 2 sigma_combined for Delta G and for m.
TEST 4: denaturant-space chi_eff = |m_eq| / |m_f - m_u| (two-state value 1): mean +- SD,
        median, urea / GuHCl subsets (by explicit label) and the unstated-denaturant group (GW1, "n/s").

Data handling: the table below is transcribed AS PRINTED in the source. U1A's m_eq is
printed +8.6 there, while every other m_eq is negative (Maxwell's sign convention). The
script keeps the raw value and builds a normalized copy (sign flipped to the convention);
TESTS 2-4 use the normalized copy, and a note is printed and saved. The magnitude ratio
chi_eff is unaffected by the flip. Zero printed uncertainties (NTL9 m_eq = -2.6 +- 0.0)
are floored at 0.05 (half the last printed digit) in the ODR fits only, where a zero
weight would be infinite.

Caveats carried into every printed conclusion: (a) two-state folders are partly SELECTED by
kinetic-equilibrium agreement, so agreement on such a set is biased toward success;
(b) the scatter exceeds the stated per-protein uncertainties (reduced chi-square >> 1), so
the unscaled weighted-fit slope errors understate the real uncertainty; (c) standard
two-state kinetics predicts the same equalities, so agreement does not discriminate
between theories.

Output: results/protein_empirical_tests.txt (next to this script).

Usage:
    python fit_protein_empirical.py
"""

import numpy as np
from scipy.special import expit
from scipy.optimize import curve_fit
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)   # scipy.odr deprecated in SciPy 1.17, still functional
    from scipy import odr
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# ======================================================================
# Maxwell et al. (2005) Table 1 — values AS PRINTED (raw; all 30 rows checked against
# the source table, 2026-12-09). U1A's m_eq is printed +8.6 and is kept raw here; the sign is
# normalized in normalized_table() below, never silently.
# Columns: ln(kf), err, ln(ku), err, mf, err, mu, err,
#          DG, err, meq, err, denaturant
# ======================================================================

MAXWELL_TABLE1 = {
    "Abp1 SH3":     ( 2.46, 0.06,  -2.72, 0.08,  -6.36, 0.17,  0.83, 0.04,  13.0, 0.8,  -6.9, 0.3,  "GuHCl"),
    "ACBP":          ( 6.96, 0.04,  -3.86, 0.02,  -9.74, 0.09,  4.80, 0.09,  23.7, 0.7, -13.1, 0.3,  "GuHCl"),
    "ADAh2":         ( 6.80, 0.12,  -0.42, 0.18,  -3.12, 0.13,  1.12, 0.05,  17.1, 0.4,  -3.9, 0.1,  "urea"),
    "Apo-azurin":    ( 4.91, 0.09,  -4.02, 0.23,  -8.03, 0.23,  5.06, 0.19,  29.2, 1.5, -17.6, 0.9,  "GuHCl"),
    "CheW":          ( 7.44, 0.31, -12.05, 0.29,  -8.92, 0.29,  5.01, 0.16,  50.2, 0.6, -14.6, 0.2,  "GuHCl"),
    "CI2":           ( 5.75, 0.17, -10.33, 0.56,  -5.70, 0.18,  4.20, 0.25,  32.5, 1.4,  -8.3, 0.3,  "GuHCl"),
    "CTL9":          ( 3.27, 0.06,  -7.85, 0.37,  -3.09, 0.04,  1.38, 0.10,  27.2, 0.3,  -4.4, 0.1,  "urea"),
    "EC298":         ( 9.08, 0.12,   4.49, 0.61,  -8.16, 0.27,  5.95, 0.37,  11.4, 1.6, -14.1, 1.9,  "GuHCl"),
    "FKBP12":        ( 1.60, 0.09,  -8.10, 0.29,  -5.07, 0.14,  2.20, 0.11,  23.4, 0.9,  -6.3, 0.2,  "urea"),
    "Fyn SH3":       ( 4.88, 0.17,  -4.34, 0.37,  -4.92, 0.21,  1.68, 0.17,  20.3, 1.4,  -6.1, 0.4,  "GuHCl"),
    "GW1":           ( 3.98, 0.17,  -1.66, 0.18, -10.12, 0.84,  4.63, 0.18,  15.5, 0.3, -13.9, 0.3,  "n/s"),  # source Table 1 names no denaturant for GW1
    "Im7":           ( 7.20, 0.05,   2.34, 0.04,  -4.68, 0.09,  0.53, 0.02,  11.7, 0.6,  -4.7, 0.2,  "urea"),
    "Im9":           ( 7.33, 0.02,  -1.87, 0.05,  -4.53, 0.01,  0.26, 0.02,  20.9, 0.6,  -4.4, 0.1,  "urea"),
    "lambda-rep":    (10.38, 0.28,   3.21, 0.19,  -7.34, 0.52,  2.86, 0.16,  21.2, 1.9, -10.1, 0.4,  "GuHCl"),
    "L23":           ( 2.02, 0.06,  -3.88, 0.07,  -3.46, 0.09,  1.17, 0.02,  11.3, 1.1,  -3.3, 0.5,  "urea"),
    "mAcP":          (-1.58, 0.18,  -9.00, 0.35,  -1.27, 0.08,  4.12, 0.10,  20.4, 0.2,  -5.3, 0.5,  "urea"),
    "NTL9":          ( 6.55, 0.02,   0.08, 0.13,  -1.84, 0.04,  0.71, 0.04,  17.3, 0.2,  -2.6, 0.0,  "urea"),
    "Protein G":     ( 6.30, 0.08,  -1.72, 0.17,  -7.03, 0.15,  1.38, 0.12,   None, None, None, None, "GuHCl"),
    "Protein L":     ( 4.10, 0.09,  -3.25, 0.10,  -6.38, 0.19,  2.08, 0.05,  19.9, 0.9,  -8.1, 0.4,  "GuHCl"),
    "raf RBD":       ( 8.36, 0.12,  -2.77, 0.65,  -3.39, 0.09,  1.03, 0.20,  26.0, 3.0,  -4.1, 0.5,  "urea"),
    "S6":            ( 6.07, 0.21,  -8.28, 0.49,  -7.04, 0.28,  3.13, 0.22,  34.7, 0.4, -10.0, 0.1,  "GuHCl"),
    "Sho1 SH3":     ( 2.11, 0.23,  -2.49, 0.20,  -6.60, 0.86,  3.09, 0.13,   9.4, 0.9, -13.1, 1.1,  "GuHCl"),
    "Spectrin SH3":  ( 1.05, 0.01,  -4.83, 0.07,  -2.27, 0.01,  0.55, 0.02,  13.9, 0.3,  -2.7, 0.1,  "urea"),
    "SrcSH2":        ( 8.74, 0.21,  -3.48, 0.29,  -4.25, 0.12,  0.89, 0.09,  31.0, 0.4,  -5.6, 0.1,  "urea"),
    "Src SH3":       ( 4.36, 0.07,  -1.27, 0.13,  -4.19, 0.16,  1.70, 0.07,  15.9, 2.5,  -6.7, 0.8,  "GuHCl"),
    "Tm1083":        ( 6.85, 0.59,  -5.26, 0.44,  -5.79, 1.08,  3.28, 0.19,  38.2, 0.2,  -9.8, 0.7,  "GuHCl"),
    "U1A":           ( 4.62, 0.05, -11.72, 0.58,  -4.75, 0.15,  4.13, 0.16,  34.8, 1.5,   8.6, 0.7,  "GuHCl"),
    "Ubiquitin":     ( 7.33, 0.06,  -6.84, 0.34,  -5.66, 0.08,  3.43, 0.15,  34.2, 0.4,  -9.1, 0.1,  "GuHCl"),
    "Urm1":          ( 2.58, 0.04,  -3.30, 0.08,  -2.72, 0.07,  2.04, 0.03,  13.0, 1.9,  -4.2, 0.5,  "urea"),
    "VlsE":          ( 2.03, 0.24,  -8.47, 0.25,  -9.27, 0.60,  5.24, 0.17,  23.7, 0.7, -14.7, 0.4,  "urea"),
}

RT = 2.479  # kJ/mol at 298 K
ODR_ERR_FLOOR = 0.05  # half the last printed digit; used only where a printed error is 0.0


def sigma(x):
    return expit(x)


def normalized_table(raw):
    """Copy of the raw table with every positive m_eq sign-flipped to Maxwell's convention
    (m_eq < 0). Returns (table, notes)."""
    tab, notes = {}, []
    for p, row in raw.items():
        row = list(row)
        if row[10] is not None and row[10] > 0:
            notes.append(f"{p}: m_eq printed {row[10]:+.1f} in the source; normalized to {-row[10]:+.1f} "
                         f"(all other m_eq are negative). |m_eq| and chi_eff are unaffected.")
            row[10] = -row[10]
        tab[p] = tuple(row)
    return tab, notes


def wls_origin(x, y, sy):
    """y = a x, weighted least squares with y-errors only (absolute_sigma=True)."""
    popt, pcov = curve_fit(lambda x_, a: a * x_, x, y, sigma=sy, absolute_sigma=True)
    a, ea = popt[0], np.sqrt(pcov[0, 0])
    chi2 = float(np.sum(((y - a * x) / sy) ** 2))
    dof = len(x) - 1
    red = chi2 / dof
    return dict(slope=a, err_stated=ea, chi2=chi2, dof=dof, chi2_red=red,
                err_scaled=ea * np.sqrt(max(red, 1.0)))


def wls_line(x, y, sy):
    popt, pcov = curve_fit(lambda x_, a, b: a * x_ + b, x, y, sigma=sy, absolute_sigma=True)
    chi2 = float(np.sum(((y - popt[0] * x - popt[1]) / sy) ** 2))
    dof = len(x) - 2
    red = chi2 / dof
    e = np.sqrt(np.diag(pcov)) * np.sqrt(max(red, 1.0))
    return dict(slope=popt[0], intercept=popt[1], chi2_red=red, slope_err_scaled=e[0], intercept_err_scaled=e[1])


def odr_origin(x, y, sx, sy):
    """y = a x, orthogonal distance regression with errors in both variables. scipy.odr scales
    sd_beta by the residual variance (res_var = reduced chi-square), so the error carries the
    excess scatter."""
    # zero-only floor: replace printed zero uncertainties, leave every positive one unchanged
    sx = np.where(sx > 0, sx, ODR_ERR_FLOOR); sy = np.where(sy > 0, sy, ODR_ERR_FLOOR)
    out = odr.ODR(odr.RealData(x, y, sx=sx, sy=sy), odr.Model(lambda b, x_: b[0] * x_), beta0=[1.0]).run()
    return dict(slope=float(out.beta[0]), err=float(out.sd_beta[0]), chi2_red=float(out.res_var),
                err_unscaled=float(np.sqrt(out.cov_beta[0, 0])))


def main():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    RAW = MAXWELL_TABLE1
    MAXWELL, sign_notes = normalized_table(RAW)

    proteins = list(MAXWELL.keys())
    print("=" * 85)
    print("  DATA NOTE (sign normalization; raw values kept in MAXWELL_TABLE1):")
    for n_ in sign_notes:
        print("   - " + n_)

    # Extract arrays
    ln_kf = np.array([MAXWELL[p][0] for p in proteins])
    ln_kf_err = np.array([MAXWELL[p][1] for p in proteins])
    ln_ku = np.array([MAXWELL[p][2] for p in proteins])
    ln_ku_err = np.array([MAXWELL[p][3] for p in proteins])
    mf = np.array([MAXWELL[p][4] for p in proteins])
    mf_err = np.array([MAXWELL[p][5] for p in proteins])
    mu = np.array([MAXWELL[p][6] for p in proteins])
    mu_err = np.array([MAXWELL[p][7] for p in proteins])

    ln_rho = ln_kf - ln_ku
    ln_rho_err = np.sqrt(ln_kf_err**2 + ln_ku_err**2)

    # ================================================================
    # TEST 1: ΔG_kin vs ΔG_eq (independent measurements; consistency check)
    # ================================================================
    # ΔG_kin = RT * ln(k_f/k_u) from kinetic rates
    # ΔG_eq  = independently measured from equilibrium unfolding
    # A two-state (two-rate) description requires ΔG_kin = ΔG_eq

    print("=" * 85)
    print("  TEST 1: ΔG_kin vs ΔG_eq — Kinetic–Equilibrium Free-Energy Consistency")
    print("  Two-state (two-rate) relation, shared with standard kinetics: ΔG_kin = RT * ln(kf/ku) = ΔG_eq")
    print("=" * 85)

    DG_kin_all = RT * ln_rho
    DG_kin_err_all = RT * ln_rho_err

    # Filter to proteins with measured ΔG_eq
    mask_dg = np.array([MAXWELL[p][8] is not None for p in proteins])
    proteins_dg = [p for p, m in zip(proteins, mask_dg) if m]
    n_dg = sum(mask_dg)

    DG_eq = np.array([MAXWELL[p][8] for p in proteins_dg])
    DG_eq_err = np.array([MAXWELL[p][9] for p in proteins_dg])
    DG_kin = DG_kin_all[mask_dg]
    DG_kin_err = DG_kin_err_all[mask_dg]

    # R² against identity line y = x
    ss_res_dg = np.sum((DG_kin - DG_eq)**2)
    ss_tot_dg = np.sum((DG_eq - np.mean(DG_eq))**2)
    R2_dg = 1 - ss_res_dg / ss_tot_dg

    # y = a*x (one-parameter: slope through origin): WLS (y-errors) and ODR (both errors)
    fit_dg = wls_origin(DG_eq, DG_kin, DG_kin_err)
    slope_dg, slope_dg_err = fit_dg["slope"], fit_dg["err_stated"]
    odr_dg = odr_origin(DG_eq, DG_kin, DG_eq_err, DG_kin_err)

    # y = a*x + b (two-parameter), WLS
    lin_dg = wls_line(DG_eq, DG_kin, DG_kin_err)
    slope2_dg, intercept2_dg = lin_dg["slope"], lin_dg["intercept"]

    # R² for the y=ax fit
    DG_kin_pred = slope_dg * DG_eq
    ss_res_fit = np.sum((DG_kin - DG_kin_pred)**2)
    R2_fit = 1 - ss_res_fit / ss_tot_dg

    # Pearson correlation
    r_dg = np.corrcoef(DG_eq, DG_kin)[0, 1]

    # Ratios
    ratios_dg = DG_kin / DG_eq
    ratio_mean = np.mean(ratios_dg)
    ratio_std = np.std(ratios_dg)

    print(f"\n  Proteins with ΔG_eq data: {n_dg}")
    print(f"\n  {'Protein':>16} {'ΔG_eq':>8} {'ΔG_kin':>8} {'ratio':>7} {'Δ':>8}")
    print("  " + "-" * 50)
    for i, p in enumerate(proteins_dg):
        diff = DG_kin[i] - DG_eq[i]
        print(f"  {p:>16} {DG_eq[i]:8.1f} {DG_kin[i]:8.1f} {ratios_dg[i]:7.3f} {diff:+8.1f}")

    print(f"\n  --- Summary ---")
    print(f"  R² about identity y=x (descriptive, not a regression R²):  {R2_dg:.4f}")
    print(f"  1 - SS_res/SS_tot for the fitted y=ax:                     {R2_fit:.4f}")
    print(f"  Pearson r:               {r_dg:.4f}")
    print(f"  Slope y=ax, WLS y-errors: {slope_dg:.4f} ± {slope_dg_err:.4f} (stated errors); "
          f"reduced chi² = {fit_dg['chi2_red']:.1f} (dof {fit_dg['dof']}); "
          f"± {fit_dg['err_scaled']:.4f} scaled by sqrt(reduced chi²)")
    print(f"  Slope y=ax, ODR (errors in both variables): {odr_dg['slope']:.4f} ± {odr_dg['err']:.4f} "
          f"(scaled by residual variance = reduced chi² {odr_dg['chi2_red']:.1f})")
    print(f"  Slope y=ax+b, WLS:       {slope2_dg:.4f} ± {lin_dg['slope_err_scaled']:.4f}, intercept = {intercept2_dg:.2f} "
          f"± {lin_dg['intercept_err_scaled']:.2f} (errors scaled; reduced chi² = {lin_dg['chi2_red']:.1f})")
    print(f"  Mean ratio ΔG_kin/ΔG_eq: {ratio_mean:.3f} ± {ratio_std:.3f} (mean ± SD over proteins)")
    print(f"  Range of ratios:         {np.min(ratios_dg):.3f} – {np.max(ratios_dg):.3f}")
    print(f"\n  >>> Kinetic rates and equilibrium free energies are measured independently.")
    print(f"      IF the selection of two-state folders did not itself use kinetic–equilibrium")
    print(f"      agreement, the mean ratio {ratio_mean:.3f} ± {ratio_std:.3f} would support the two-state")
    print(f"      reduction for these proteins; the selection does partly use it, and the scatter")
    print(f"      exceeds the stated errors (reduced chi² = {fit_dg['chi2_red']:.1f}), so this is a")
    print(f"      consistency check, not a validation (and standard two-state kinetics predicts the same).")

    # ================================================================
    # TEST 2: m-value decomposition (independent measurements; consistency check)
    # ================================================================
    # Two-state predicts: m_eq = m_f - m_u
    # (m_f < 0, m_u > 0, m_eq < 0 in Maxwell convention)

    print(f"\n\n{'=' * 85}")
    print("  TEST 2: m-Value Decomposition — m_eq vs (m_f − m_u)")
    print("  Two-state (two-rate) relation, shared with standard kinetics: m_eq = m_f − m_u")
    print("=" * 85)

    mask_m = np.array([MAXWELL[p][10] is not None for p in proteins])
    proteins_m = [p for p, m in zip(proteins, mask_m) if m]
    n_m = sum(mask_m)

    meq_obs = np.array([MAXWELL[p][10] for p in proteins_m])
    meq_err = np.array([MAXWELL[p][11] for p in proteins_m])
    mf_m = np.array([MAXWELL[p][4] for p in proteins_m])
    mf_m_err = np.array([MAXWELL[p][5] for p in proteins_m])
    mu_m = np.array([MAXWELL[p][6] for p in proteins_m])
    mu_m_err = np.array([MAXWELL[p][7] for p in proteins_m])

    meq_kin = mf_m - mu_m  # kinetic prediction
    meq_kin_err = np.sqrt(mf_m_err**2 + mu_m_err**2)

    # R² against identity
    ss_res_m = np.sum((meq_kin - meq_obs)**2)
    ss_tot_m = np.sum((meq_obs - np.mean(meq_obs))**2)
    R2_m = 1 - ss_res_m / ss_tot_m

    # Fit y = a*x
    combined_err_m = np.sqrt(meq_kin_err**2 + meq_err**2)
    fit_m = wls_origin(meq_obs, meq_kin, combined_err_m)
    slope_m, slope_m_err = fit_m["slope"], fit_m["err_stated"]
    odr_m = odr_origin(meq_obs, meq_kin, meq_err, meq_kin_err)

    # Pearson r
    r_m = np.corrcoef(meq_obs, meq_kin)[0, 1]

    # Ratio
    ratios_m = meq_kin / meq_obs
    ratio_m_mean = np.mean(ratios_m)
    ratio_m_std = np.std(ratios_m)

    print(f"\n  Proteins with m_eq data: {n_m}")
    print(f"\n  {'Protein':>16} {'m_eq(obs)':>10} {'m_f−m_u':>10} {'ratio':>7} {'Δ':>8}")
    print("  " + "-" * 55)
    for i, p in enumerate(proteins_m):
        diff = meq_kin[i] - meq_obs[i]
        print(f"  {p:>16} {meq_obs[i]:10.1f} {meq_kin[i]:10.1f} {ratios_m[i]:7.3f} {diff:+8.1f}")

    print(f"\n  --- Summary ---")
    print(f"  R² about identity y=x (descriptive, not a regression R²):  {R2_m:.4f}")
    print(f"  Pearson r:               {r_m:.4f}")
    print(f"  Slope y=ax, WLS (combined x and y errors as y-weights): {slope_m:.4f} ± {slope_m_err:.4f} (stated errors); "
          f"reduced chi² = {fit_m['chi2_red']:.2f} (dof {fit_m['dof']}); ± {fit_m['err_scaled']:.4f} scaled by sqrt(reduced chi²)")
    print(f"  Slope y=ax, ODR (errors in both variables): {odr_m['slope']:.4f} ± {odr_m['err']:.4f} "
          f"(scaled by residual variance = reduced chi² {odr_m['chi2_red']:.2f})")
    print(f"  Mean ratio (mf−mu)/meq:  {ratio_m_mean:.3f} ± {ratio_m_std:.3f} (mean ± SD over proteins)")
    print(f"  Range of ratios:         {np.min(ratios_m):.3f} – {np.max(ratios_m):.3f}")

    # ================================================================
    # TEST 3: Joint consistency — combined metric
    # ================================================================
    # Both tests combined: the two-state closure model predicts that
    # independently measured kinetic and equilibrium parameters agree.
    # The JOINT R² across both ΔG and m-value tests.

    print(f"\n\n{'=' * 85}")
    print("  TEST 3: Joint Two-State Consistency (ΔG + m-value)")
    print("=" * 85)

    # Normalize both axes to make them comparable
    # For ΔG: scale by typical ΔG ~ 25 kJ/mol
    # For m: scale by typical m ~ -8 kJ/mol/M
    # Or just do both R²'s and report separately

    # Number of consistency checks that pass within 2σ
    n_dg_pass = 0
    for i in range(n_dg):
        combined = np.sqrt(DG_kin_err[i]**2 + DG_eq_err[i]**2)
        if abs(DG_kin[i] - DG_eq[i]) < 2 * combined:
            n_dg_pass += 1

    n_m_pass = 0
    for i in range(n_m):
        combined = np.sqrt(meq_kin_err[i]**2 + meq_err[i]**2)
        if abs(meq_kin[i] - meq_obs[i]) < 2 * combined:
            n_m_pass += 1

    print(f"\n  ΔG consistency:     {n_dg_pass}/{n_dg} within 2σ  (R² = {R2_dg:.3f})")
    print(f"  m-value consistency: {n_m_pass}/{n_m} within 2σ  (R² = {R2_m:.3f})")
    print(f"\n  (No joint regression R² is formed: the geometric mean of the two descriptive")
    print(f"   identity-line R² values, {np.sqrt(R2_dg * R2_m):.3f}, is a summary index only.)")
    print(f"  Fewer than all agree within 2σ: the stated per-protein uncertainties understate the scatter.")

    # ================================================================
    # TEST 4: Denaturant-space χ_eff from m-value ratio
    # ================================================================
    # In denaturant space, the sigmoid sharpness is:
    # χ_eff = |m_eq| / |m_f - m_u|
    # For perfect two-state: χ_eff = 1.0
    # Deviations indicate non-two-state behavior

    print(f"\n\n{'=' * 85}")
    print("  TEST 4: Denaturant-Space χ_eff = |m_eq| / |m_f − m_u|")
    print("  Two-state prediction: χ_eff = 1.0")
    print("=" * 85)

    chi_d = np.abs(meq_obs) / np.abs(meq_kin)
    chi_d_err = chi_d * np.sqrt((meq_err/meq_obs)**2 + (meq_kin_err/meq_kin)**2)

    print(f"\n  {'Protein':>16} {'|meq|':>8} {'|mf−mu|':>8} {'χ_eff':>8} {'denat':>8}")
    print("  " + "-" * 55)
    for i, p in enumerate(proteins_m):
        denat = MAXWELL[p][12]
        print(f"  {p:>16} {abs(meq_obs[i]):8.1f} {abs(meq_kin[i]):8.1f} "
              f"{chi_d[i]:8.3f} {denat:>8}")

    print(f"\n  --- Summary ---")
    print(f"  Mean χ_eff:         {np.mean(chi_d):.3f} ± {np.std(chi_d):.3f}")
    print(f"  Median χ_eff:       {np.median(chi_d):.3f}")
    print(f"  Range:              {np.min(chi_d):.3f} – {np.max(chi_d):.3f}")

    # Split by denaturant
    mask_urea = np.array([MAXWELL[p][12] == "urea" for p in proteins_m])
    mask_gu = np.array([MAXWELL[p][12] == "GuHCl" for p in proteins_m])
    mask_unk = ~(mask_urea | mask_gu)          # denaturant not stated in the source (GW1: "n/s")
    subsets = []
    if np.any(mask_urea):
        print(f"  Urea subset:        {np.mean(chi_d[mask_urea]):.3f} ± "
              f"{np.std(chi_d[mask_urea]):.3f} (n={np.sum(mask_urea)})")
    if np.any(mask_gu):
        print(f"  GuHCl subset:       {np.mean(chi_d[mask_gu]):.3f} ± "
              f"{np.std(chi_d[mask_gu]):.3f} (n={np.sum(mask_gu)})")
    if np.any(mask_unk):
        names_unk = [p for p, m_ in zip(proteins_m, mask_unk) if m_]
        print(f"  Denaturant not stated ({', '.join(names_unk)}): " + ", ".join(f"{x:.3f}" for x in chi_d[mask_unk])
              + f" (n={np.sum(mask_unk)}; excluded from both subsets)")
    for lab_, m_ in (("urea", mask_urea), ("GuHCl", mask_gu), ("not stated", mask_unk)):
        if np.any(m_):
            if lab_ == "not stated":
                subsets.append(f"  denaturant not stated (excluded from both subsets): "
                               + ", ".join(f"{p} {x:.3f}" for p, x in zip(np.array(proteins_m)[m_], chi_d[m_])) + f" (n={np.sum(m_)})")
            else:
                subsets.append(f"  {lab_} subset: {np.mean(chi_d[m_]):.3f} ± {np.std(chi_d[m_]):.3f} (n={np.sum(m_)})")

    print(f"\n  >>> χ_eff = {np.mean(chi_d):.3f} ± {np.std(chi_d):.3f} is consistent with the two-state value 1")
    print(f"      on average. IF the set were not partly selected by kinetic–equilibrium agreement,")
    print(f"      this would support the two-state reduction in denaturant space; with that selection")
    print(f"      and excess scatter (m-fit reduced chi² = {fit_m['chi2_red']:.2f}) it is a consistency check only.")

    # ================================================================
    # SUMMARY — What goes in Table 1
    # ================================================================
    print(f"\n\n{'=' * 85}")
    print("  SUMMARY FOR MANUSCRIPT TABLE 1")
    print("=" * 85)
    print(f"\n  The protein-folding row represents a CONSISTENCY TEST, not a sigmoid fit.")
    print(f"  The empirical content is the kinetic–equilibrium agreement:")
    print(f"\n  ΔG test:      ratio {ratio_mean:.3f} ± {ratio_std:.3f}; R² about identity = {R2_dg:.3f} (descriptive); "
          f"{n_dg_pass}/{n_dg} within 2σ; ODR slope {odr_dg['slope']:.3f} ± {odr_dg['err']:.3f} (reduced chi² {odr_dg['chi2_red']:.1f})")
    print(f"  m-value test: χ_eff {np.mean(chi_d):.3f} ± {np.std(chi_d):.3f}; R² about identity = {R2_m:.3f} (descriptive); "
          f"{n_m_pass}/{n_m} within 2σ; ODR slope {odr_m['slope']:.3f} ± {odr_m['err']:.3f} (reduced chi² {odr_m['chi2_red']:.2f})")
    print(f"\n  Reading (conditional): IF the two-state set were selected without reference to")
    print(f"  kinetic–equilibrium agreement, these numbers would support the two-state reduction;")
    print(f"  the selection partly uses that agreement, the scatter exceeds the stated errors,")
    print(f"  and standard two-state kinetics predicts the same equalities. The row is a")
    print(f"  consistency check, not a discriminating test and not a validation.")

    # Save results
    with open(os.path.join(HERE, "results", "protein_empirical_tests.txt"), "w", encoding="utf-8") as f:
        f.write("Two-State Protein Folding — kinetic–equilibrium consistency tests\n")
        f.write("=" * 65 + "\n")
        f.write(f"Source: Maxwell et al., Protein Science 14, 602 (2005), Table 1\n")
        f.write("Generated by fit_protein_empirical.py\n\n")
        f.write("DATA NOTE (sign normalization; raw values kept in the script):\n")
        for n_ in sign_notes:
            f.write(f"  {n_}\n")
        f.write("\n")

        f.write("TEST 1: ΔG_kin vs ΔG_eq\n")
        f.write(f"  n = {n_dg}\n")
        f.write(f"  R² about identity line (descriptive, not a regression R²) = {R2_dg:.4f}\n")
        f.write(f"  Pearson r = {r_dg:.4f}\n")
        f.write(f"  Slope (y=ax), WLS y-errors: {slope_dg:.4f} ± {slope_dg_err:.4f} (stated errors), "
                f"reduced chi² = {fit_dg['chi2_red']:.2f} (dof {fit_dg['dof']}), "
                f"± {fit_dg['err_scaled']:.4f} scaled by sqrt(reduced chi²)\n")
        f.write(f"  Slope (y=ax), ODR errors in both variables: {odr_dg['slope']:.4f} ± {odr_dg['err']:.4f} "
                f"(reduced chi² {odr_dg['chi2_red']:.2f}; unscaled ± {odr_dg['err_unscaled']:.4f})\n")
        f.write(f"  Slope (y=ax+b), WLS: {slope2_dg:.4f} ± {lin_dg['slope_err_scaled']:.4f}, intercept {intercept2_dg:.2f} "
                f"± {lin_dg['intercept_err_scaled']:.2f} kJ/mol (scaled; reduced chi² {lin_dg['chi2_red']:.2f})\n")
        f.write(f"  Mean ratio = {ratio_mean:.3f} ± {ratio_std:.3f} (mean ± SD over proteins)\n")
        f.write(f"  Within 2σ: {n_dg_pass}/{n_dg}\n\n")

        f.write("TEST 2: m_eq vs (m_f − m_u)  [U1A sign-normalized]\n")
        f.write(f"  n = {n_m}\n")
        f.write(f"  R² about identity line (descriptive, not a regression R²) = {R2_m:.4f}\n")
        f.write(f"  Pearson r = {r_m:.4f}\n")
        f.write(f"  Slope (y=ax), WLS combined errors: {slope_m:.4f} ± {slope_m_err:.4f} (stated errors), "
                f"reduced chi² = {fit_m['chi2_red']:.2f} (dof {fit_m['dof']}), "
                f"± {fit_m['err_scaled']:.4f} scaled by sqrt(reduced chi²)\n")
        f.write(f"  Slope (y=ax), ODR errors in both variables: {odr_m['slope']:.4f} ± {odr_m['err']:.4f} "
                f"(reduced chi² {odr_m['chi2_red']:.2f}; unscaled ± {odr_m['err_unscaled']:.4f}; "
                f"zero printed errors floored at {ODR_ERR_FLOOR})\n")
        f.write(f"  Mean ratio = {ratio_m_mean:.3f} ± {ratio_m_std:.3f} (mean ± SD over proteins)\n")
        f.write(f"  Within 2σ: {n_m_pass}/{n_m}\n\n")

        f.write("TEST 4: Denaturant-space χ_eff = |m_eq|/|m_f − m_u|\n")
        f.write(f"  Mean χ_eff = {np.mean(chi_d):.3f} ± {np.std(chi_d):.3f} (mean ± SD over proteins)\n")
        f.write(f"  Median = {np.median(chi_d):.3f}\n")
        for line_ in subsets:
            f.write(line_ + "\n")
        f.write("\n")

        f.write("READING (conditional):\n")
        f.write("  χ = 1 is an identity for a two-state system, not a fit. IF the two-state set were\n")
        f.write("  selected without reference to kinetic–equilibrium agreement, the ratios above would\n")
        f.write("  support the two-state reduction for these proteins. Two-state folders are partly\n")
        f.write("  selected by that agreement; the scatter exceeds the stated per-protein errors\n")
        f.write(f"  (reduced chi² {fit_dg['chi2_red']:.1f} for ΔG, {fit_m['chi2_red']:.1f} for m); and standard\n")
        f.write("  two-state kinetics predicts the same equalities. A consistency check, not a\n")
        f.write("  discriminating test.\n")

    print(f"\n  Results saved to {os.path.join(HERE, 'results', 'protein_empirical_tests.txt')}")


if __name__ == "__main__":
    main()
