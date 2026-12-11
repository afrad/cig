#!/usr/bin/env python3
"""Figures 1-2 of paper P1, drawn only from the saved outputs of the two certified models.

Inputs (written by bistable_brownian.py and shelving_atom.py in this folder):
  results_bistable.json  -- reference rows (N = 800) for U0/kT = 3, 6, 10, each with thresholds x_c in {0, .25, .5, .75, 1}
  results_shelving.json  -- rows for variants A (incoherent) and B (coherent), xi = 1e-3, 1e-4, 1e-6
The inputs are validated first: exactly these rows must be present and both `dropped` lists must be empty, or the
script stops with a message naming what is missing or extra.

Figure 1 (fig1_threshold.png, paper Fig. 1): escape-flux ratio gamma_R/Gamma_- and flux coefficient qbar_O against
  the threshold position x_c (double well, U0/kT = 3), marking where Lemma A stops applying (C1 gamma_R/Delta >= 1).
Figure 2 (fig2_alignment.png, paper Fig. 2): actual alignment error delta_R against eps = kappa/Delta, with the
  certified Lemma A bound (Eq. 8b of P1) beside it, for the double well (threshold x_c = 0) and both shelving
  variants, plus two faint guide lines proportional to eps and sqrt(eps). Points are drawn only where the bound
  applies (C1 gamma_R/Delta < 1); the shelving bound uses the certified upper C1. Every excluded point is printed.
Nothing is recomputed: every plotted number is read from the JSON files; the script fails if a key is missing.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
U0_KEYS = ("U0=3kT", "U0=6kT", "U0=10kT")
X_C = (0.0, 0.25, 0.5, 0.75, 1.0)
VARIANTS = ("A_incoherent", "B_coherent")
XI = (1e-3, 1e-4, 1e-6)


def load(name):
    with open(os.path.join(HERE, name)) as fh:
        return json.load(fh)


def _same(a, b):
    return sorted(a) == sorted(b) and all(abs(x - y) <= 1e-9 * max(1.0, abs(y)) for x, y in zip(sorted(a), sorted(b)))


def validate(b, s):
    errs = []
    if b.get("dropped"):
        errs.append(f"results_bistable.json: dropped rows not empty: {b['dropped']}")
    if s.get("dropped"):
        errs.append(f"results_shelving.json: dropped rows not empty: {s['dropped']}")
    ref = b.get("reference", {})
    if sorted(ref) != sorted(U0_KEYS):
        errs.append(f"results_bistable.json: reference keys {sorted(ref)} != expected {sorted(U0_KEYS)}")
    for k in U0_KEYS:
        if k in ref:
            xs = [t["x_c"] for t in ref[k]["thresholds"]]
            if len(xs) != len(X_C) or not all(any(abs(x - e) < 1e-12 for x in xs) for e in X_C):
                errs.append(f"results_bistable.json {k}: thresholds x_c = {xs} != expected {list(X_C)}")
    for v in VARIANTS:
        xis = [r["xi"] for r in s.get("rows", []) if r["variant"] == v]
        if len(xis) != len(XI) or not all(any(abs(x / e - 1) < 1e-9 for x in xis) for e in XI):
            errs.append(f"results_shelving.json {v}: xi = {xis} != expected {list(XI)}")
    extra = [r["variant"] for r in s.get("rows", []) if r["variant"] not in VARIANTS]
    if extra:
        errs.append(f"results_shelving.json: unexpected variants {extra}")
    if errs:
        raise SystemExit("make_p1_figs.py: input validation failed:\n  " + "\n  ".join(errs))


def fig_alignment(b, s):
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    all_eps, all_d = [], []
    # double well, x_c = 0
    eps, d, bd = [], [], []
    for key in U0_KEYS:
        r = b["reference"][key]
        th = [t for t in r["thresholds"] if abs(t["x_c"]) < 1e-12][0]
        if th["C1gammaR_over_Delta"] < 1 and th["LemmaA_bound_R"] is not None:
            eps.append(r["eps"]); d.append(th["delta_R"]); bd.append(th["LemmaA_bound_R"])
        else:
            print(f"  excluded (Lemma A not applicable): double well {key}, x_c = 0, "
                  f"C1 gamma_R/Delta = {th['C1gammaR_over_Delta']}")
    all_eps += eps; all_d += d
    ax.loglog(eps, d, "o", color="#1f4e79", label=r"double well: $\delta_R$")
    ax.loglog(eps, bd, "-", color="#1f4e79", lw=1, label="double well: Lemma A bound")
    for var, col, mk in (("A_incoherent", "#2e7d32", "s"), ("B_coherent", "#b23c17", "^")):
        rows = []
        for r in s["rows"]:
            if r["variant"] != var:
                continue
            if r["C1upper_gammaR_over_Delta"] is not None and r["C1upper_gammaR_over_Delta"] < 1 \
                    and r["LemmaA_bound_R_certified"] is not None:
                rows.append(r)
            else:
                print(f"  excluded (Lemma A not applicable): shelving {var}, xi = {r['xi']:g}, "
                      f"C1_upper gamma_R/Delta = {r['C1upper_gammaR_over_Delta']}")
        rows.sort(key=lambda r: r["eps"])
        all_eps += [r["eps"] for r in rows]; all_d += [r["delta_R"] for r in rows]
        lab = "shelving (A) incoherent" if var.startswith("A") else "shelving (B) coherent"
        ax.loglog([r["eps"] for r in rows], [r["delta_R"] for r in rows], mk, color=col, label=lab + r": $\delta_R$")
        ax.loglog([r["eps"] for r in rows], [r["LemmaA_bound_R_certified"] for r in rows], "--", color=col, lw=1,
                  label=lab + ": certified bound")
    # faint guides; normalisation arbitrary (both pass through the log-mean of the plotted delta_R points)
    e0, d0 = np.exp(np.mean(np.log(all_eps))), np.exp(np.mean(np.log(all_d)))
    eg = np.geomspace(min(all_eps) / 2, max(all_eps) * 2, 50)
    ax.loglog(eg, d0 * eg / e0, ":", color="0.6", lw=0.8, label=r"guide $\propto \varepsilon$")
    ax.loglog(eg, d0 * np.sqrt(eg / e0), "-.", color="0.6", lw=0.8, label=r"guide $\propto \sqrt{\varepsilon}$")
    ax.set_xlabel(r"$\varepsilon = \kappa/\Delta$")
    ax.set_ylabel(r"alignment error $\delta_R$")
    ax.legend(fontsize=6.0, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    out = os.path.join(HERE, "fig2_alignment.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    return out


def fig_threshold(b):
    r = b["reference"]["U0=3kT"]
    th = sorted(r["thresholds"], key=lambda t: t["x_c"])
    x = [t["x_c"] for t in th]
    ratio = [t["leak_over_spectral_R"] for t in th]
    qbar = [t["qbar_O"] for t in th]
    ok = [t["C1gammaR_over_Delta"] < 1 for t in th]
    for xi, good, t in zip(x, ok, th):
        if not good:
            print(f"  marked (Lemma A not applicable): double well U0=3kT, x_c = {xi:g}, "
                  f"C1 gamma_R/Delta = {t['C1gammaR_over_Delta']:.3g}")
    fig, ax1 = plt.subplots(figsize=(4.6, 3.4))
    ax1.semilogy(x, ratio, "o-", color="#1f4e79", label=r"$\gamma_R/\Gamma_-$")
    for xi, yi, good in zip(x, ratio, ok):
        if not good:
            ax1.semilogy([xi], [yi], "x", color="k", ms=9)
    ax1.set_xlabel(r"threshold position $x_c/a$")
    ax1.set_ylabel(r"escape flux / rate of the law, $\gamma_R/\Gamma_-$")
    ax2 = ax1.twinx()
    ax2.plot(x, qbar, "s--", color="#b23c17", label=r"$\bar q_O$")
    ax2.set_ylabel(r"flux coefficient $\bar q_O$")
    ax2.set_ylim(0, 1)
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="upper left")
    ax1.set_title(r"double well, $U_0 = 3\,k_BT$ (x: Lemma A not applicable)", fontsize=8)
    fig.tight_layout()
    out = os.path.join(HERE, "fig1_threshold.png")
    fig.savefig(out, dpi=200)
    return out


if __name__ == "__main__":
    b = load("results_bistable.json"); s = load("results_shelving.json")
    validate(b, s)
    written = [fig_threshold(b), fig_alignment(b, s)]
    for w in written:
        print(w)
    for old in ("fig1_alignment.png", "fig2_threshold.png"):
        p = os.path.join(HERE, old)
        if os.path.exists(p) and all(os.path.exists(w) for w in written):
            os.remove(p)
            print(f"removed stale {old}")
