#!/usr/bin/env python3
"""Fig. 3 of P1 (§7.1): stationary-record test on the 30R50/T4 hairpin trace. Reads results_hairpin.json only
(written by hairpin_record_test.py); writes fig3_hairpin_record.png beside this script.
(a) normalized record autocorrelation c(t) with the fitted tail (1-f) exp(-kappa t);
(b) effective rate kappa_eff(t) = -d ln c/dt with the reversible surrogate's pointwise central 90 % band (5th-95th percentile),
kappa_tail and kappa_core."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    R = json.loads((HERE / "results_hairpin.json").read_text())
    P, C = R["primary_w10us"], R["calibration"]
    for k in ("acf_t", "acf_c", "kappa_tail", "f", "kappa_core", "t_a", "t_b"):
        assert k in P and np.all(np.isfinite(np.asarray(P[k], float))), f"missing or non-finite {k}"
    assert P["valid"], "primary tail fit invalid"
    band = C["keff_band"]
    assert len(band["t"]) == len(P["keff_t"]) and np.allclose(band["t"], P["keff_t"]), "surrogate band grid mismatch"
    t, c = np.asarray(P["acf_t"]), np.asarray(P["acf_c"])
    k, f = P["kappa_tail"], P["f"]
    sek, sekc = P["boot"]["kappa_tail"]["se"], P["boot"]["kappa_core"]["se"]

    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.6))
    a = ax[0]
    a.semilogx(t * 1e3, c, "o", ms=3, color="k", label="data (10 µs record)")
    tt = np.logspace(np.log10(t[0]), np.log10(P["t_b"]), 200)
    a.semilogx(tt * 1e3, (1 - f) * np.exp(-k * tt), "-", color="C0", label=r"tail fit $(1-f)\,e^{-\kappa t}$")
    a.axvspan(P["t_a"] * 1e3, P["t_b"] * 1e3, color="C0", alpha=0.08, lw=0)
    a.set_xlabel("lag $t$ (ms)"); a.set_ylabel(r"$c(t)=C_{\Pi\Pi}(t)/C_{\Pi\Pi}(0)$")
    a.set_title("(a) record autocorrelation", fontsize=10); a.legend(fontsize=8, loc="lower left")

    b = ax[1]
    tb = np.asarray(band["t"]) * 1e3
    b.fill_between(tb, band["p5"], band["p95"], color="0.85", label="reversible surrogate, pointwise 5–95 %")
    ke = np.asarray(P["keff"], float)
    b.loglog(np.asarray(P["keff_t"])[np.isfinite(ke)] * 1e3, ke[np.isfinite(ke)], "o-", ms=3, color="k", label=r"data $\kappa_{\rm eff}(t)$")
    b.axhline(k, color="C0", label=rf"$\kappa_{{\rm tail}}={k:.2f}\pm{sek:.2f}$ s$^{{-1}}$")
    b.errorbar([tb[-1] * 0.6], [P["kappa_core"]], yerr=[[sekc], [sekc]], fmt="s", color="C3",
               label=rf"$\kappa_{{\rm core}}={P['kappa_core']:.2f}\pm{sekc:.2f}$ s$^{{-1}}$")
    b.set_xlabel("lag $t$ (ms)"); b.set_ylabel(r"$\kappa_{\rm eff}$ (s$^{-1}$)")
    b.set_title("(b) effective rate", fontsize=10); b.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / "fig3_hairpin_record.png", dpi=200)
    print("wrote", HERE / "fig3_hairpin_record.png")


if __name__ == "__main__":
    main()
