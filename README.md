# Companion code and data

Scripts, outputs and figures for the paper series by A. Frad. Paths match the paths cited in each paper, relative to this repository's root.

## P1 — A measurable two-sector reduction of dissipative dynamics: certified rates, relaxation and sharpness for a prescribed record sector

Requirements: Python 3.12 or later with NumPy, SciPy and Matplotlib (tested with Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2). The calculations are deterministic; stochastic sampling uses fixed seeds. Each script writes its outputs beside itself. The `*_out.txt` files are the reference console output of the runs behind the paper.

| Paper | Command | Writes |
|---|---|---|
| §6.1 | `python final/papers/series/p1/code/bistable_brownian.py` | `results_bistable.json` (console output: redirect to compare with `bistable_out.txt`) |
| §6.2 | `python final/papers/series/p1/code/shelving_atom.py` | `results_shelving.json` (console output: redirect to compare with `shelving_out.txt`) |
| Figs. 1–2 | `python final/papers/series/p1/code/make_p1_figs.py` | `fig1_threshold.png`, `fig2_alignment.png` (reads the two JSON files) |
| §7.1 | `python final/papers/series/p1/code/hairpin_record_test.py <path to 30R50T4_ConstantForce.dat>` | `results_hairpin.json`, `hairpin_out.txt` (about 12–20 min on one core with the default 200 surrogates and 2000 bootstrap draws) |
| Fig. 3 | `python final/papers/series/p1/code/make_hairpin_fig.py` | `fig3_hairpin_record.png` (reads `results_hairpin.json`) |
| §7.2 | `python final/empirical_16_protein_folding/fit_protein_empirical.py` | `results/protein_empirical_tests.txt` (the transcribed source table is inside the script) |

### Input data for §7.1 (not redistributed here)

The constant-force optical-trap trace of the 30R50/T4 DNA hairpin is from L. Dingeldein, A. Lyons, P. Cossio, M. T. Woodside and R. Covino, arXiv:2508.02509 (2025), archived at Zenodo, doi:10.5281/zenodo.19881932 (CC-BY 4.0). The archive is one zip file (`code_data_quant_pred_fold_models.zip`, about 26 GB); the trace is the member `code_data_quant_pred_fold_models/30R50T4_hairpin_analysis/data/30R50T4_ConstantForce.dat` (275,040,012 bytes, CRC-32 `9cd531b7` as listed in the zip directory; SHA-256 of the extracted file `326c762db60955ef358a6a7c648211360e32c8c7b33374deb327004f354b429b`).

## Licence

Code and outputs: MIT (see `LICENSE`). The hairpin traces are not included. `fit_protein_empirical.py` contains a 30-row transcription of a published table of two-state protein-folding parameters (source cited in the script and in P1 §7.2); those values remain the work of their original authors and are included for reproduction only. The MIT licence covers the code, not that table.
