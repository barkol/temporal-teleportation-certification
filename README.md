# Code and data: certification of temporal teleportation from two-time Bell inequality violation

Numerical pipeline, Monte-Carlo sweeps, checks and figure scripts for

> K. Bartkiewicz and P. Tulewicz, *Certification of temporal teleportation from
> two-time Bell inequality violation* (2026).

This repository is the source of both the code and the data. The Monte-Carlo
output behind every figure and every number of the paper is tracked in
`numerics/data/`, so a `git clone` gives everything needed to redraw the
figures and to repeat the checks.

## Notation

| Symbol in the paper | Name in the code |
|---|---|
| temporal nonlocality robustness, fixed scheme, `T` | `TNR`, `TNR_fixed` |
| temporal nonlocality robustness, output-adapted scheme | `TNR_theta` |
| temporal steering robustness | `TSR` |
| NSIT monitor (half of it) | `V_NSIT`, `half_V_NSIT` |
| back-action capacity `M(E)` | `M` |
| class bound `phi(T)` | `phi` |
| probe `rho_r`, threshold `r_star = 9(sqrt(2)-1)/8` | `rho_r`, `rstar` |
| probe spread over the even Fourier vectors | `rho_ev`, `ev` |

## Layout

```
numerics/                 sweeps and the channel table
  bases.py                canonical rule for the measurement bases
  lib.py, lib_dgen.py     channels (d = 3 in closed form, general d), behaviours,
                          semidefinite and linear programs
  fast_tnr.py             linear program for TNR (HiGHS)
  fast_sweep.py           output-adapted sweeps (canonical rule), checkpointed
  fast_sweep_published.py fixed-scheme sweeps (full, TNR-only, short-time)
  mc_sweep.py             sampling of probes and anchors used by the sweeps
  make_edge_fdi.py        largest T over probes at each channel time (figure 4)
  compare_conventions.py  TNR of the d = 3 sweep under the two basis rules
                          (data/MC_d3_tnr_adapted.npz against MC_d3_tnr_canonical.npz)
  run_central.sh, run_dense.sh, run_tnr.sh   drivers of the sweeps
  tabela41/               the 41 channels of the appendix: code, stored channel
                          parameters and the resulting table (json, tex)
  gate_cheap.py, gate_result.py, smoke.py, tests/, verify_resume.sh
                          quick checks of the programs and of checkpoint/resume
  data/                   all sweep outputs (see data/README.md, MD5SUMS)
figures/
  fig12/                  figures 1 and 2 (data scripts kalk_*.py, Blender scenes,
                          composition rysuj_fig1.py, driver zbuduj_fig1.sh)
  fig34/                  figures 3 and 4 (scripts/, cached plot data in
                          figures/data/, output in figs/)
checks/
  class_bound/            class bound, exact fidelities, thermal excitation,
                          finite statistics (results in *.json)
  probes/                 honest probes, closed forms, mixtures and compositions,
                          d = 4, 6, 8 (printed results in results/)
  capacity/               capacity chain for 27 channels
```

## Where each result of the paper comes from

| Result | Script | Data or output |
|---|---|---|
| Output-adapted sweeps at d = 2, 3, 4 (20 540, 100 720 and 20 900 configurations) | `numerics/fast_sweep.py` | `numerics/data/central_d2.npz`, `central_d3.npz`, `central_d4.npz` |
| Fixed-scheme sweeps, 10^6 full configurations at d = 2, 3, 4 | `numerics/fast_sweep_published.py --mode full` | `MC_d2_full_adapted.npz`, `MC_d3_full_adapted.npz`, `MC_d4_full_adapted.npz` |
| d = 5: 5.6 x 10^4 full and 10^5 TNR-only configurations | same | `MC_d5_full_adapted.npz`, `MC_d5_tnr_adapted.npz` |
| d = 3: 10^6 TNR-only and 2 x 10^5 short-time configurations | same, `--mode tnr` | `MC_d3_tnr_adapted.npz`, `MC_d3_shortt.npz` |
| Change of TNR under the canonical basis rule | `numerics/compare_conventions.py` | `numerics/data/conventions_d3.json` |
| The 41 channels | `numerics/tabela41/run_table.py`, `make_tex.py` | `numerics/tabela41/tabela_41_klas.json`, `.tex` |
| Capacity chain, 27 channels | `checks/capacity/s8_extremal.py` | `checks/capacity/s8_extremal.json`, `.txt` |
| Class bound, thresholds, exact fidelities | `checks/class_bound/klasa.py`, `weryfikacja.py`, `dokladne.py`, `progi_klasy.py`, `wypuklosc.py` | `weryfikacja.json`, `dokladne.json`, `progi_klasy.json` |
| Thermal excitation: violation of the class bound, ratio T/p | `checks/class_bound/dokladne.py`, `termiczny_zapas.py` | `dokladne.json`, `termiczny_zapas.json` |
| Finite statistics | `checks/class_bound/dokladne.py`, `progi_klasy.py`, `checks/probes/check4_finite_rstar.py` | `dokladne.json`, `progi_klasy.json`, `results/check4_finite_rstar.txt` |
| Honesty of `rho_r` under mixtures and compositions | `checks/probes/check1_bell_vs_fit.py`, `check2_composition.py` | `checks/probes/results/` |
| Closed forms of T on a grid of 2400 points | `checks/probes/check3_lemma_grid.py` | `checks/probes/results/` |
| Search for honest probes, thermal channels | `checks/probes/check5_optimal_thermal.py`, `check6_thermal_detail.py`, `check7_thermal_filtered.py` | `checks/probes/results/` |
| d = 4, 6, 8 | `checks/probes/ext1_dims.py`, `ext2_optprobe.py`, `ext3_verify.py`, `ext4_stable.py` | `checks/probes/results/` |
| Figures 1 and 2 | `figures/fig12/zbuduj_fig1.sh final` | `figures/fig12/fig1_3d.pdf`, `fig2_certyfikat.pdf` |
| Figure 3 | `figures/fig34/scripts/fig_central.py` | `figures/fig34/figs/fig_central.pdf` |
| Figure 4 | `figures/fig34/scripts/fig_fdi_main.py` (calls `kalk_rstar.py`) | `figures/fig34/figs/fig_fdi_main.pdf` |

## Measurement bases

Alice measures the eigenbasis `Z` of the probe and its Fourier partner `F`.
Eigenvectors are defined up to phases and, for degenerate spectra, up to
rotations, and the Fourier partner depends on this choice. `numerics/bases.py`
fixes it: eigenvalues in decreasing order, and the first nonzero component of
every eigenvector real and positive. The output-adapted sweeps, the 41 channels
and the orange edge of figure 4 use this rule.

The fixed-scheme sweeps in `numerics/data/MC_*.npz` use the eigenvectors as
returned by `numpy.linalg.eigh`. These phases depend on the LAPACK build, so
the sweeps are provided as data files. `fast_sweep_published.py --convention
canonical` recomputes them with the canonical rule, and
`compare_conventions.py` reports how many values change and by how much.

## Requirements

Python 3.13 with the packages of `requirements.txt` (or `environment.yml`).
The semidefinite programs (TSR) use MOSEK through cvxpy; MOSEK needs a licence
file, which is free for academic use. Without it the code falls back to SCS and
prints a warning; the values then agree to about 1e-4. The linear programs
(TNR) use HiGHS and need no licence. The figure scripts render text with LaTeX
(`pdflatex`, `dvipng`). Figure 1 needs Blender 4.5 for the two rendered scenes.

## Running

```bash
# quick check of all programs (about 30 s)
cd numerics && python smoke.py && python tests/test_conventions.py

# figures 3 and 4 from the cached plot data (seconds); remove
# figures/fig34/figures/data/*.npz to rebuild the cache from numerics/data
cd figures/fig34/scripts && python fig_central.py && python fig_fdi_main.py

# figures 1 and 2 (Blender renders take a few minutes per scene)
cd figures/fig12 && ./zbuduj_fig1.sh final

# checks (each from seconds to a few minutes)
cd checks/class_bound && python weryfikacja.py && python dokladne.py \
   && python progi_klasy.py && python termiczny_zapas.py && python wypuklosc.py
cd checks/probes && for s in check*.py ext*.py; do python $s; done
cd checks/capacity && python s8_extremal.py

# sweeps (hours on 28 cores; every sweep writes checkpoints and resumes)
cd numerics && ./run_central.sh        # output-adapted, d = 2, 3, 4
cd numerics && ./run_dense.sh          # fixed scheme, full configurations
cd numerics && ./run_tnr.sh            # fixed scheme, TNR only
```

`numerics/data/MD5SUMS` lists the checksums of the data files
(`md5sum -c MD5SUMS` inside `numerics/data`).

## AI assistance

Parts of the analysis code and of the plotting scripts were written and run
with the AI coding assistant Claude Code (Anthropic). The authors reviewed the
code, reran the analyses and checked every number reported in the paper.

## Citation

Please cite the paper and the archived release of this repository; see
`CITATION.cff`.

## License

MIT, see `LICENSE`.

## Contact

Karol Bartkiewicz, Institute of Spintronics and Quantum Information, Adam
Mickiewicz University, Poznań, `bark@amu.edu.pl`.
