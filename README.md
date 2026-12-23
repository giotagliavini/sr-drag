# Physics-constrained symbolic regression of particle drag and fall speed

Data and code for *Physics-constrained symbolic regression of the drag coefficient and terminal velocity of complex-shaped particles*, by G. Tagliavini (Empa) and P. Corso (SDSC, ETH Zurich). The repository rebuilds every table and figure of the paper from the derived datasets and the archived Pareto fronts. It also contains `sr3d`, a reference implementation of the drag correlation.

## Use the correlation

```python
import sr3d
cd = sr3d.cd(Re=100.0, Phi=0.6, Phi_perp=0.8, CSF=0.3, p=4.0, eps=0.4)
X  = sr3d.best_number(rho_s=917.0, rho_f=1.2, nu=1.5e-5, V=1e-9, D_max=3e-3, A_p=3e-6)
vt = sr3d.vt(X, nu=1.5e-5, D_max=3e-3, Phi=0.6, Phi_perp=0.8, CSF=0.3, p=4.0, eps=0.4)
```

Inputs are SI. C_D is referenced to the projected area A_p, and Re to the maximum dimension D_max. `sr3d.cd_2d` and `sr3d.vt_2d` take silhouette descriptors instead; `sr3d.silhouette_descriptors` computes them from three camera views.

## Rebuild the results

```bash
pip install -r requirements.txt     # Python 3.11
bash run_all.sh                     # about 1.5 h on 20 cores; logs in logs/
pytest tests
```

- No search is repeated: the scripts reuse the deposited fronts, and the selection, refits, scoring, tables and figures that follow are deterministic. The rebuilt values match the deposited ones to every printed digit.
- A run overwrites the few deposited result files in place. `git status` shows any change and `git checkout -- .` restores them; everything else the run writes is in `.gitignore`.
- The field retrieval needs MASCDB (Grazioli et al. 2022, doi:10.5281/zenodo.8083133, v1.1). Put `MASCdb_cam0.parquet`, `MASCdb_cam1.parquet`, `MASCdb_cam2.parquet` and `MASCdb_triplet.parquet` in `MASCDB/`. Without them, `run_all.sh` skips that step and keeps the deposited field results.

## Repeat a search

The PySR searches are the only stochastic step: they run multithreaded without a seed, so a new front agrees with ours only within the spread across the 20 repetitions. Delete the front to replace, run one of the commands below, then rerun `run_all.sh`.

```bash
python src/p1_hs.py --proj --rep K                       # correction of the pressure term; K = 0..19 or all
python src/revision/p1_slot_1800.py                      # search in the other slots
python src_2D/revision/p2_search_1800.py all 0 1 ... 19  # search on silhouette inputs
```

Every search runs 1800 iterations, as in the paper, and takes 8 to 20 min. The published runs used Python 3.11.6, PySR 1.5.10, SymbolicRegression.jl 1.11.3 and Julia 1.13.0, on an Intel i7-12800H (20 threads). A fresh install resolves Julia 1.11.9 with the same SymbolicRegression.jl. This affects only a repeated search.

## Contents

| path | contents |
|---|---|
| `results/p1_v5/pooled_frame.csv` | 1186 fall experiments of 217 particles in 33 shape families: measured C_D, Re, fall speed, fluid properties, 3D shape descriptors |
| `results/p1_v5/folds.csv` | the 20 family-level train/test splits |
| `results_2D_armB_v5/p3_frame*.csv` | the same runs with silhouette descriptors, upright and at measured fall angles |
| `data/`, `results/01_kobschall/`, `results/04_tatsii/` | per-run columns not in the pooled frame: motion labels, projected-area range, Best-number inputs |
| `results/p1_hs_v5/`, `results/p1_slot_v5_it1800/`, `results_2D_armB_v5/search_it1800/` | Pareto fronts of all 47 searches |
| `results/revision_2026-10-27_v5/` | held-out errors per repetition; per-snowflake MASCDB selection and retrieved mass (join on `flake_id`) |
| `src/`, `src_2D/`, `paper/make_fig.py` | analysis scripts; `run_all.sh` runs them in order |
| `sr3d/`, `tests/` | the correlation, the fall-speed solver and their tests |

Not included: the particle meshes and raw campaign tables (`src/shape_descriptors.py` shows how the descriptors were computed), MASCDB itself, and the particle image gallery. The exponent 1.4 of the fall-regime parameter was set by hand, not fitted.

## Cite

Cite the paper and this repository; the Zenodo record gives the DOI of each release.

> Tagliavini, G. and Corso, P. (2026). Data and code for: Physics-constrained symbolic regression of the drag coefficient and terminal velocity of complex-shaped particles (v1.0.0). Zenodo.

The searches use PySR and SymbolicRegression.jl; if you repeat them, cite also:

> Cranmer, M. (2023). Interpretable machine learning for science with PySR and SymbolicRegression.jl. arXiv:2305.01582, doi:10.48550/arXiv.2305.01582.

## Data sources

The laboratory data and MASCDB are published under CC BY 4.0. The values taken from them, such as measured C_D, Re and fall speeds, keep that licence: cite the sources when you use them.

- TRAIL: McCorquodale & Westbrook (2021), doi:10.1002/qj.3935, doi:10.1002/qj.3936; Stout et al. (2024), doi:10.5194/acp-24-11133-2024
- Köbschall et al. (2023), doi:10.1007/s00348-022-03539-x; data doi:10.48328/tudatalib-960
- Tatsii et al. (2024), doi:10.1021/acs.est.3c08209; data doi:10.5281/zenodo.10391708
- MASCDB: Grazioli et al. (2022), doi:10.1038/s41597-022-01269-7; data doi:10.5281/zenodo.8083133 (v1.1)

## Licence

MIT, for the code and the data (`LICENSE`).
