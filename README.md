# Physics-constrained symbolic regression of particle drag and terminal velocity

Data and code for *Physics-constrained symbolic regression of the drag coefficient and terminal velocity of complex-shaped particles*, by G. Tagliavini (Empa) and P. Corso (SDSC, ETH Zurich). The repository rebuilds every table and figure of the paper from the derived datasets and the archived Pareto fronts. It also contains `sr3d`, a reference implementation of the drag correlation.

## The correlation

The drag coefficient is referenced to the area $A_p$ that the particle projects normal to the fall direction, and the Reynolds number to the maximum extent $D_{\max}$ of that projection:

$$C_D=\frac{2F_D}{\rho_f\,v_t^2\,A_p},\qquad Re=\frac{v_t\,D_{\max}}{\nu}.$$

The correlation (Eq. (18) of the paper) is

$$C_D=\frac{C_S}{Re}+\frac{C_T}{\sqrt{Re}}+C_N^{\mathrm{HS}}\,10^{\,\delta},\qquad \delta=a^{\,\mathrm{CSF}}-b,\qquad a=0.7346,\quad b=0.8502,$$

with the coefficients

$$C_S=(1-w)\,\Phi_\perp\,\frac{D_{\max}}{D_\mathrm{eq}}\left(\frac{8}{\sqrt{\Phi_\perp}}+\frac{16}{\sqrt{\Phi}}\right)+w\,\frac{32}{A_r\left[\ln(2p)+0.146\right]},$$

$$C_T=3\,\Phi_\perp\left(\frac{D_{\max}}{D_\mathrm{eq}}\right)^{1/2}\Phi^{-3/4},\qquad C_N^{\mathrm{HS}}=0.42\cdot10^{\,0.4\,(-\log_{10}\Phi)^{0.2}},$$

and the weight that switches on the slender-body term for fibers,

$$w=\sigma\left(3\ln\frac{p}{10}\right)\sigma\bigl(60\,(\epsilon-0.85)\bigr),\qquad \sigma(x)=\frac{1}{1+e^{-x}}.$$

The shape descriptors are computed from the volume $V$, the surface area $A_s$, and the extents $S\le I\le L$ of the bounding box aligned with the principal axes of inertia:

| descriptor | definition |
|---|---|
| volume-equivalent diameter | $D_\mathrm{eq}=(6V/\pi)^{1/3}$ |
| sphericity | $\Phi=\pi D_\mathrm{eq}^2/A_s$ |
| crosswise sphericity | $\Phi_\perp=\pi D_\mathrm{eq}^2/(4A_p)$ |
| Corey shape factor | $\mathrm{CSF}=S/\sqrt{LI}$ |
| aspect ratio | $p=L/S$ |
| area ratio, shape porosity | $A_r=A_p/(\pi D_{\max}^2/4)$, $\epsilon=1-A_r$ |

The terminal velocity follows from the Best number, which does not contain the velocity: find the $Re$ at which $C_D(Re)\,Re^2=X$, then $v_t=Re\,\nu/D_{\max}$, with

$$X=\frac{2\,|\rho_s-\rho_f|\,g\,V\,D_{\max}^2}{\rho_f\,\nu^2\,A_p}.$$

The correlation was tested for $1.4\le Re\le 8165$ and should not be used above $Re=10^4$.

`sr3d` implements these equations, with all inputs in SI units: `sr3d.cd` returns $C_D$, `sr3d.best_number` returns $X$, and `sr3d.vt` solves for $v_t$. The ratio $D_{\max}/D_\mathrm{eq}$ is not a separate input, since $D_{\max}/D_\mathrm{eq}=(\Phi_\perp A_r)^{-1/2}$. `sr3d.cd_2d` and `sr3d.vt_2d` take the silhouette descriptors of Eq. (3) of the paper instead, and `sr3d.silhouette_descriptors` computes them from three camera views.

## Rebuild the results

```bash
# Python 3.11
pip install numpy==2.4.6 pandas==3.0.5 scipy==1.17.1 matplotlib==3.11.0 \
    shapely==2.1.2 trimesh==5.0.0 pyarrow==25.0.1 jinja2==3.1.6 \
    pysr==1.5.10 juliacall==0.9.26 juliapkg==0.1.26 pytest
bash run_all.sh                     # about 1.5 h on 20 cores; logs in logs/
pytest tests
```

Only PySR needs Julia: its first import installs Julia and SymbolicRegression.jl 1.11.3. Two more packages, `manifold3d==3.5.2` and `openpyxl==3.1.5`, are needed only by `src/shape_descriptors.py` and by the spreadsheet reader of `src/symbolic_regression.py`, which `run_all.sh` does not run.

- No search is repeated: the scripts reuse the deposited fronts, and the selection, refits, scoring, tables and figures that follow are deterministic. The rebuilt values match the deposited ones to every printed digit.
- A run overwrites the few deposited result files in place. `git status` shows any change and `git checkout -- .` restores them; everything else the run writes is in `.gitignore`.
- The field retrieval needs MASCDB (Grazioli et al. 2022, doi:10.5281/zenodo.8083133, v1.1). Put `MASCdb_cam0.parquet`, `MASCdb_cam1.parquet`, `MASCdb_cam2.parquet` and `MASCdb_triplet.parquet` in `MASCDB/`. Without them, `run_all.sh` skips that step and keeps the deposited field results.

## Repeat a search

The PySR searches are the only stochastic step: they run multithreaded without a seed, so a new front agrees with ours only within the spread across the 20 repetitions. Delete the front to replace, run one of the commands below, then rerun `run_all.sh`.

```bash
python src/p1_hs.py --proj --rep K                       # correction of the pressure term; K = 0..19 or all
python src/revision/p1_slot_1800.py                      # slot search (inputs of the scaffold)
python src_2D/revision/p2_search_1800.py all 0 1 ... 19  # search on silhouette inputs
```

Every search runs 1800 iterations, as in the paper, and takes 8 to 20 min. The published runs used Python 3.11.6, PySR 1.5.10, SymbolicRegression.jl 1.11.3 and Julia 1.13.0, on an Intel i7-12800H (20 threads). A fresh install resolves Julia 1.11.9 with the same SymbolicRegression.jl. This affects only a repeated search.

## Contents

| path | contents |
|---|---|
| `results/p1_v5/pooled_frame.csv` | 1186 fall experiments of 217 particles in 33 shape families: measured C_D, Re, terminal velocity, fluid properties, 3D shape descriptors |
| `results/p1_v5/folds.csv` | the 20 family-level train/test splits |
| `results_2D_armB_v5/p3_frame*.csv` | the same runs with silhouette descriptors, in the broadside orientation and at measured fall angles |
| `data/`, `results/01_kobschall/`, `results/04_tatsii/` | per-run columns not in the pooled frame: motion labels, projected-area range, Best-number inputs |
| `results/p1_hs_v5/`, `results/p1_slot_v5_it1800/`, `results_2D_armB_v5/search_it1800/` | Pareto fronts of all 47 searches |
| `results/revision_2026-10-27_v5/` | held-out errors per repetition; per-snowflake MASCDB selection and retrieved mass (join on `flake_id`) |
| `src/`, `src_2D/`, `paper/make_fig.py` | analysis scripts; `run_all.sh` runs them in order |
| `sr3d/`, `tests/` | the correlation, the terminal-velocity solver and their tests |

Not included: the particle meshes and raw campaign tables (`src/shape_descriptors.py` shows how the descriptors were computed), MASCDB itself, and the particle image gallery. The exponent 1.4 of the regime variable W was set by hand, not fitted.

## Cite

If you use the correlation, the data, or the code, cite the paper:

> Tagliavini, G. and Corso, P. (2026). Physics-constrained symbolic regression of the drag coefficient and terminal velocity of complex-shaped particles. Manuscript submitted for publication.

The searches use PySR and SymbolicRegression.jl; if you repeat them, cite also:

> Cranmer, M. (2023). Interpretable machine learning for science with PySR and SymbolicRegression.jl. arXiv:2305.01582, doi:10.48550/arXiv.2305.01582.

## Data sources

The laboratory data and MASCDB are published under CC BY 4.0. The values taken from them, such as measured C_D, Re and velocities, keep that license: cite the sources when you use them.

- TRAIL: McCorquodale & Westbrook (2021), doi:10.1002/qj.3935, doi:10.1002/qj.3936; Stout et al. (2024), doi:10.5194/acp-24-11133-2024
- Köbschall et al. (2023), doi:10.1007/s00348-022-03539-x; data doi:10.48328/tudatalib-960
- Tatsii et al. (2024), doi:10.1021/acs.est.3c08209; data doi:10.5281/zenodo.10391708
- MASCDB: Grazioli et al. (2022), doi:10.1038/s41597-022-01269-7; data doi:10.5281/zenodo.8083133 (v1.1)

## License

MIT, for the code and the data (`LICENSE`).
