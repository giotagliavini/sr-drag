#!/usr/bin/env python3
"""Collect the Part 1 tables of the paper from stored run outputs into
results/p1_hs/paper_tables/; nothing is recomputed.

    python src/p1_tables.py

  repetitions.csv       the 20 resampling draws: expression selected,
                        structural form, complexity, kappa, and the
                        held-out drag/speed for each
  structures.csv        candidate forms compared on IDENTICAL data
                        (constants refitted per draw)
  per_family.csv        every family x every model (written by
                        p1_perfamily.py)
  model_summary.csv     families under 20%, median, worst (ditto)
  final_formula.csv     the published constants (written by p1_final.py)
  paired_structures.csv paired per-repetition differences against the
                        best structure - the form-choice argument
  form_frequency.csv    how often each structural form was selected
  reference_scores.csv  the published drag laws on the same 20
                        held-out sets, none refitted (Table 2). The
                        'v1 ' rows of results/p1/reference_scores.csv
                        are dropped: they were fitted on TRAIL and
                        Tatsii data, so they are not independent
  dataset_summary.csv   what each campaign contributes: runs,
                        particles, families, and the ranges covered
  cv_headline.csv       the one-line accuracy claim

Every table is written twice: .csv to compute with, .tex ready to
\\input into the manuscript.
"""
import glob
import json
import os
import re as _re
import sys

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P1_TAG suffixes the result folders, so a convention variant (e.g.
# TRAIL_AP=area_ratio) cannot overwrite the baseline run.
_TAG = os.environ.get('P1_TAG', '')

OUT = os.path.join(P, 'results', 'p1_hs' + _TAG)
TB = os.path.join(OUT, 'paper_tables')
NUM = _re.compile(r'(?<![\w.\]])-?\d+\.\d+(?:e-?\d+)?|(?<![\w.\]])-?\d+(?![\w.])')


def main():
    os.makedirs(TB, exist_ok=True)

    t = pd.concat([pd.read_csv(p) for p in
                   sorted(glob.glob(os.path.join(OUT, 'rep*',
                                                 'scores.csv')))],
                  ignore_index=True)
    h = t[t.subset == 'held-out families'].copy()
    h['form'] = h.g.map(lambda e: NUM.sub('c', _re.sub(r'\^', '**',
                                                       str(e))))
    cols = ['rep', 'g', 'form', 'complexity', 'kappa', 'n', 'drag',
            'speed']
    h[cols].sort_values('rep').to_csv(
        os.path.join(TB, 'repetitions.csv'), index=False)

    vc = h.form.value_counts().rename_axis('form').reset_index(
        name='times_selected')
    vc['share_pct'] = (100*vc.times_selected/len(h)).round(0)
    vc.to_csv(os.path.join(TB, 'form_frequency.csv'), index=False)

    src = os.path.join(OUT, 'structures.csv')
    if os.path.exists(src):
        s = pd.read_csv(src)
        g = s.groupby('structure').agg(
            n_params=('npar', 'first'),
            drag=('drag', 'mean'), drag_sd=('drag', 'std'),
            speed=('speed', 'mean'),
            speed_sd=('speed', 'std')).round(2).sort_values('drag')
        g.reset_index().to_csv(
            os.path.join(TB, 'structure_comparison.csv'), index=False)

        # paired by repetition, so the difference is the structure alone
        ref = s[s.structure == g.index[0]].set_index('rep').drag
        pr = []
        for n in g.index:
            dd = s[s.structure == n].set_index('rep').drag - ref
            pr.append(dict(structure=n, n_params=int(
                s[s.structure == n].npar.iloc[0]),
                drag=round(g.drag[n], 2),
                delta_vs_best=round(dd.mean(), 2),
                delta_sd=round(dd.std(), 2),
                worse_in_reps=int((dd > 0).sum()), n_reps=len(dd)))
        pd.DataFrame(pr).to_csv(
            os.path.join(TB, 'paired_structures.csv'), index=False)

    # runs, particles and ranges per campaign (Table 1)
    f = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                 'pooled_frame.csv'))
    rows = []
    for c, g in list(f.groupby('campaign')) + [('all', f)]:
        rows.append(dict(
            campaign=c, runs=len(g), particles=g.group.nunique(),
            families=g.family.nunique(),
            Re_min=round(g.Re.min(), 2), Re_max=round(g.Re.max(), 1),
            Cd_min=round(g.Cd.min(), 2), Cd_max=round(g.Cd.max(), 1),
            CSF_min=round(g.CSF.min(), 3),
            CSF_max=round(g.CSF.max(), 3),
            rho_ratio_min=round(g.rho_tilde.min(), 3),
            rho_ratio_max=round(g.rho_tilde.max(), 3)))
    pd.DataFrame(rows).to_csv(os.path.join(TB, 'dataset_summary.csv'),
                              index=False)

    ref = os.path.join(P, 'results', 'p1' + _TAG, 'reference_scores.csv')
    if os.path.exists(ref):
        r = pd.read_csv(ref)
        r = r[~r.model.str.startswith('v1 ')]   # literature only
        (r.groupby('model').agg(
            drag=('drag', 'mean'), drag_sd=('drag', 'std'),
            speed=('speed', 'mean'), speed_sd=('speed', 'std'),
            n_repetitions=('rep', 'nunique')).round(2).reset_index()
         .sort_values('drag').to_csv(
            os.path.join(TB, 'reference_scores.csv'), index=False))

    fin = json.load(open(os.path.join(OUT, 'final.json')))
    pd.DataFrame([dict(
        quantity='drag', mape=round(h.drag.mean(), 2),
        sd=round(h.drag.std(), 2), n_repetitions=len(h),
        design='stratified 80/20 over 33 shape families, 20 draws')]
        + [dict(quantity='speed', mape=round(h.speed.mean(), 2),
                sd=round(h.speed.std(), 2), n_repetitions=len(h),
                design='same; speed by inverting the drag law')]
    ).to_csv(os.path.join(TB, 'cv_headline.csv'), index=False)

    # .tex copies of every table. Underscores are escaped by hand:
    # expressions and column names are full of them.
    def esc(v):
        return (str(v).replace('\\', '').replace('_', r'\_')
                .replace('^', r'\^{}').replace('%', r'\%'))
    for f in sorted(os.listdir(TB)):
        if not f.endswith('.csv'):
            continue
        tt = pd.read_csv(os.path.join(TB, f))
        for c in tt.columns:
            if not pd.api.types.is_numeric_dtype(tt[c]):
                tt[c] = tt[c].map(lambda v: esc(v) if pd.notna(v) else v)
        tt.columns = [esc(c) for c in tt.columns]
        tt.to_latex(os.path.join(TB, f[:-4] + '.tex'), index=False,
                    float_format='%.2f', na_rep='--')

    # README.md index of the tables
    WHAT = {
        'cv_headline':
            ("the accuracy claim and the design behind it",
             "abstract, results opening"),
        'dataset_summary':
            ("runs, particles, families and the Re / Cd / CSF / "
             "density ranges per campaign",
             "data section; replaces the counts figures used to "
             "carry in their legends"),
        'final_formula':
            ("a, b, kappa, monotonicity and sphere check, CV numbers",
             "the published equation"),
        'repetitions':
            ("the 20 draws: expression, blanked form, complexity, "
             "kappa, held-out drag and speed",
             "fig04; the selection section"),
        'form_frequency':
            ("how often each structural form was selected",
             "the form-choice argument (a table on purpose, not a "
             "plot)"),
        'structure_comparison':
            ("candidate forms scored on the SAME 20 held-out sets, "
             "constants refitted",
             "figS4"),
        'paired_structures':
            ("the same comparison, paired against the best form",
             "figS4; the c/CSF vs a^CSF+b discussion"),
        'reference_scores':
            ("the literature laws on the same 20 held-out sets",
             "fig01, fig02, figS1, figS2"),
        'per_family':
            ("every family x every model, drag and speed",
             "fig07, fig08"),
        'model_summary':
            ("families under 20%, median and worst, per model",
             "the headline per-family comparison"),
        'motion_regime':
            ("error by TRAIL falling regime (steady / zigzag / "
             "spiral / chaotic), all five models",
             "robustness: does the face-on descriptor assumption "
             "survive tumbling? written by p1_motion.py"),
        'unsteady_extension':
            ("four candidate unsteady-motion extensions of the "
             "published law, scored on the same 20 held-out sets with "
             "a and b frozen; split by the unsteadiness gate",
             "the negative result: no extension improves the spiral / "
             "chaotic particles; written by p1_unsteady.py"),
        'trajectory_analysis':
            ("inclination by motion class, what the projected-area "
             "argument predicts, and the observed bias",
             "why spiral/chaotic families cost the most and why "
             "face-on stays the reference; written by p1_trajectory.py"),
        'feature_usage':
            ("per feature: repetitions that offered it, that produced "
             "an admissible candidate with it, that selected it, and "
             "the median BIC gap to the winner",
             "why the search kept CSF and dropped W and I*_dyn; "
             "written by p1_features.py"),
    }
    with open(os.path.join(TB, 'README.md'), 'w') as fh:
        fh.write('# Part 1 paper tables\n\n'
                 'Regenerated by `src/p1_tables.py` (plus '
                 '`p1_final.py` and `p1_perfamily.py`). Each table is '
                 'written twice: `.csv` to compute with and `.tex` '
                 'ready to `\\input`.\n\n'
                 '| file | rows | what it holds | used in |\n'
                 '|---|---|---|---|\n')
        for f in sorted(os.listdir(TB)):
            if not f.endswith('.csv'):
                continue
            k = f[:-4]
            w, u = WHAT.get(k, ('', ''))
            n = len(pd.read_csv(os.path.join(TB, f)))
            fh.write(f'| `{f}` | {n} | {w} | {u} |\n')

    print(f'paper tables in {TB}:')
    for f in sorted(os.listdir(TB)):
        if f.endswith('.csv'):
            n = len(pd.read_csv(os.path.join(TB, f)))
            print(f'  {f:28s} {n:3d} rows  (+ .tex)')
    print(f'\npublished formula: Cd = C_S/Re + C_T/sqrt(Re) '
          f'+ newt_HS*10^(a^CSF + b)')
    print(f'  a = {fin["a"]:.6f}   b = {fin["b"]:.6f}   '
          f'kappa = {fin["kappa"]}')
    print(f'  CV: drag {h.drag.mean():.2f} +/- {h.drag.std():.2f} %, '
          f'speed {h.speed.mean():.2f} +/- {h.speed.std():.2f} %')


if __name__ == '__main__':
    main()
