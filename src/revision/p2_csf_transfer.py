#!/usr/bin/env python3
"""Compare the mesh CSF with the silhouette CSF_2 on the laboratory
particles, by dataset and habit class (Table S1).

CSF = S/sqrt(L I) from the mesh; CSF_2 = alpha d_mean/sqrt(d_max d_min)
from three camera views (eq. 3, computed in src_2D/p3_frame.py). Read
from results_2D_armB<TAG>/p3_frame.csv, all Re.

Per particle: CSF_2/CSF, Phi_perp,2/Phi_perp, and A/A_p = 1/psi, where
psi = A_p/A_cam = Cd_obs/Cd (see p3_frame.py); A_p varies by run for
TRAIL (per-run area ratio), so A/A_p is the particle median over runs.
delta(CSF_2) - delta(CSF) = a^CSF_2 - a^CSF with a of eq. (18)
(b cancels).

Habit classes as in Table 1 (the mapping of p1_group_holdout.py);
the two Tatsii spheres are in "all" and reported on their own.

Writes A7_csf_transfer.csv, A7_csf_transfer_particles.csv and
A7_csf_transfer.tex to results/revision_2026-10-27<TAG>/.

    python src/revision/p2_csf_transfer.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import p1_group_holdout as GH                               # noqa: E402

_TAG = os.environ.get('P1_TAG', '')
OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
A = 0.7346                                   # a of eq. (18)

CLASS = {}
for n in GH.PLATE:
    CLASS[f'TRAIL:{n}'] = 'plate-like'
for n in GH.ROSETTE:
    CLASS[f'TRAIL:{n}'] = 'rosettes'
for n in GH.COLUMN:
    CLASS[f'TRAIL:{n}'] = 'column-like'
for n in GH.AGG_TRAIL:
    CLASS[f'TRAIL:{n}'] = 'aggregates'
for n in GH.KOB:
    CLASS[f'Kobschall:{n}'] = 'aggregates'
for n in GH.FIB:
    CLASS[f'Tatsii:{n}'] = 'fibers'
CLASS['Tatsii:sphere'] = 'spheres'
ORDER = ['plate-like', 'rosettes', 'column-like', 'aggregates', 'fibers',
         'spheres', 'all']


def q(x, p):
    return float(np.percentile(x, p))


def main():
    f = pd.read_csv(os.path.join(P, 'results_2D_armB' + _TAG,
                                 'p3_frame.csv'))
    f['A_over_Ap'] = f.Cd/f.Cd_obs                    # = 1/psi
    pt = (f.groupby('group')
          .agg(family=('family', 'first'), dataset=('campaign', 'first'),
               runs=('Cd', 'size'), CSF=('CSF', 'first'),
               csf2=('csf2', 'first'), csf2_sd=('csf2', 'std'),
               perp=('crosswise_sph', 'first'), perp2=('perp2', 'first'),
               A_over_Ap=('A_over_Ap', 'median'),
               ar2=('Ar2', 'first'), flat2=('flat2', 'first'))
          .reset_index())
    pt['habit'] = pt.family.map(CLASS)
    assert pt.habit.notna().all(), pt[pt.habit.isna()].family.unique()
    assert (pt.csf2_sd.fillna(0) < 1e-9).all(), 'csf2 varies by run'
    pt['r_csf'] = pt.csf2/pt.CSF
    pt['r_perp'] = pt.perp2/pt.perp
    pt['ddelta'] = A**pt.csf2 - A**pt.CSF
    pt['dCN_pct'] = 100*(10**pt.ddelta - 1)
    # last column of Table S1: size of the change, whatever its sign
    pt['absdCN_pct'] = 100*(10**pt.ddelta.abs() - 1)
    pt.to_csv(os.path.join(OUT, 'A7_csf_transfer_particles.csv'),
              index=False)
    print(f'{len(pt)} particles, '
          f'{pt.dataset.value_counts().to_dict()}')

    def stat(s, scope, name):
        r = dict(scope=scope, group=name, particles=len(s))
        for k in ('r_csf', 'r_perp', 'A_over_Ap', 'ddelta', 'dCN_pct'):
            r[f'{k}_med'] = s[k].median()
            r[f'{k}_p10'] = q(s[k], 10)
            r[f'{k}_p90'] = q(s[k], 90)
        r['absddelta_med'] = s.ddelta.abs().median()
        r['absdCN_pct_med'] = s.absdCN_pct.median()
        r['csf2_gt_csf'] = int((s.csf2 > s.CSF).sum())
        if len(s) >= 4:
            r['rho_csf'], r['p_csf'] = stats.spearmanr(s.CSF, s.csf2)
            r['rho_perp'], r['p_perp'] = stats.spearmanr(s.perp, s.perp2)
        return r

    rows = [stat(pt, 'all', 'all')]
    for ds in ('TRAIL', 'Kobschall', 'Tatsii'):
        rows.append(stat(pt[pt.dataset == ds], 'dataset', ds))
    for h in ORDER[:-1]:
        rows.append(stat(pt[pt.habit == h], 'habit', h))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'A7_csf_transfer.csv'), index=False)
    pd.set_option('display.width', 250)
    cols = ['group', 'particles', 'r_csf_med', 'r_csf_p10', 'r_csf_p90',
            'rho_csf', 'p_csf', 'csf2_gt_csf', 'ddelta_med',
            'ddelta_p10', 'ddelta_p90', 'absddelta_med', 'dCN_pct_med',
            'dCN_pct_p10', 'dCN_pct_p90', 'r_perp_med', 'r_perp_p10',
            'r_perp_p90', 'rho_perp', 'A_over_Ap_med', 'A_over_Ap_p10',
            'A_over_Ap_p90']
    print(t[cols].round(3).T.to_string())

    lab = {'all': 'all', 'plate-like': 'plate-like',
           'rosettes': 'rosettes', 'column-like': 'column-like',
           'aggregates': 'aggregates', 'fibers': 'fibers',
           'spheres': 'spheres'}

    def rng(r, k):
        return (f'{r[k + "_med"]:.2f} & '
                f'{r[k + "_p10"]:.2f}--{r[k + "_p90"]:.2f}')
    L = ['\\begin{tabular}{@{}lcccccccccc@{}}', '\\toprule',
         'habit class & particles & '
         '\\multicolumn{2}{c}{$\\mathrm{CSF}_2/\\mathrm{CSF}$} & '
         '\\multicolumn{2}{c}{$\\Phi_{\\perp,2}/\\Phi_\\perp$} & '
         '\\multicolumn{2}{c}{$A/A_p$} & '
         '$|\\Delta\\delta|$ (dex) & change of $C_N$ (\\%) \\\\',
         '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}',
         ' & & median & 10th--90th & median & 10th--90th & median & '
         '10th--90th & median & median \\\\', '\\midrule']
    by = t.set_index('group')
    for g in ORDER:
        if g == 'all':
            L.append('\\midrule')
        r = by.loc[g]
        L.append(f'{lab[g]} & {int(r.particles)} & {rng(r, "r_csf")} & '
                 f'{rng(r, "r_perp")} & {rng(r, "A_over_Ap")} & '
                 f'{r.absddelta_med:.3f} & {r.absdCN_pct_med:.1f} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    tex = '\n'.join(L)
    open(os.path.join(OUT, 'A7_csf_transfer.tex'), 'w').write(tex + '\n')
    print('\n' + tex)
    print(f'\n-> {OUT}/A7_csf_transfer.csv, _particles.csv, .tex')


if __name__ == '__main__':
    main()
