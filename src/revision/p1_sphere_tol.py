#!/usr/bin/env python3
"""Sensitivity of the constants of eq. (18) and of the held-out error to
the Newton-range tolerance of the sphere condition (iii) (Table S4).

Condition (iii) bounds the median deviation from the sphere drag curve
over 0.1 <= Re <= 1e4 (10 %, fixed here) and the maximum deviation above
Re = 1e3 (selection.SPHERE_TOL_NEWTON, 15 % in the paper). The second
is set to 5, 10 and 15 %; selection.sphere_window() turns each into a
window for delta_circ and p1_final.fit refits within it. If a tolerance
admits no delta_circ, the smallest one that does is found in steps of
0.1 %.

    python src/revision/p1_sphere_tol.py

Writes results/p1_hs<TAG>/sphere_tol/summary.csv, per_rep.csv and
table.tex.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(P, 'src'))
import p1_final as F                                        # noqa: E402
import p1_hs as H                                           # noqa: E402
import selection as sel                                     # noqa: E402
from drag_correlations import cd_sphere_clift_gauvin        # noqa: E402

_TAG = os.environ.get('P1_TAG', '')
OUT = os.path.join(P, 'results', 'p1_hs' + _TAG, 'sphere_tol')
TOLS = [0.05, 0.10, 0.15]


def window(tol):
    sel.SPHERE_TOL_NEWTON = tol
    return sel.sphere_window()


def main():
    print('run settings: ' + ' '.join(f'{k}={v}' for k, v in
                                      H.effective_env().items()))
    os.makedirs(OUT, exist_ok=True)
    pub = sel.SPHERE_TOL_NEWTON
    tols = list(TOLS)
    empty = [t for t in tols if np.isnan(window(t)[0])]
    t_min = None
    if empty:
        for t in np.arange(0.05, 0.1501, 0.001):
            if not np.isnan(window(t)[0]):
                t_min = round(float(t), 3)
                break
        print(f'empty windows at {empty}; smallest admissible '
              f'tolerance {t_min}')
        tols = sorted(set(tols) | {t_min})

    d_all = H.load()
    row = F._sphere_row(d_all)
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                     'folds.csv'))
    cg = float(cd_sphere_clift_gauvin(np.array([1e4]))[0])
    rows, prow = [], []
    for tol in tols:
        lo, hi = window(tol)
        r = dict(tol=tol, window_lo=lo, window_hi=hi,
                 admissible=not np.isnan(lo))
        if np.isnan(lo):
            rows.append(r)
            print(f'tol {tol:.3f}: no admissible delta_circ')
            continue
        F.SPHERE_WINDOW = (lo, hi)
        p = F.fit(d_all)
        a, b = float(p[0]), float(p[1])
        ds = float(F.g_of(p, row)[0])
        cd4 = float(F.drag(row, p, Re=np.array([1e4]))[0])
        dr, sp = [], []
        for rep in sorted(folds.rep.unique()):
            d = H.load(rep)
            tr, te = d[d.split == 'train'], d[d.split == 'test']
            pr = F.fit(tr)
            dr.append(H.mape(F.drag(te, pr), te.Cd.values))
            sp.append(H.mape(F.speed(te, pr), te.v.values))
            prow.append(dict(tol=tol, rep=rep, a=pr[0], b=pr[1],
                             dsph=float(F.g_of(pr, row)[0]),
                             drag=dr[-1], speed=sp[-1]))
        r.update(a=a, b=b, delta_circ=ds,
                 drag=np.mean(dr), drag_sd=np.std(dr, ddof=1),
                 speed=np.mean(sp), speed_sd=np.std(sp, ddof=1),
                 sphere_dev_1e4=cd4/cg - 1,
                 corr_csf0=10**(1 - b), corr_csf1=10**(a - b))
        rows.append(r)
        print(f'tol {tol:.3f}: window [{lo:+.4f}, {hi:+.4f}]  a {a:.4f} '
              f'b {b:.4f} dsph {ds:+.4f}  CD {r["drag"]:.2f} +/- '
              f'{r["drag_sd"]:.2f}  vt {r["speed"]:.2f} +/- '
              f'{r["speed_sd"]:.2f}  dev@1e4 {100*r["sphere_dev_1e4"]:+.1f}%'
              f'  10^d(0) {r["corr_csf0"]:.3f} 10^d(1) {r["corr_csf1"]:.3f}')
    sel.SPHERE_TOL_NEWTON = pub
    t = pd.DataFrame(rows)
    for k, v in H.effective_env().items():
        t[k] = v
    t.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    pd.DataFrame(prow).to_csv(os.path.join(OUT, 'per_rep.csv'),
                              index=False)

    L = ['\\begin{tabular}{@{}l' + 'c'*len(t) + '@{}}', '\\toprule',
         'tolerance above $Re=10^3$ & ' + ' & '.join(
             f'{100*x:.0f}\\,\\%' if abs(100*x - round(100*x)) < 1e-6
             else f'{100*x:.1f}\\,\\%' for x in t.tol) + ' \\\\',
         '\\midrule']

    def cell(r, f):
        return '--' if not r.admissible else f(r)
    spec = [
        ('admissible $\\delta_\\circ$',
         lambda r: f'${r.window_lo:.4f}$ to ${r.window_hi:.4f}$'
         .replace('-', '-')),
        ('$a$', lambda r: f'{r.a:.4f}'),
        ('$b$', lambda r: f'{r.b:.4f}'),
        ('$\\delta_\\circ=a-b$', lambda r: f'${r.delta_circ:.4f}$'),
        ('$C_D$, held out (\\%)',
         lambda r: f'{r.drag:.2f} $\\pm$ {r.drag_sd:.2f}'),
        ('$v_t$, held out (\\%)',
         lambda r: f'{r.speed:.2f} $\\pm$ {r.speed_sd:.2f}'),
        ('deviation at $Re=10^4$',
         lambda r: f'${100*r.sphere_dev_1e4:+.1f}$\\,\\%'),
        ('$10^{\\,\\delta}$ at $\\mathrm{CSF}\\to0$',
         lambda r: f'{r.corr_csf0:.2f}'),
        ('$10^{\\,\\delta}$ at $\\mathrm{CSF}=1$',
         lambda r: f'{r.corr_csf1:.2f}')]
    for lab, f in spec:
        L.append(lab + ' & ' + ' & '.join(
            cell(r, f) if (r.admissible or lab.startswith('admissible'))
            and r.admissible else ('none' if lab.startswith('admissible')
                                   else '--')
            for r in t.itertuples()) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    tex = '\n'.join(L).replace('$-', '$-')
    open(os.path.join(OUT, 'table.tex'), 'w').write(tex + '\n')
    print('\n' + tex)
    print(f'\n-> {OUT}')


if __name__ == '__main__':
    main()
