#!/usr/bin/env python3
"""Can a steeper sphericity, Phi^1.15 in the scaffold, replace the correction
of eq. (18)? Checks the "Phi^1.15 in the scaffold" row of Table S3, which keeps
delta = a^CSF + b and changes only the sphericity slot.

Four combinations, all held out on the same 20 family folds, with
whatever constants each needs refitted on the training families:

    Phi,       delta = 0          Holzer-Sommerfeld as published
    Phi^1.15,  delta = 0          a steeper sphericity, no correction
    Phi,       delta = a^CSF + b  eq. (18)
    Phi^1.15,  delta = a^CSF + b  the Table S3 row

If the second stays near the first, the correction does the work; if it
recovers most of the gap, the two are interchangeable.

    python src/revision/p1_phi_nocorr.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
# P1_TAG reads tagged results and writes tagged outputs, so a rerun
# cannot overwrite the baseline.
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
import p1_hs as H                                           # noqa: E402
import p1_law
import selection as sel
import p1_slot as S                                         # noqa: E402

EXP = np.log(10.0)/2.0                  # 1.1513, from log(sqrt(Phi))
OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)


def predict(d, T, g):
    """cd and v for sphericity slot T and log-correction g."""
    cs, ct, newt, w, sl = S.parts(d, d.crosswise_sph.values, T)
    cs = (1 - w)*cs + w*sl
    NG = newt*10.0**np.clip(g, -3, 3)
    cd = cs/d.Re.values + ct/np.sqrt(d.Re.values) + NG
    X = d.X.values
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(90):
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return cd, np.sqrt(lo*hi)*d.nu.values/d.D.values


def fit_ab(train, T, sphere_row=None):
    """Refit a and b of delta = a^CSF + b on the training families,
    under the sphere condition.

    The barrier is the one p1_final.fit applies, so the Phi row
    reproduces the eq. (18) number of Table 3.
    """
    fam = train.family.values
    uf = np.unique(fam)
    y = np.log10(train.Cd.values)
    lo, hi = sel.sphere_window()

    def resid(p):
        g = p1_law.eval_params(p, train)
        cd, _ = predict(train, T[train.index.values], g)
        r = np.log10(np.clip(cd, 1e-9, None)) - y
        r = np.nan_to_num(r, nan=10.0, posinf=10.0, neginf=10.0)
        out = [r[fam == f].mean() for f in uf]
        pen = 0.0
        if sphere_row is not None:
            with np.errstate(all='ignore'):
                try:
                    ds = float(np.atleast_1d(
                        p1_law.eval_params(p, sphere_row))[0])
                    pen = 30.0*max(0.0, lo - ds, ds - hi)
                except Exception:                        # noqa: BLE001
                    pen = 0.0
        out.append(pen)
        return np.array(out, float)
    return least_squares(resid, list(p1_law.template3()[1]),
                         max_nfev=400).x


def main():
    d = H.load().reset_index(drop=True)
    srow = sel.sphere_row(d[d.family.str.endswith(':sphere')])
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                     'folds.csv'))
    phi = d.sphericity.values
    SLOT = {'Phi': phi, 'Phi^1.15': phi**EXP}
    rows = []
    for tname, T in SLOT.items():
        for cname in ('no correction', 'delta = a^CSF + b'):
            dr, sp = [], []
            for r in sorted(folds.rep.unique()):
                te = set(folds[(folds.rep == r)
                               & (folds.split == 'test')].group)
                tr = set(folds[(folds.rep == r)
                               & (folds.split == 'train')].group)
                m = d.group.isin(te).values
                if cname == 'no correction':
                    g = np.zeros(len(d))
                else:
                    train = d[d.group.isin(tr)]
                    p = fit_ab(train, T, sphere_row=srow)
                    g = p1_law.eval_params(p, d)
                cd, v = predict(d, T, g)
                dr.append(H.mape(cd[m], d.Cd.values[m]))
                sp.append(H.mape(v[m], d.v.values[m]))
            rows.append(dict(sphericity=tname, correction=cname,
                             n_const=0 if cname == 'no correction' else 2,
                             drag=np.mean(dr), drag_sd=np.std(dr, ddof=1),
                             speed=np.mean(sp),
                             speed_sd=np.std(sp, ddof=1)))
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print('Held out on the 20 Part 1 family folds, MAPE in per cent\n')
    print(t.to_string(index=False, float_format=lambda x: f'{x:8.2f}'))
    t.to_csv(os.path.join(OUT, 'P1_phi_nocorrection.csv'), index=False)
    g = t.set_index(['sphericity', 'correction'])
    hs = g.loc[('Phi', 'no correction')].drag
    eq = g.loc[('Phi', 'delta = a^CSF + b')].drag
    p0 = g.loc[('Phi^1.15', 'no correction')].drag
    p1 = g.loc[('Phi^1.15', 'delta = a^CSF + b')].drag
    print(f'\n  the correction is worth      {hs - eq:+.2f} points '
          f'({hs:.2f} -> {eq:.2f})')
    print(f'  Phi^1.15 alone is worth      {hs - p0:+.2f} points '
          f'({hs:.2f} -> {p0:.2f})')
    print(f'  Phi^1.15 on top of equation (1)  {eq - p1:+.2f} points '
          f'({eq:.2f} -> {p1:.2f})')
    print(f'\n  share of the correction\'s gain that Phi^1.15 alone '
          f'recovers: {100*(hs - p0)/(hs - eq):.0f} %')


if __name__ == '__main__':
    main()
