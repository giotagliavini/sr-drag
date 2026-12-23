#!/usr/bin/env python3
"""Test whether the held-out gain of Phi^1.15 in the scaffold (Table S3)
survives refitting the exponent per fold.

The exponent 1.1513 came from the slot search on all 33 families, so
frozen it has seen the test families, while a and b of eq. (18) are
refitted per fold. Here q is refitted per fold with a and b:

    q = 1            fixed      eq. (18)
    q = 1.1513       fixed      the Table S3 row
    q fitted per fold           the same model, exponent refitted

Writes results/revision_2026-10-27<TAG>/P1_phi_exponent.csv.

    python src/revision/p1_phi_exponent.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
# P1_TAG isolates a rerun: tagged inputs and outputs, so the main run
# is never overwritten
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
import p1_hs as H                                           # noqa: E402
import p1_law
import selection as sel
import p1_slot as S                                         # noqa: E402

EXP = np.log(10.0)/2.0
OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)


def predict(d, q, a, b):
    """(C_D, v) of eq. (18) with Phi^q in place of Phi in the scaffold."""
    T = d.sphericity.values**q
    cs, ct, newt, w, sl = S.parts(d, d.crosswise_sph.values, T)
    cs = (1 - w)*cs + w*sl
    NG = newt*10.0**np.clip(p1_law.eval_params((a, b), d), -3, 3)
    cd = cs/d.Re.values + ct/np.sqrt(d.Re.values) + NG
    X = d.X.values
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(90):
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return cd, np.sqrt(lo*hi)*d.nu.values/d.D.values


def fit(train, q=None, loss='family-mean', sphere_row=None):
    """Refit a, b and optionally the exponent q.

    loss='family-mean' is the loss of p1_structures.fit, used for every
    other constant in Part 1: one residual per family, the family mean
    of log10(C_D,pred) - log10(C_D).

    loss='slot-mse' is the slot search's selection statistic, the root
    of the family mean of the squared log residual, which also charges
    within-family scatter. Reported as a check on the loss choice.
    """
    fam = train.family.values
    uf = np.unique(fam)
    y = np.log10(train.Cd.values)

    lo_w, hi_w = sel.sphere_window()

    def resid(p):
        qq = q if q is not None else np.clip(p[2], 0.3, 3.0)
        cd, _ = predict(train, qq, p[0], p[1])
        r = np.log10(np.clip(cd, 1e-9, None)) - y
        r = np.nan_to_num(r, nan=10.0, posinf=10.0, neginf=10.0)
        if loss == 'slot-mse':
            out = list(np.sqrt(np.array([(r[fam == f]**2).mean()
                                         for f in uf])))
        else:
            out = [r[fam == f].mean() for f in uf]
        # the sphere barrier of p1_final.fit; without it the steeper
        # variant gains by leaving the sphere window
        pen = 0.0
        if sphere_row is not None:
            with np.errstate(all='ignore'):
                try:
                    ds = float(np.atleast_1d(p1_law.eval_params(
                        (p[0], p[1]), sphere_row))[0])
                    pen = 30.0*max(0.0, lo_w - ds, ds - hi_w)
                except Exception:                        # noqa: BLE001
                    pen = 0.0
        out.append(pen)
        return np.array(out, float)
    # start from p1_law's constants: its template negates the second
    # parameter, so a literal start would get the sign of b wrong
    _a, _b = p1_law.template3()[1]
    p0 = [_a, _b] if q is not None else [_a, _b, 1.0]
    return least_squares(resid, p0, max_nfev=600).x


def main():
    d = H.load().reset_index(drop=True)
    srow = sel.sphere_row(d[d.family.str.endswith(':sphere')])
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                     'folds.csv'))
    MODELS = [('q = 1, equation (1)', 1.0, False, 'family-mean'),
              ('q = 1.1513, frozen', EXP, False, 'family-mean'),
              ('q fitted per fold', None, True, 'family-mean'),
              ('q fitted, slot MSE loss', None, True, 'slot-mse'),
              # eq. (18) under the same loss, so the slot-MSE row is
              # compared like for like
              ('q = 1, slot MSE loss', 1.0, False, 'slot-mse')]
    recs = []
    for r in sorted(folds.rep.unique()):
        te = set(folds[(folds.rep == r) & (folds.split == 'test')].group)
        tr = set(folds[(folds.rep == r) & (folds.split == 'train')].group)
        train = d[d.group.isin(tr)]
        m = d.group.isin(te).values
        for name, q, free, ls in MODELS:
            p = fit(train, None if free else q, loss=ls,
                    sphere_row=srow)
            qq = (np.clip(p[2], 0.3, 3.0) if free else q)
            cd, v = predict(d, qq, p[0], p[1])
            recs.append(dict(rep=r, model=name, q=float(qq),
                             drag=H.mape(cd[m], d.Cd.values[m]),
                             speed=H.mape(v[m], d.v.values[m])))
    t = pd.DataFrame(recs)
    t.to_csv(os.path.join(OUT, 'P1_phi_exponent.csv'), index=False)
    g = t.groupby('model').agg(drag=('drag', 'mean'),
                               drag_sd=('drag', lambda x: x.std(ddof=1)),
                               speed=('speed', 'mean'),
                               speed_sd=('speed', lambda x: x.std(ddof=1)),
                               q_mean=('q', 'mean'),
                               q_sd=('q', lambda x: x.std(ddof=1)))
    g = g.reindex([m[0] for m in MODELS])
    pd.set_option('display.width', 200)
    print('Held out on the 20 folds, MAPE in per cent\n')
    print(g.to_string(float_format=lambda x: f'{x:8.3f}'))

    base = t[t.model == 'q = 1, equation (1)'].set_index('rep')
    print('\npaired against equation (1), positive = the alternative is better')
    for name, *_ in MODELS[1:]:
        o = t[t.model == name].set_index('rep')
        dd = base.drag - o.drag
        ds = base.speed - o.speed
        print(f'  {name:22s} drag {dd.mean():+.3f} +- {dd.std(ddof=1):.3f} '
              f'(better in {int((dd > 0).sum())}/{len(dd)})   '
              f'speed {ds.mean():+.3f} +- {ds.std(ddof=1):.3f} '
              f'(better in {int((ds > 0).sum())}/{len(ds)})')
    q = t[t.model == 'q fitted per fold'].q
    print(f'\nfitted exponent across folds: mean {q.mean():.3f}, '
          f'sd {q.std(ddof=1):.3f}, range {q.min():.3f} to {q.max():.3f}')


if __name__ == '__main__':
    main()
