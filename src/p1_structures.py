#!/usr/bin/env python3
"""Compare candidate Newton-correction structures on identical data
(alternatives to eq. (18), Table S3).

The 20 repetitions cannot be compared with each other, since each is scored
on a different held-out set. Here every structure has its constants refitted
in every repetition's training half and is scored on that repetition's
held-out families, so all structures meet the same 20 test sets.

Structures, with how often each won a repetition of the search:
  c / CSF                          won  9/20  (modal form)
  a^CSF + b                        the --rep all pick
  (CSF * a) + b                    won  2/20
  (I_star_stl - a) * CSF + b       won  2/20 (two spellings)
  log(I_star_stl + a^CSF)          won  1/20
  I_star_stl + I_ratio_ac * a      won  1/20  (a CSF-free control)

    python src/p1_structures.py   ->  results/p1_hs<TAG>/structures.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_hs as H
import p1_law
import selection as sel

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P1_TAG suffixes the result folders, so a convention variant (e.g.
# TRAIL_AP=area_ratio) cannot overwrite the baseline run.
_TAG = os.environ.get('P1_TAG', '')

OUT = os.path.join(P, 'results', 'p1_hs' + _TAG)

REPORTED_LABEL = p1_law.expr3()[0] + '   (--rep all pick)'

STRUCT = {
    'c / CSF':
        (lambda p, d: p[0]/d.CSF.values, [0.0067]),
    '(CSF*a) + b':
        (lambda p, d: p[0]*d.CSF.values + p[1], [-0.27, 0.16]),
    '(I*_stl - a)*CSF + b':
        (lambda p, d: (d.I_star_stl.values - p[0])*d.CSF.values + p[1],
         [0.37, 0.15]),
    'log(I*_stl + a^CSF)':
        (lambda p, d: np.log(np.clip(d.I_star_stl.values
                                     + np.abs(p[0])**d.CSF.values,
                                     1e-9, None)), [0.82]),
    # the correction of eq. (18), taken from p1_law so this row always
    # matches the selected law
    REPORTED_LABEL:
        (p1_law.fn3()[0], list(p1_law.fn3()[1])),
    'a^CSF + b':
        (lambda p, d: np.abs(p[0])**d.CSF.values + p[1], [0.744, -0.842]),
    # listed explicitly, not only through REPORTED_LABEL, so it stays
    # in the comparison whichever form the selection returns
    'b - a*sqrt(CSF)':
        (lambda p, d: p[1] - p[0]*np.sqrt(d.CSF.values),
         [0.3410, 0.2260]),
    'I*_stl + a*I_ratio_ac  (no CSF)':
        (lambda p, d: d.I_star_stl.values + p[0]*d.I_ratio_ac.values,
         [-0.19]),
}


_SPHERE_ROW = []


def sphere_row_cached():
    """The sphere descriptors, loaded once. All unity by definition, so
    nothing measured enters the barrier."""
    if not _SPHERE_ROW:
        d = H.load()
        _SPHERE_ROW.append(
            sel.sphere_row(d[d.family.str.endswith(':sphere')]))
    return _SPHERE_ROW[0]


def fit(fn, p0, train, kappa=1.0, sphere_row=None):
    """Refit the structure's constants on this training half.

    One residual per shape family plus the sphere-window barrier, the
    same fit p1_final.fit gives eq. (18). Without the barrier an
    alternative can buy accuracy with a sphere limit eq. (18) may not
    cross (two then appear better by 0.1-0.3 points).
    """
    cs_hs, ct, newt, w, sl = H.parts(train)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    base = cs/train.Re.values + ct/np.sqrt(train.Re.values)
    y = np.log10(train.Cd.values)
    fam = train.family.values
    uf = np.unique(fam)
    lo, hi = sel.sphere_window()
    # Constrained by default, so callers that pass no sphere row (e.g.
    # p1_heldout for Table 3) get the same fit as the rest. Pass
    # sphere_row=False for an unconstrained fit.
    if sphere_row is None:
        sphere_row = sphere_row_cached()

    def resid(p):
        with np.errstate(all='ignore'):
            cd = base + newt*10.0**np.clip(fn(p, train), -3, 3)
        r = np.log10(np.clip(cd, 1e-9, None)) - y
        r = np.nan_to_num(r, nan=10.0, posinf=10.0, neginf=10.0)
        out = [r[fam == f].mean() for f in uf]
        pen = 0.0
        if sphere_row is not None and sphere_row is not False:
            with np.errstate(all='ignore'):
                try:
                    ds = float(np.atleast_1d(fn(p, sphere_row))[0])
                    pen = 30.0*max(0.0, lo - ds, ds - hi)
                except Exception:                        # noqa: BLE001
                    pen = 0.0
        out.append(pen)
        return np.array(out, float)
    try:
        return least_squares(resid, p0, max_nfev=400).x
    except Exception:
        return np.asarray(p0, float)


def score(fn, p, d, kappa=1.0):
    cs_hs, ct, newt, w, sl = H.parts(d)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    with np.errstate(all='ignore'):
        cd = (cs/d.Re.values + ct/np.sqrt(d.Re.values)
              + newt*10.0**np.clip(fn(p, d), -3, 3))
    NG = newt*10.0**np.clip(fn(p, d), -3, 3)
    X = d.X.values
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(80):
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    v = np.sqrt(lo*hi)*d.nu.values/d.D.values
    return H.mape(cd, d.Cd.values), H.mape(v, d.v.values)


def main():
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG, 'folds.csv'))
    reps = sorted(folds.rep.unique())
    rows = []
    d_all = H.load()
    sphere_row = sel.sphere_row(
        d_all[d_all.family.str.endswith(':sphere')])
    for name, (fn, p0) in STRUCT.items():
        for rep in reps:
            d = H.load(rep)
            tr, te = d[d.split == 'train'], d[d.split == 'test']
            p = fit(fn, p0, tr, sphere_row=sphere_row)
            dg, sp = score(fn, p, te)
            rows.append(dict(structure=name, rep=rep, drag=dg,
                             speed=sp, npar=len(p0)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'structures.csv'), index=False)
    g = t.groupby('structure').agg(
        npar=('npar', 'first'),
        drag=('drag', 'mean'), drag_sd=('drag', 'std'),
        speed=('speed', 'mean'), speed_sd=('speed', 'std')).round(2)
    g = g.sort_values('drag')
    print('Constants refitted per repetition; every structure scored on '
          'the SAME 20 held-out sets\n')
    print(g.to_string())
    # paired comparison against the winner
    best = g.index[0]
    print(f'\npaired against "{best}" (same repetition, same test set):')
    ref = t[t.structure == best].set_index('rep').drag
    for name in g.index[1:]:
        d_ = t[t.structure == name].set_index('rep').drag - ref
        print(f'  {name:32s} {d_.mean():+5.2f} +/- {d_.std():4.2f} pp'
              f'   worse in {int((d_ > 0).sum())}/{len(d_)} reps')
    print(f'\n-> {OUT}/structures.csv')


if __name__ == '__main__':
    main()
