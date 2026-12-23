#!/usr/bin/env python3
"""Refits the two constants a, b of the reported correction on all 33
families and writes results/p1_hs<TAG>/final.json and
paper_tables/final_formula.csv (the constants of Table S4).

    P1_TAG=<tag> python src/p1_final.py

The expression is read from results/p1_hs<TAG>/all/selection.json, the
selection of the all-families search, and never typed here, so the
reported equation is the selection by construction. Only a and b are
fitted; C_T and C_N are Holzer-Sommerfeld and kappa in the slender-body
blend of eq. (10) is fixed at 1.

    C_D = C_S/Re + C_T/sqrt(Re) + C_N^HS 10^delta          eq. (18)

The accuracy claim is the cross-validated one in cv_summary.csv; the
in-sample errors printed here are for reference only.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_hs as H
import selection as sel

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P1_TAG suffixes the result folders, so a convention variant (e.g.
# TRAIL_AP=area_ratio) cannot overwrite the reported run
_TAG = os.environ.get('P1_TAG', '')

OUT = os.path.join(P, 'results', 'p1_hs' + _TAG)
KAPPA = 1.0

# The reported correction, read from the selection rather than typed.
_SEL = json.load(open(os.path.join(OUT, 'all', 'selection.json')))
G_FEATS = _SEL.get('feats', H.FULL)
_C0 = []
_NUM = re.compile(r'(?<![\w.])(\d+\.\d+(?:[eE]-?\d+)?)(?![\w.])')
G_TEMPLATE = _NUM.sub(
    lambda m: (_C0.append(float(m.group(1))), '@%d#' % (len(_C0) - 1))[1],
    _SEL['g'])
P0 = tuple(_C0)                      # the search's own constants, as init

# delta at a sphere must stay inside the window the admissibility
# conditions allow (median 10%, Newton-regime max 15%); an unconstrained
# refit leaves it (15.3% against the 15% bound)
N_FOLDS = int(pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                       'folds.csv')).rep.nunique())
_W = sel.sphere_window()      # derived from the condition itself
SPHERE_WINDOW = (float(os.environ.get('P1_DSPH_LO', _W[0])),
                 float(os.environ.get('P1_DSPH_HI', _W[1])))


def g_expr(p):
    """The selected expression with constants `p` substituted in."""
    e = G_TEMPLATE
    for i, v in enumerate(p):
        e = e.replace('@%d#' % i, repr(float(v)))
    return e


def g_of(p, d):
    """The reported correction, as the all-families search selected it."""
    return H.on(g_expr(p), d, G_FEATS)


def coeffs(d, p):
    cs_hs, ct, newt, w, sl = H.parts(d)
    cs = (1 - KAPPA*w)*cs_hs + KAPPA*w*sl
    NG = newt*10.0**np.clip(g_of(p, d), -3, 3)
    return cs, ct, NG


def drag(d, p, Re=None):
    cs, ct, NG = coeffs(d, p)
    R = d.Re.values if Re is None else Re
    return cs/R + ct/np.sqrt(R) + NG


def speed(d, p):
    cs, ct, NG = coeffs(d, p)
    X = d.X.values
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(80):
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return np.sqrt(lo*hi)*d.nu.values/d.D.values


_SPH = {}


def _sphere_row(d):
    """One row at exact sphere descriptors, cached."""
    if 'row' not in _SPH:
        sp = d[d.family.str.endswith(':sphere')]
        if not len(sp):                       # training half without spheres
            sp = H.load()
            sp = sp[sp.family.str.endswith(':sphere')]
        _SPH['row'] = sel.sphere_row(sp)
    return _SPH['row']


def fit(d, p0=None):
    """Refit (a, b) on the rows of `d`.

    Callers scoring against held-out rows refit inside the training half,
    so the law never sees the rows it is scored on."""
    y = np.log10(d.Cd.values)
    fam = d.family.values
    uf = np.unique(fam)

    row = _sphere_row(d)
    lo, hi = SPHERE_WINDOW

    def resid(p):
        with np.errstate(all='ignore'):
            r = np.log10(np.clip(drag(d, p), 1e-12, None)) - y
        r = np.nan_to_num(r, nan=10.0, posinf=10.0, neginf=10.0)
        # one residual per family, so campaigns with many runs per
        # family do not dominate
        out = [r[fam == f].mean() for f in uf]
        # barrier keeping delta(sphere) inside the admissible window
        with np.errstate(all='ignore'):
            ds = float(np.atleast_1d(g_of(p, row))[0])
        out.append(30.0*max(0.0, lo - ds, ds - hi))
        return np.array(out)
    return least_squares(resid, list(p0 if p0 is not None else P0),
                         max_nfev=800).x


def main():
    print('run settings: ' + ' '.join(f'{k}={v}'
          for k, v in H.effective_env().items()))
    os.makedirs(os.path.join(OUT, 'paper_tables'), exist_ok=True)
    d = H.load()
    p = fit(d)
    a, b = float(p[0]), float(p[1])

    print('PUBLISHED FORMULA (Part 1, v2)\n')
    print('  Cd = C_S/Re + C_T/sqrt(Re) + newt_HS * 10^(g)')
    print(f'\n  a     = {a:.6f}')
    print(f'  b     = {b:.6f}     (2 fitted parameters)')
    reps = pd.read_csv(os.path.join(OUT, 'cv_summary.csv'))
    reps = reps[reps.subset == 'held-out families']
    n_rep = int(reps.rep.nunique())
    n_k1 = int((reps.kappa.round(3) == 1.000).sum()) \
        if 'kappa' in reps.columns else -1
    n_folds = N_FOLDS
    print(f'  kappa = {KAPPA:.3f}        (FIXED at its theoretical '
          f'value; fitted 1.000 in {n_k1}/{n_rep} admissible reps)')
    print('  C_S, C_T, newt_HS : Holzer-Sommerfeld, nothing fitted')
    print('  slender-body limit: gated by geometry, no free parameter')
    print(f'\n  ACCURACY CLAIM (cross-validated, {n_rep} of {n_folds} '
          f'draws over families admissible,')
    print(f'  held-out shape classes never seen in training):')
    print(f'    drag  {reps.drag.mean():.2f} +/- {reps.drag.std():.2f} %')
    print(f'    speed {reps.speed.mean():.2f} +/- {reps.speed.std():.2f} %')

    # admissibility of the published formula
    grid = np.logspace(np.log10(d.Re.min()), np.log10(d.Re.max()), 200)
    mono = sel.monotone_over_grid(
        lambda R: drag(d, p, Re=np.full(len(d), R)), grid)
    sp = sel.sphere_row(d[d.family.str.endswith(':sphere')])
    ok, dev = sel.sphere_admissible(
        lambda R: drag(sp, p, Re=np.full(len(sp), R)),
        np.logspace(-1, 4, 40))
    print(f'\n  admissibility: monotone Cd*Re^2 {mono};  '
          f'sphere deviation {dev:.1%} ({"pass" if ok else "FAIL"})')

    print('\n  in-sample, for reference only (NOT the claim):')
    print(f'    {"subset":26s} {"n":>5s} {"drag":>7s} {"speed":>7s}')
    rows = []
    for lab, s in ([('all', d)]
                   + [(c_, d[d.campaign == c_])
                      for c_ in ('TRAIL', 'Kobschall', 'Tatsii')]
                   + [('spheres', d[d.family.str.endswith(':sphere')])]):
        dg = H.mape(drag(s, p), s.Cd.values)
        sp_ = H.mape(speed(s, p), s.v.values)
        rows.append(dict(subset=lab, n=len(s), drag=round(dg, 2),
                         speed=round(sp_, 2)))
        print(f'    {lab:26s} {len(s):5d} {dg:6.1f}% {sp_:6.1f}%')
    pd.DataFrame([dict(a=a, b=b, kappa=KAPPA, monotone=bool(mono),
                       sphere_dev=float(dev),
                       cv_drag=float(reps.drag.mean()),
                       cv_drag_sd=float(reps.drag.std()),
                       cv_speed=float(reps.speed.mean()),
                       cv_speed_sd=float(reps.speed.std()))]).to_csv(
        os.path.join(OUT, 'paper_tables', 'final_formula.csv'),
        index=False)
    json.dump(dict(form='Cd = C_S/Re + C_T/sqrt(Re) + newt_HS*10^(g)',
                   env=H.effective_env(),
                   g_template=G_TEMPLATE, g=g_expr(p), feats=list(G_FEATS),
                   a=a, b=b, kappa=KAPPA, monotone=bool(mono),
                   sphere_dev=float(dev),
                   cv_drag=float(reps.drag.mean()),
                   cv_drag_sd=float(reps.drag.std()),
                   cv_speed=float(reps.speed.mean()),
                   cv_speed_sd=float(reps.speed.std()),
                   in_sample=rows),
              open(os.path.join(OUT, 'final.json'), 'w'), indent=1)
    print(f'\n-> {OUT}/final.json')


if __name__ == '__main__':
    main()
