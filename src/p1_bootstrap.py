#!/usr/bin/env python3
"""Family bootstrap of the two fitted constants (a, b) of eq. (18) and of
the correction factor 10^delta at CSF -> 0 and CSF -> 1 (Table S4).

The spread of the 20 search repetitions mixes search and fit
variability; this isolates the fit. The estimator in p1_final.fit has
one residual per shape family, so families, not rows, are resampled: a
particle dropped seven times gives seven near-identical rows. The 33
families are drawn with replacement and the fit is redone under the
sphere condition. Intervals are percentiles, since 10^delta has no
reason to be symmetric in (a, b).

    python src/p1_bootstrap.py [--draws 2000]

Writes results/p1_hs/paper_tables/constant_uncertainty.csv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_final as F
import p1_hs as H
import p1_law
import selection as sel

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TAG = os.environ.get('P1_TAG', '')
TB = os.path.join(P, 'results', 'p1_hs' + _TAG, 'paper_tables')
SEED = 20260924          # the seed the fold design uses


def fit_families(d, fam_draw, idx, y, p0, sphere_row=None):
    """Refit (a, b) with one residual per drawn family; a family drawn
    twice counts twice.

    With `sphere_row` the fit carries the sphere-condition barrier, as
    p1_final.fit does, and the interval then describes the published
    estimator; main() always passes it. Without it the fit is
    unconstrained, which answers a different question: how often the
    data alone would leave the sphere window.
    """
    lo, hi = sel.sphere_window()

    def resid(p):
        with np.errstate(all='ignore'):
            r = np.log10(np.clip(F.drag(d, p), 1e-12, None)) - y
        out = [r[idx[f]].mean() for f in fam_draw]
        pen = 0.0
        if sphere_row is not None:
            with np.errstate(all='ignore'):
                try:
                    ds = float(np.atleast_1d(F.g_of(p, sphere_row))[0])
                    pen = 30.0*max(0.0, lo - ds, ds - hi)
                except Exception:                        # noqa: BLE001
                    pen = 0.0
        out.append(pen)
        return np.array(out, float)
    return least_squares(resid, list(p0), max_nfev=800).x


def lim(p, csf):
    """10^delta at a given CSF, evaluated through p1_law so that it holds
    for whatever form of delta is selected."""
    return float(10.0**p1_law.eval_params(p, {'CSF': csf})[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--draws', type=int, default=2000)
    a_ = ap.parse_args()

    d = H.load()
    y = np.log10(d.Cd.values)
    fam = d.family.values
    uf = np.unique(fam)
    idx = {f: np.where(fam == f)[0] for f in uf}

    p_hat = F.fit(d)
    a0, b0 = float(p_hat[0]), float(p_hat[1])
    print(f'point estimate:  a = {a0:.6f}   b = {b0:.6f}   '
          f'({len(uf)} families, {len(d)} runs)')

    rng = np.random.default_rng(SEED)
    rows = []
    srow = sel.sphere_row(d[d.family.str.endswith(':sphere')])
    for k in range(a_.draws):
        draw = rng.choice(uf, size=len(uf), replace=True)
        try:
            p = fit_families(d, draw, idx, y, (a0, b0),
                             sphere_row=srow)
        except Exception:                                # noqa: BLE001
            continue
        a, b = float(p[0]), float(p[1])
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        rows.append((a, b, lim(p, 0.0), lim(p, 1.0),
                     float(F.g_of(p, srow)[0])))
        if (k + 1) % 500 == 0:
            print(f'  {k+1}/{a_.draws} draws')

    t = pd.DataFrame(rows, columns=['a', 'b', 'factor_plate',
                                    'factor_compact', 'delta_sphere'])
    print(f'\n{len(t)} successful refits of {a_.draws}\n')
    # Share of draws in which the sphere bound is active (the optimum sits
    # on the window edge, not inside it); the paper quotes this share.
    _lo, _hi = sel.sphere_window()
    _act = float((t.delta_sphere <= _lo + 1e-3).mean())
    print(f'  sphere window      [{_lo:+.4f}, {_hi:+.4f}]')
    print(f'  delta_sphere range [{t.delta_sphere.min():+.4f}, '
          f'{t.delta_sphere.max():+.4f}]')
    print(f'  bound ACTIVE in    {100*_act:.1f} % of the draws')
    os.makedirs(TB, exist_ok=True)
    t.to_csv(os.path.join(TB, 'bootstrap_draws_constrained.csv'),
             index=False)

    out = []
    point = dict(a=a0, b=b0, factor_plate=lim((a0, b0), 0.0),
                 factor_compact=lim((a0, b0), 1.0))
    label = {'a': 'a', 'b': 'b',
             'factor_plate':   'correction factor at CSF -> 0',
             'factor_compact': 'correction factor at CSF -> 1'}
    # delta_sphere serves only the active-bound share above; not tabulated
    for c in [c for c in t.columns if c in label]:
        lo, hi = np.percentile(t[c], [2.5, 97.5])
        out.append(dict(quantity=label[c], point=round(point[c], 6),
                        ci_lo=round(float(lo), 6),
                        ci_hi=round(float(hi), 6),
                        sd=round(float(t[c].std()), 6)))
        print(f'  {label[c]:32s} {point[c]:9.4f}   '
              f'95% CI [{lo:8.4f}, {hi:8.4f}]   sd {t[c].std():.4f}')

    os.makedirs(TB, exist_ok=True)
    pd.DataFrame(out).to_csv(
        os.path.join(TB, 'constant_uncertainty.csv'), index=False)
    print(f'\n-> {TB}/constant_uncertainty.csv')


if __name__ == '__main__':
    main()
