#!/usr/bin/env python3
"""Score the published drag laws on each of the 20 held-out family sets,
for the baseline rows of Table 3. None is refitted, so their spread
over the draws measures only how hard each draw is.

Also scored: the C3 drag and C4 speed formulas of recipe_v1.py. They
were fitted on TRAIL and Tatsii data, so their numbers there are
in-sample; p1_tables.py keeps them out of Table 3.

Fall speed is the authors' own where they publish one, otherwise the
root of C_D(Re) Re^2 = X (eq. 2), then v = Re nu/D. All models come
from p1_models.py, shared with the figures.

Writes results/p1/reference_scores.csv, one row per model and
repetition.

    python src/p1_reference.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_models as M
import recipe_v1 as R

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P1_TAG suffixes the result folders, so a convention variant (e.g.
# TRAIL_AP=area_ratio) writes to results/p1<TAG>/ and cannot
# overwrite the main run.
_TAG = os.environ.get('P1_TAG', '')

OUT = os.path.join(P, 'results', 'p1' + _TAG)


def mape(pred, meas):
    r = np.asarray(pred, float)/np.asarray(meas, float)
    return 100*np.nanmean(np.abs(r - 1))


def invert(cd_of_re, X, lo, hi, n=4000):
    """Fall speed from a drag law: the unique root of Cd(Re)Re^2 = X."""
    grid = np.logspace(np.log10(lo), np.log10(hi), n)[:, None]
    F = cd_of_re(grid)*grid**2
    out = np.full(X.shape, np.nan)
    for j in range(len(X)):
        f = F[:, j] - X[j]
        s = np.signbit(f)
        cr = np.flatnonzero(s[:-1] != s[1:])
        if not len(cr):
            out[j] = grid[np.argmin(np.abs(f)), 0]
            continue
        k = cr[-1]
        a, b = grid[k, 0], grid[k + 1, 0]
        sa = np.signbit(f[k])
        for _ in range(60):
            m = np.sqrt(a*b)
            fm = cd_of_re(m)[j]*m*m - X[j]
            a, b = (m, b) if np.signbit(fm) == sa else (a, m)
        out[j] = np.sqrt(a*b)
    return out


def main():
    f = pd.read_csv(os.path.join(OUT, 'pooled_frame.csv'),
                    float_precision='round_trip')
    folds = pd.read_csv(os.path.join(OUT, 'folds.csv'))
    reps = sorted(folds.rep.unique())
    held = {r: set(folds[(folds.rep == r) & (folds.split == 'test')].group)
            for r in reps}
    d = f

    nu, D, X = d.nu.values, d.D.values, d.X.values
    models = {M.LONG[n]: v for n, v in
              M.predictions(d, [x for x in M.CORE + M.EXTRA
                                if x != M.NAME]).items()}

    # C3 and C4 of recipe_v1.py; in-sample on TRAIL and Tatsii
    cd_v1 = R.cd_extended(d.Re.values, d.crosswise_sph.values,
                          d.area_ratio.values, d.flatness.values,
                          d.elongation.values)
    v_v1 = M.invert(lambda r: R.cd_extended(
        r, d.crosswise_sph.values, d.area_ratio.values,
        d.flatness.values, d.elongation.values), X, nu, D)
    models['v1 C3 drag (+inversion)'] = (cd_v1, v_v1)
    Re_v1 = R.re_extended(d.Ga.values, d.cd_deq_to_exp.values,
                          D/d.d_eq.values,
                          d.sphericity.values, d.crosswise_sph.values,
                          d.area_ratio.values,
                          1.0/(d.flatness.values*d.elongation.values),
                          d.epsilon.values, d.CSF.values,
                          d.I_star_stl.values, d.elongation.values,
                          d.convex_hull_ratio.values)
    models['v1 C4 speed'] = (None, Re_v1*nu/D)

    rows = []
    for name, (cd, v) in models.items():
        for k in reps:
            m = d.group.isin(held[k]).values
            # stored unrounded: rounding per repetition and then
            # averaging would round twice
            rows.append(dict(model=name, rep=k,
                             drag=None if cd is None else float(
                                 mape(cd[m], d.Cd.values[m])),
                             speed=None if v is None else float(
                                 mape(v[m], d.v.values[m]))))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'reference_scores.csv'), index=False)
    print('held-out scores, mean +/- spread over the 20 repetitions\n')
    print(f'{"model":32s} {"drag MAPE %":>16s} {"speed MAPE %":>16s}')
    for name in models:
        s = t[t.model == name]
        def fmt(c):
            x = s[c].dropna().astype(float)
            return '-' if x.empty else f'{x.mean():6.1f} +/- {x.std():4.1f}'
        print(f'{name:32s} {fmt("drag"):>16s} {fmt("speed"):>16s}')
    print('\nspheres (the physical-limit check):')
    sp = d.family.str.endswith(':sphere').values
    for name, (cd, v) in models.items():
        a = '-' if cd is None else f'{mape(cd[sp], d.Cd.values[sp]):.1f}'
        b = '-' if v is None else f'{mape(v[sp], d.v.values[sp]):.1f}'
        print(f'  {name:32s} drag {a:>6s}   speed {b:>6s}')

    print('\nper campaign (every row, all repetitions pooled):')
    for name, (cd, v) in models.items():
        parts = []
        for c in ('TRAIL', 'Kobschall', 'Tatsii'):
            m = (d.campaign == c).values
            a = '-' if cd is None else f'{mape(cd[m], d.Cd.values[m]):.1f}'
            b = '-' if v is None else f'{mape(v[m], d.v.values[m]):.1f}'
            parts.append(f'{c} {a}/{b}')
        print(f'  {name:32s} ' + '   '.join(parts))
    print('\n(drag/speed; v1 rows are in-sample on TRAIL and Tatsii)')
    print(f'-> {OUT}/reference_scores.csv')


if __name__ == '__main__':
    main()
