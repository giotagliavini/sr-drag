"""Held-out test of the sphericity slot of the slot search (Table S3):
the incumbent Phi against the discovered Phi^1.15.

The slot search keeps Phi by 1.1 in BIC although the discovered
log(sqrt(sphericity)) is more accurate in sample (16.5 % against 16.9 %
drag). That expression is in log10 space and maps through T_of to
10^(ln sqrt(Phi)) = Phi^(ln10/2) = Phi^1.1513, a steeper power that
costs no parameter, so it can only help in sample. Here the reported
delta is kept, its constants are refitted on each training part, only
the scaffold's sphericity input changes, and both are scored on the
held-out families of the 20 repetitions. No search, deterministic.

    python src/p1_phi_cv.py

Writes results/p1_hs/paper_tables/phi_slot_cv.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_hs as H                                           # noqa: E402
import p1_law
import selection as sel
import p1_slot as S                                         # noqa: E402

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P1_TAG isolates a rerun: reads and writes the tagged result folders
_TAG = os.environ.get('P1_TAG', '')
OUT = os.path.join(P, 'results', 'p1_hs' + _TAG, 'paper_tables')
EXPONENT = np.log(10.0)/2.0            # 1.1513, from log(sqrt(Phi))


def drag(d, p, T, Re=None):
    """Drag from eq. (18) with the scaffold's sphericity input replaced by T."""
    g = p1_law.eval_params(p, d)
    return S.assemble(d, d.crosswise_sph.values, g, 1.0, Re=Re, T=T)


def speed(d, p, T):
    cs, ct, newt, w, sl = S.parts(d, d.crosswise_sph.values, T)
    cs = (1 - w)*cs + w*sl
    NG = newt*10.0**np.clip(p1_law.eval_params(p, d), -3, 3)
    X = d.X.values
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(80):
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return np.sqrt(lo*hi)*d.nu.values/d.D.values


def fit(d, T, p0=None, per_family=False, sphere_row=None):
    """Refit the constants of delta on `d`.

    `per_family=True` gives one residual per shape family, the rule of
    the paper and of p1_final; False gives one per row. With
    `sphere_row` the fit carries the sphere-condition barrier, without
    which the Phi^1.15 variant could gain accuracy by crossing a sphere
    limit the reported law must respect. p0 defaults to the reported
    constants (p1_law's template negates the second one).
    """
    if p0 is None:
        p0 = p1_law.template3()[1]
    y = np.log10(d.Cd.values)
    fam = d.family.values
    uf = np.unique(fam)
    lo, hi = sel.sphere_window()

    def resid(p):
        with np.errstate(all='ignore'):
            r = np.log10(np.clip(drag(d, p, T), 1e-12, None)) - y
        if per_family:
            out = [r[fam == f].mean() for f in uf]
        else:
            out = list(np.nan_to_num(r, nan=10.0, posinf=10.0,
                                     neginf=10.0))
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
    return least_squares(resid, list(p0), max_nfev=800).x


PER_FAMILY = True


def main():
    d = H.load()
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG, 'folds.csv'))
    phi = d.sphericity.values
    variants = {'Phi (incumbent)': phi,
                'Phi^1.15 (discovered)': phi**EXPONENT}

    rows = []
    srow = sel.sphere_row(d[d.family.str.endswith(':sphere')])
    for rep in sorted(folds.rep.unique()):
        fr = folds[folds.rep == rep]
        tr = d[d.group.isin(set(fr[fr.split == 'train'].group))]
        te = d[d.group.isin(set(fr[fr.split == 'test'].group))]
        if len(te) < 5:
            continue
        r = {'rep': int(rep), 'n_test': len(te)}
        for nm, T in variants.items():
            Ttr = T[d.group.isin(set(fr[fr.split == 'train'].group)).values]
            Tte = T[d.group.isin(set(fr[fr.split == 'test'].group)).values]
            p = fit(tr, Ttr, per_family=PER_FAMILY,
                    sphere_row=srow)
            r[f'{nm} drag'] = H.mape(drag(te, p, Tte), te.Cd.values)
            r[f'{nm} speed'] = H.mape(speed(te, p, Tte), te.v.values)
        rows.append(r)

    t = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    t.round(3).to_csv(os.path.join(OUT, 'phi_slot_cv.csv'), index=False)

    a, b = 'Phi (incumbent)', 'Phi^1.15 (discovered)'
    print(f'held-out over {len(t)} repetitions\n')
    for q in ('drag', 'speed'):
        x, y = t[f'{a} {q}'], t[f'{b} {q}']
        dd = y - x
        print(f'  {q:5s}  incumbent {x.mean():6.2f} +- {x.std():.2f} %   '
              f'discovered {y.mean():6.2f} +- {y.std():.2f} %')
        print(f'         paired difference {dd.mean():+.3f} +- {dd.std():.3f} '
              f'points; discovered worse in {int((dd > 0).sum())} of {len(dd)}')
    print(f'\n-> {os.path.join(OUT, "phi_slot_cv.csv")}')


if __name__ == '__main__':
    main()
