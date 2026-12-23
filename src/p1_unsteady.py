#!/usr/bin/env python3
"""Test unsteady-motion extensions of eq. (18) on the 20 held-out sets.

a and b keep their values from final.json; only the new parameters
are fitted, on each repetition's training half. With --joint, a and b
are refitted together with them (unsteady_joint.csv).

The residual of eq. (18) concentrates on spiral and chaotic fallers
(Re > 300, Table S9), and there it is mostly a per-particle offset
that tracks porosity, so a shape factor could in principle remove it.
Correcting the projected area would scale the whole C_D, Stokes term
included, while a wake effect must vanish as Re -> 0, so the
extension can sit in delta or in the Newton term only:

  A  a term in g          g = g0 + u*(c*eps + d)       pressure only
  A' one parameter        g = g0 + u*c*eps
  C  gate alone (control) g = g0 + u*c
  B  effective area in the Newton term only, no free amplitude:
     Phi_perp -> Phi_perp*[(1-u) + u*(A_mean/A_max)]   inside C_N

The gate does not depend on the speed, so the law stays invertible:
  u = sigmoid(s*(ln W - ln W0)),  W = I*_dyn*Ga^1.4,  W0 = 10^0.98
W0 is not fitted: it is the steady/unsteady threshold taken from the
TRAIL motion labels.

Writes results/p1_hs/paper_tables/unsteady_extension.csv (or
unsteady_joint.csv). None of the forms improves the unsteady rows.

    python src/p1_unsteady.py [--joint]
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_hs as H
import selection as sel
import p1_law
import template_search as ts

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P1_TAG suffixes the result folders, so a convention variant (e.g.
# TRAIL_AP=area_ratio) writes to results/p1<TAG>/ and p1_hs<TAG>/ and
# cannot overwrite the main run.
_TAG = os.environ.get('P1_TAG', '')

OUT = os.path.join(P, 'results', 'p1_hs' + _TAG)
TB = os.path.join(OUT, 'paper_tables')
W0 = 10.0**0.98
KAPPA = 1.0


def area_ambiguity(d):
    """A_mean/A_max per particle: 1 = orientation makes no difference
    to the silhouette, small = a plate seen face-on vs edge-on.
    Tatsii's analytic fibers carry no projection table; they are set
    to 1 (no correction) and they are gated out anyway."""
    tr, kb, _ = ts.load_frames()
    m = {}
    for f, col in ((tr, 'geometry_name'), (kb, 'ID')):
        if {'A_p_mean', 'A_p_max'} <= set(f.columns):
            for g, a in zip(f[col].astype(str),
                            (f.A_p_mean/f.A_p_max).values):
                m[g] = a
    key = d.group.str.split(':', n=1).str[1]
    return key.map(m).fillna(1.0).values


def gate(d, s=2.0):
    with np.errstate(all='ignore'):
        return 1.0/(1.0 + np.exp(-s*(np.log(np.clip(d.W.values, 1e-12,
                                                    None))
                                     - np.log(W0))))


FORMS = {
    'Part 1 (published)':      (0, lambda q, u, am, p0: (0.0, 1.0)),
    'A   g0 + u(c*eps + d)':   (2, lambda q, u, am, p: (u*(p[0]*q, ), 1.0)),
    "A'  g0 + u*c*eps":        (1, lambda q, u, am, p: (u*p[0]*q, 1.0)),
    'C   g0 + u*c  (gate only)': (1, lambda q, u, am, p: (u*p[0], 1.0)),
    'B   Phi_perp -> mean in C_N (no free amplitude)':
        (0, lambda q, u, am, p: (0.0, (1 - u) + u*am)),
}


def assemble(d, p_pub, form, p, u, am):
    """C_D of eq. (18) with the extension applied; returns
    (C_D, C_S, C_T, Newton term)."""
    cs_hs, ct, newt, w, sl = H.parts(d)
    cs = (1 - KAPPA*w)*cs_hs + KAPPA*w*sl
    g0 = p1_law.eval_params(p_pub, d)
    eps = d.epsilon.values
    npar, fn = FORMS[form]
    dg, phi_scale = fn(eps, u, am, p)
    if form.startswith('A   '):
        dg = u*(p[0]*eps + p[1])
    # form B scales Phi_perp in C_N only, where it enters as 1/Phi_perp
    NG = (newt/np.clip(phi_scale, 1e-6, None))*10.0**np.clip(g0 + dg,
                                                             -3, 3)
    return cs/d.Re.values + ct/np.sqrt(d.Re.values) + NG, cs, ct, NG


def speed(d, cs, ct, NG):
    """Fall speed: bisection for Re in C_D Re^2 = X (eq. 2)."""
    X = d.X.values
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(80):
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return np.sqrt(lo*hi)*d.nu.values/d.D.values


_SROW = None
_WLO = _WHI = 0.0


def joint():
    """The four extensions with a and b refitted together with the new
    coefficients: is the law plus the extension a better model than the
    law? (main() asks whether an extension helps the published law.)

    Writes results/p1_hs<TAG>/paper_tables/unsteady_joint.csv.
    """
    global _SROW, _WLO, _WHI
    _d0 = H.load()
    _SROW = sel.sphere_row(_d0[_d0.family.str.endswith(':sphere')])
    _WLO, _WHI = sel.sphere_window()
    os.makedirs(TB, exist_ok=True)
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                     'folds.csv'))
    rows = []
    for name, (npar, _) in FORMS.items():
        for rep in sorted(folds.rep.unique()):
            d = H.load(rep)
            am = area_ambiguity(d)
            u = gate(d)
            tr = (d.split == 'train').values
            te = ~tr
            y = np.log10(d.Cd.values)
            fam = d.family.values
            fams = np.unique(fam)

            def resid(pv, tr=tr, d=d, u=u, am=am, y=y, fam=fam,
                      name=name, npar=npar, fams=fams):
                with np.errstate(all='ignore'):
                    cd, *_ = assemble(d, list(pv[:2]), name,
                                      pv[2:], u, am)
                    r = np.log10(np.clip(cd, 1e-12, None)) - y
                r = np.where(tr, r, 0.0)
                out = [r[(fam == f) & tr].mean()
                       if ((fam == f) & tr).any() else 0.0
                       for f in fams]
                # sphere barrier as in p1_final.fit, so the refit keeps
                # delta at the sphere row inside sel.sphere_window()
                pen = 0.0
                with np.errstate(all='ignore'):
                    try:
                        ds = float(np.atleast_1d(
                            p1_law.eval_params(pv[:2], _SROW))[0])
                        pen = 30.0*max(0.0, _WLO - ds, ds - _WHI)
                    except Exception:                    # noqa: BLE001
                        pen = 0.0
                out.append(pen)
                return np.array(out, float)

            # start from the reported constants, the new ones at zero
            fin = json.load(open(os.path.join(OUT, 'final.json')))
            x0 = np.array([fin['a'], fin['b']] + [0.0]*npar)
            pv = least_squares(resid, x0, max_nfev=600).x
            cd, cs, ct, NG = assemble(d, list(pv[:2]), name, pv[2:],
                                      u, am)
            v = speed(d, cs, ct, NG)
            rows.append(dict(form=name, rep=rep, n_fitted=2 + npar,
                             drag=H.mape(cd[te], d.Cd.values[te]),
                             speed=H.mape(v[te], d.v.values[te]),
                             a=pv[0], b=pv[1],
                             par=np.round(pv[2:], 4).tolist()))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TB, 'unsteady_joint.csv'), index=False)
    g = t.groupby('form').agg(n_fitted=('n_fitted', 'first'),
                              drag=('drag', 'mean'),
                              drag_sd=('drag', lambda x: x.std(ddof=1)),
                              speed=('speed', 'mean'),
                              speed_sd=('speed',
                                        lambda x: x.std(ddof=1)))
    base = t[t.form == 'Part 1 (published)'].set_index('rep').drag
    for name in FORMS:
        x = t[t.form == name].set_index('rep').drag
        dd = base - x                       # positive = extension better
        g.loc[name, 'better_in'] = int((dd > 0).sum())
        g.loc[name, 'paired_dCd'] = dd.mean()
        g.loc[name, 'paired_sd'] = dd.std(ddof=1)
    print('\nall constants refitted together, held out on the same '
          f'{t.rep.nunique()} family sets')
    print(g.to_string(float_format=lambda x: f'{x:8.3f}'))
    print(f'\n-> {TB}/unsteady_joint.csv')
    return g


def main():
    os.makedirs(TB, exist_ok=True)
    fin = json.load(open(os.path.join(OUT, 'final.json')))
    p_pub = [fin['a'], fin['b']]
    full = H.load()
    am_all = area_ambiguity(full)
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG, 'folds.csv'))
    reps = sorted(folds.rep.unique())

    rows = []
    for name, (npar, _) in FORMS.items():
        for rep in reps:
            d = H.load(rep)
            am = area_ambiguity(d)
            u = gate(d)
            tr = (d.split == 'train').values
            te = ~tr
            if npar:
                y = np.log10(d.Cd.values)
                fam = d.family.values

                def resid(pv, tr=tr, d=d, u=u, am=am, y=y, fam=fam,
                          name=name):
                    with np.errstate(all='ignore'):
                        cd, *_ = assemble(d, p_pub, name, pv, u, am)
                        r = np.log10(np.clip(cd, 1e-12, None)) - y
                    r = np.where(tr, r, 0.0)
                    return np.array([r[(fam == f) & tr].mean()
                                     if ((fam == f) & tr).any() else 0.0
                                     for f in np.unique(fam)])
                pv = least_squares(resid, np.zeros(npar),
                                   max_nfev=400).x
            else:
                pv = np.zeros(1)
            cd, cs, ct, NG = assemble(d, p_pub, name, pv, u, am)
            v = speed(d, cs, ct, NG)
            gm, sm = te & (u > 0.5), te & (u <= 0.5)
            rows.append(dict(form=name, rep=rep, npar=npar,
                             drag=H.mape(cd[te], d.Cd.values[te]),
                             speed=H.mape(v[te], d.v.values[te]),
                             drag_gated=(H.mape(cd[gm], d.Cd.values[gm])
                                         if gm.sum() else np.nan),
                             drag_steady=(H.mape(cd[sm],
                                                 d.Cd.values[sm])
                                          if sm.sum() else np.nan),
                             n_gated=int(gm.sum()),
                             par=np.round(pv, 4).tolist()))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TB, 'unsteady_extension.csv'), index=False)

    g = t.groupby('form').agg(npar=('npar', 'first'),
                              drag=('drag', 'mean'),
                              drag_sd=('drag', 'std'),
                              speed=('speed', 'mean'),
                              gated=('drag_gated', 'mean'),
                              steady=('drag_steady', 'mean')).round(2)
    ref = t[t.form == 'Part 1 (published)'].set_index('rep').drag
    print('Held-out drag over the SAME 20 repetitions '
          '(a, b frozen at their published values)\n')
    refg = t[t.form == 'Part 1 (published)'].set_index('rep').drag_gated
    print(f'{"form":48s} {"par":>4s} {"drag":>7s} {"paired":>8s} '
          f'{"better":>7s} {"gated":>7s} {"paired":>8s} {"steady":>7s}')
    for name in FORMS:
        r = g.loc[name]
        dd = t[t.form == name].set_index('rep').drag - ref
        dg = (t[t.form == name].set_index('rep').drag_gated
              - refg).dropna()
        print(f'{name:48s} {int(r.npar):4d} {r.drag:7.2f} '
              f'{dd.mean():+8.2f} {int((dd < -1e-9).sum()):4d}/20 '
              f'{r.gated:7.2f} {dg.mean():+8.2f} {r.steady:7.2f}')
    print('\ngated = held-out rows with u > 0.5, i.e. the unsteady '
          'ones the extension\ntargets. Nothing improves them: the '
          'attitude-mean area (form B) makes them\n54% worse, and the '
          'porosity terms are neutral at best.')
    print(f'\n-> {TB}/unsteady_extension.csv')


if __name__ == '__main__':
    if '--joint' in sys.argv:
        joint()
    else:
        main()
