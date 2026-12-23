#!/usr/bin/env python3
"""Part 2 search on 2D-native inputs: the Part 1 scaffold with every
input replaced by its silhouette counterpart (p3_frame.py), and the
Newton correction g searched again (2D scaffold, eq. (16)).

  Cd_obs = (8/sqrt(Phi_perp_2) + 16/sqrt(Phi_2))/Re_dA
           + 3/(sqrt(Re_dA) Phi_2^0.75)
           + 0.42*10^(0.4(-log10 Phi_2)^0.2)/Phi_perp_2 * 10^g(2D features)

  Re_dA      = Re_obs * d_A/D_ref
  Phi_2      = pi d_A/perim        (sphericity)
  Phi_perp_2 = d_A/D_max           (crosswise sphericity, = sqrt(Ar2))

The area conversion factor is exactly 1, since reference area and d_A
come from the same silhouette. The H-S Newton exponents were calibrated
on 3D sphericity; any mismatch on Phi_2 depends on shape alone, so g
can absorb it. The slender gate and the admissibility tests are Part
1's, with the sphere limit evaluated at a disc silhouette (Phi_2 =
Phi_perp_2 = 1; the Tatsii spheres reach 0.995 and 0.999).

    python src_2D/p3_slots.py [--rep K|all] [--iterations N] [--tier2]

Writes results_2D_armB/<tag>/.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(HERE)

# P1_TAG isolates a rerun: reads and writes the tagged result folders
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, HERE)
import p1_hs as H
import selection as sel
import symbolic_regression as sr
from p3_frame import VOCAB, VOCAB_TIER2, OUT


def gate2(d):
    """Slender gate w of eq. (12) on silhouette descriptors.

    The literal transcription (flat2*elong2 and eps2) cannot tell a
    face-on plate from a fibre, since a horizontal camera sees both as a
    long thin strip; it gates 44 particles where the 3D gate gates 20,
    the extra ones all TRAIL plates. A plate shows an edge from every
    azimuth, a fibre a strip from one view and a stub from another, so a
    factor on the across-camera spread D_spread restores the 3D gate:
    20 of 20 fibres, no false positives. The threshold 1.3 lies on a
    broad plateau. D_spread is the only tier-2 quantity used, and only
    here, never in the search vocabulary.
    """
    p = 1.0/np.clip(d['flat2'].values*d['elong2'].values, 1e-4, None)
    return (1.0/(1.0 + np.exp(-3.0*(np.log(p) - np.log(10.0))))
            / (1.0 + np.exp(-60.0*(d['eps2'].values - 0.85)))
            / (1.0 + np.exp(-6.0*(np.log(np.clip(d['D_spread'].values,
                                                 1e-6, None))
                                  - np.log(1.3)))))


def parts(d):
    """The 2D-native H-S coefficients; the area conversion is exactly 1."""
    Dq = d['D_obs'].values/d['d_A_phys'].values      # D_ref/d_A
    phi = d['phi2'].values
    perp = d['perp2'].values
    cs_hs = Dq*(8/np.sqrt(perp) + 16/np.sqrt(phi))
    ct = np.sqrt(Dq)*3.0/phi**0.75
    newt = 0.42*10**(0.4*(-np.log10(phi))**0.2)/perp
    w = gate2(d)
    # slender-body limit of eq. (10), with the 2D area ratio
    p_ = 1.0/np.clip(d['flat2'].values*d['elong2'].values, 1e-4, None)
    cs_sl = 32.0/(np.clip(d['Ar2'].values, 1e-4, None)
                  * (np.log(2.0*p_) + 0.146))
    with np.errstate(all='ignore'):
        sl = np.where(w > 1e-6, cs_sl, cs_hs)
    return cs_hs, ct, newt, w, sl


def assemble(d, g, kappa, Re=None):
    cs_hs, ct, newt, w, sl = parts(d)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    R = d['Re_obs'].values if Re is None else Re
    return cs/R + ct/np.sqrt(R) + newt*10.0**np.clip(g, -3, 3)


def cd_of(d, expr, kappa, feats, Re=None):
    return assemble(d, H.on(expr, d, feats), kappa, Re=Re)


def speed(d, expr, kappa, feats):
    cs_hs, ct, newt, w, sl = parts(d)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    NG = newt*10.0**np.clip(H.on(expr, d, feats), -3, 3)
    X = d['X_obs'].values
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(80):
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return np.sqrt(lo*hi)*d['nu'].values/d['D_obs'].values


def newton_target(d, kappa):
    cs_hs, ct, newt, w, sl = parts(d)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    R = d['Re_obs'].values
    base = cs/R + ct/np.sqrt(R)
    with np.errstate(all='ignore'):
        t = (d['Cd_obs'].values - base)/newt
    share = newt/(base + newt)
    return t, np.isfinite(t) & (t > 0.05) & (share > 0.3)


def candidates(train, d, front, feats):
    fib = train[gate2(train) > 0.5]
    ks = np.linspace(0.0, 1.0, 101)
    grid = np.logspace(np.log10(train.Re_obs.min()),
                       np.log10(train.Re_obs.max()), 60)
    sre = np.logspace(-1, 4, 40)
    # The sphere row must come from the full frame: all 10 sphere runs
    # sit at Re 2.3-8.8, so the Re > 10 cut removes every one of them.
    sphere = d[d.family.str.endswith(':sphere')]
    if not len(sphere):
        raise ValueError('no sphere row available for the admissibility '
                         'test - pass the FULL frame, not the Re-cut one')
    sph = sel.sphere_row(sphere, two_d=True)
    gv = train.group.values
    units = train.group.unique()
    rows, rej = [], dict(nonfinite=0, monotone=0, sphere=0)
    seen = set()
    for _, r in front.iterrows():
        e = str(r['equation'])
        if e in seen:
            continue
        seen.add(e)
        try:
            if len(fib):
                err = [H.mape(cd_of(fib, e, k, feats), fib.Cd_obs.values)
                       for k in ks]
                kap = float(ks[int(np.argmin(err))])
            else:
                kap = 1.0
            cd = cd_of(train, e, kap, feats)
            if not np.all(np.isfinite(cd)) or np.any(cd <= 0):
                rej['nonfinite'] += 1
                continue
            if not sel.monotone_over_grid(
                    lambda R: cd_of(train, e, kap, feats, Re=R), grid):
                rej['monotone'] += 1
                continue
            ok, dev = sel.sphere_admissible(
                lambda R: cd_of(sph, e, kap, feats, Re=R), sre,
                tol=sel.SPHERE_TOL)
            if not ok:
                rej['sphere'] += 1
                continue
            res = (np.log10(cd) - np.log10(train.Cd_obs.values))**2
            rows.append(dict(
                mse=float(np.mean([res[gv == u].mean() for u in units])),
                k=float(r['complexity']), g=e, kappa=kap,
                sphere_dev=round(float(dev), 3)))
        except Exception:                                # noqa: BLE001
            rej['nonfinite'] += 1
    return pd.DataFrame(rows), rej


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rep', default='all')
    ap.add_argument('--iterations', type=int, default=1800)
    ap.add_argument('--tier2', action='store_true',
                    help='add the across-camera spreads to the vocabulary')
    ap.add_argument('--re-min', type=float, default=10.0)
    ap.add_argument('--sphere-tol', type=float, default=0.30)
    ap.add_argument('--no-seed', action='store_true')
    a = ap.parse_args()
    feats = VOCAB + (VOCAB_TIER2 if a.tier2 else [])
    sel.SPHERE_TOL = a.sphere_tol
    # d_all keeps EVERY row: the sphere admissibility row must survive
    # the Re cut, and all 10 sphere runs sit at Re 2.3-8.8.
    d_all = pd.read_csv(os.path.join(OUT, 'p3_frame.csv'))
    d = d_all[d_all.Re_obs > a.re_min].reset_index(drop=True)
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG, 'folds.csv'))
    allrep = a.rep == 'all'
    tag = 'all' if allrep else f'rep{int(a.rep)}'
    # the vocabulary is part of the tag, so a --tier2 run does not hit
    # the cached tier-1 front
    tag = f'{tag}_re{a.re_min:g}_tol{a.sphere_tol:g}' + ('_t2' if a.tier2 else '')
    if allrep:
        train = d
    else:
        fr = folds[folds.rep == int(a.rep)]
        d = d.assign(split=np.where(
            d.group.isin(set(fr[fr.split == 'test'].group)), 'test', 'train'))
        train = d[d.split == 'train']
    o = os.path.join(OUT, tag)
    os.makedirs(o, exist_ok=True)
    print(f'[{tag}] train {len(train)} runs / {train.group.nunique()} '
          f'particles / {train.family.nunique()} families')
    print(f'       vocabulary ({len(feats)}): {feats}')

    t_, m = newton_target(train, 1.0)
    # n counts the sample the residual is averaged over: every
    # training particle, not only the Newton-fit mask.
    n_units = int(train.group.nunique())
    print(f'       Newton fit on {int(m.sum())} rows / {n_units} particles')

    f = os.path.join(o, 'front.csv')
    key = f + '.feats'
    if os.path.exists(f):
        was = open(key).read().split() if os.path.exists(key) else None
        if was != list(feats):
            sys.exit(f'{f} was searched under {was}, not {feats}')
        front = pd.read_csv(f)
    else:
        mdl = sr.make_pysr_model(niterations=a.iterations, populations=48,
                                 maxsize=20, parsimony=0.01,
                                 timeout_in_seconds=3600)
        mdl.fit(train.loc[m, feats].values,
                np.log10(np.clip(t_[m], 1e-12, None)), variable_names=feats)
        mdl.equations_.to_csv(f, index=False)
        open(key, 'w').write(' '.join(feats))
        front = mdl.equations_

    if not a.no_seed:
        front = pd.concat([front, seed_forms(train, feats)],
                          ignore_index=True)
    cands, rej = candidates(train, d_all, front, feats)
    if not len(cands):
        sys.exit(f'[{tag}] no admissible candidate; rejected {rej}')
    cands['bic'] = [sel.bic(mse, k, n_units)
                    for mse, k in zip(cands.mse, cands.k)]
    cands = cands.sort_values('bic').reset_index(drop=True)
    cands.to_csv(os.path.join(o, 'candidates.csv'), index=False)
    b = cands.iloc[0]
    print(f'       rejected {rej}')
    print(f'\n  SELECTED  g = {b.g}')
    print(f'            k={b.k:.0f}  kappa={b.kappa:.3f}  '
          f'sphere dev {b.sphere_dev:.3f}')

    rows = []
    subs = [('training', train)]
    if not allrep:
        te = d[d.split == 'test']
        subs.append(('held-out families', te))
    subs.append(('all runs', d))
    subs.append(('spheres', d[d.family.str.endswith(':sphere')]))
    for lab, sdf in subs:
        if not len(sdf):
            continue
        cd = cd_of(sdf, b.g, b.kappa, feats)
        v = speed(sdf, b.g, b.kappa, feats)
        rows.append(dict(rep=(-1 if allrep else int(a.rep)), subset=lab,
                         n=len(sdf),
                         drag=round(H.mape(cd, sdf.Cd_obs.values), 2),
                         speed=round(H.mape(v, sdf.v.values), 2),
                         complexity=b.k, kappa=b.kappa, g=b.g))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(o, 'scores.csv'), index=False)
    print()
    print(t[['subset', 'n', 'drag', 'speed']].to_string(index=False))
    cd0 = assemble(d, np.zeros(len(d)), 1.0)
    print(f'\n  null (g=0, pure 2D H-S): drag '
          f'{H.mape(cd0, d.Cd_obs.values):.2f} %')
    print(f'  previous Part 2 law     : drag 51.13 %, speed 22.98 %')



def seed_forms(train, feats, kappa=1.0):
    """Candidates a**x + b, one per feature, with (a, b) fitted by least
    squares on the Newton target, added to the PySR front.

    The search tends to return linear forms such as c - flat2, fitted at
    flat2 ~ 0.1-0.3, which at a disc silhouette (flat2 = 1) shrink the
    Newton term five-fold and fail the sphere test; a**x + b flattens
    there. BIC still chooses; seeding only keeps the form in the pool.
    """
    from scipy.optimize import least_squares
    t_, m = newton_target(train, kappa)
    y = np.log10(np.clip(t_[m], 1e-12, None))
    rows = []
    for c in feats:
        x = train[c].values[m]

        def resid(p, x=x):
            return np.abs(p[0])**x + p[1] - y
        try:
            p = least_squares(resid, [0.7, -0.8], max_nfev=600).x
            rows.append(dict(complexity=5.0,
                             equation=f'{abs(p[0]):.9g} ** {c} + ({p[1]:.9g})',
                             loss=float(np.mean(resid(p)**2))))
        except Exception:                                # noqa: BLE001
            continue
    return pd.DataFrame(rows)


if __name__ == '__main__':
    main()
