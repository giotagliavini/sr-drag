#!/usr/bin/env python3
"""Part 1 search for the shape correction of eq. (18), one repetition of
the family hold-out at a time, and its cross-validated summary (Fig. 4,
Table 3).

    python src/p1_hs.py --rep K          K = 0..19, one hold-out fold
    python src/p1_hs.py --rep all        the published formula
    python src/p1_hs.py --summary

The default, 1800 iterations, is the budget of the paper's searches.

Scaffold: Holzer-Sommerfeld, eq. (9), with C_S and C_T unfitted and
only the pressure term corrected by 10^g(shape), eq. (18). A filament's
drag is mostly viscous, so the slender-body limit enters C_S as a blend,
eq. (10), C_S -> (1 - kappa w) C_S_HS + kappa w C_S_slender, with w the
slenderness gate of eq. (12) (0 for compact particles, near 1 for
fibres) and kappa one constant per fold. Every fold thus has the exact
Stokes limit, a constant Newton plateau and a monotone Cd Re^2, so the
folds test the shape function alone.

Writes results/p1_hs<P1_TAG>/ (results/p1_hs_v5/ under run_all.sh).
"""
import argparse
import glob
import json
import os
import re as _re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selection as sel
import p1_refit as refit_mod
import symbolic_regression as sr
import template_search as ts
from remediation_fits import cs_theory_v2

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P1_TAG suffixes the result folders, so a convention variant (e.g.
# TRAIL_AP=area_ratio) writes to results/p1<TAG>/ and cannot overwrite
# the baseline run.
_TAG = os.environ.get('P1_TAG', '')

OUT = os.path.join(P, 'results', 'p1_hs' + _TAG)
SRC = os.path.join(P, 'results', 'p1' + _TAG)

FULL = ['epsilon', 'CSF', 'crosswise_sph', 'area_ratio',
        'convex_hull_ratio', 'I_ratio_ac', 'flatness', 'elongation',
        'I_star_stl', 'I_star_dyn', 'W']
# the pressure branch is set by the projected shape and the fall
# regime; this is the physically motivated subset, used if the full
# vocabulary leaves the folds disagreeing
PHYS = ['epsilon', 'CSF', 'crosswise_sph', 'area_ratio', 'W']
# Descriptors with a silhouette counterpart (p1_law.SWAP). A correction
# built from these carries over to camera data unchanged (Part 2); the
# other five in FULL cannot be computed from a silhouette.
PROJ = ['epsilon', 'CSF', 'crosswise_sph', 'area_ratio', 'flatness',
        'elongation']



def evx(expr, env):
    e = dict(env, sqrt=np.sqrt, log=np.log, exp=np.exp,
             inv=lambda x: 1.0/x, square=np.square,
             cube=lambda x: x**3)
    with np.errstate(all='ignore'):
        return eval(_re.sub(r'\^', '**', str(expr)),
                    {'__builtins__': {}}, e)


def on(expr, d, feats):
    env = {c: np.asarray(d[c], float) for c in feats}
    return np.asarray(evx(expr, env), float)*np.ones(len(d))


def mape(p_, m_):
    return 100*np.nanmean(np.abs(np.asarray(p_, float)
                                 / np.asarray(m_, float) - 1))


def gate(d):
    p = 1.0/np.clip(d['flatness']*d['elongation'], 1e-4, None)
    return np.asarray(
        1.0/(1.0 + np.exp(-3.0*(np.log(p) - np.log(10.0))))
        / (1.0 + np.exp(-60.0*(np.asarray(d['epsilon'], float) - 0.85))),
        float)


def parts(d):
    """H-S coefficients, all velocity-free."""
    Dq = d['D'].values/d['d_eq'].values
    conv = d['cd_deq_to_exp'].values
    cs_hs = conv*Dq*(8/np.sqrt(d['crosswise_sph'].values)
                     + 16/np.sqrt(d['sphericity'].values))
    ct = conv*np.sqrt(Dq)*3.0/d['sphericity'].values**0.75
    newt = (0.42*10**(0.4*(-np.log10(d['sphericity'].values))**0.2)
            / d['crosswise_sph'].values)*conv
    w = gate(d)
    blend = np.asarray(cs_theory_v2(d), float)
    with np.errstate(all='ignore'):
        sl = np.where(w > 1e-6,
                      cs_hs + (blend - cs_hs)/np.clip(w, 1e-6, None),
                      cs_hs)
    return cs_hs, ct, newt, w, sl


def cd_of(d, expr, kappa, feats, Re=None):
    cs_hs, ct, newt, w, sl = parts(d)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    R = d['Re'].values if Re is None else Re
    return (cs/R + ct/np.sqrt(R)
            + newt*10.0**np.clip(on(expr, d, feats), -3, 3))


def speed(d, expr, kappa, feats):
    cs_hs, ct, newt, w, sl = parts(d)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    NG = newt*10.0**np.clip(on(expr, d, feats), -3, 3)
    X = d['X'].values
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(80):                       # vectorised bisection
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return np.sqrt(lo*hi)*d['nu'].values/d['D'].values


def effective_env():
    """Environment settings the results depend on, as in effect for this
    run, recorded in log and results headers. The defaults are the
    paper's. P1_EQUAL_TREATMENT selects whether every front candidate
    gets the winner's constrained refit before it is judged."""
    return dict(P1_TARGET=os.environ.get('P1_TARGET', 'blended'),
                P1_SPHERE_NEWTON=os.environ.get('P1_SPHERE_NEWTON', '1'),
                P1_EQUAL_TREATMENT=os.environ.get(
                    'P1_EQUAL_TREATMENT', '1'),
                P1_TAG=os.environ.get('P1_TAG', ''))


def load(rep=None):
    """Pooled frame with a `split` column for this repetition."""
    f = pd.read_csv(os.path.join(SRC, 'pooled_frame.csv'),
                    float_precision='round_trip')
    if rep is None:
        f['split'] = 'train'
        return f
    fo = pd.read_csv(os.path.join(SRC, 'folds.csv'))
    fo = fo[fo.rep == rep][['group', 'split']]
    return f.merge(fo, on='group')


def candidates(train, d, front, feats):
    """Front rows that pass admissibility, each with its kappa and the
    per-particle MSE that BIC uses. p1_features.py calls this too, so it
    audits the code the selection ran.

    Returns (candidates DataFrame, rejection counts, sphere deviations).
    """
    # kappa: fitted on whatever fibers this fold trains on
    fib = train[gate(train) > 0.5]
    ks = np.linspace(0.0, 1.0, 101)

    grid = np.logspace(np.log10(train.Re.min()),
                       np.log10(train.Re.max()), 60)
    sre = np.logspace(-1, 4, 40)
    # The sphere check evaluates the formula at sphere descriptor values
    # and uses no sphere measurement, so it is admissibility, not
    # training. Taken from the full frame, it exists in folds where
    # spheres are held out.
    sphere_row = sel.sphere_row(
        d[d.family.str.endswith(':sphere')])
    cands = []
    rej = dict(nonfinite=0, monotone=0, sphere=0)
    devs = []
    window = sel.sphere_window(sre)
    for _, r in front.iterrows():
        e = str(r['equation'])
        try:
            if len(fib):
                err = [mape(cd_of(fib, e, k, feats), fib.Cd.values)
                       for k in ks]
                kap = float(ks[int(np.argmin(err))])
            else:
                kap = 1.0
            # p1_final refits the winner's constants under the sphere
            # condition; give every candidate that refit before judging
            # it, or screening rejects structures for a defect of their
            # constants that the winner gets repaired.
            if refit_mod.enabled():
                e = refit_mod.refit(
                    e, train, window,
                    cd_of=lambda q, _k=kap: cd_of(train, q, _k, feats),
                    g_at_sphere=lambda q: on(q, sphere_row, feats))
            cd = cd_of(train, e, kap, feats)
            if not np.all(np.isfinite(cd)) or np.any(cd <= 0):
                rej['nonfinite'] += 1
                continue
            if not sel.monotone_over_grid(
                    lambda R: cd_of(train, e, kap, feats, Re=R), grid):
                rej['monotone'] += 1
                continue
            ok, dev = sel.sphere_admissible(
                lambda R: cd_of(sphere_row, e, kap, feats, Re=R), sre,
                tol=sel.SPHERE_TOL)
            devs.append(dev)
            if not ok:
                rej['sphere'] += 1
                continue
            # residual aggregated to the likelihood unit, one mean
            # per training particle, which is the sample n counts
            res = (np.log10(cd) - np.log10(train.Cd.values))**2
            gv = train.group.values
            cands.append(dict(
                mse=float(np.mean([res[gv == g_].mean()
                                   for g_ in train.group.unique()])),
                k=float(r['complexity']), g=e, kappa=kap,
                g_searched=str(r['equation']),
                sphere_dev=round(float(dev), 3)))
        except Exception:
            pass
    return pd.DataFrame(cands), rej, devs


def main():
    # the log header carries the run settings
    print('run settings: ' + ' '.join(f'{k}={v}'
          for k, v in effective_env().items()))
    ap = argparse.ArgumentParser()
    ap.add_argument('--rep', default=None)
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--phys', action='store_true',
                    help='use the reduced physical vocabulary')
    ap.add_argument('--proj', action='store_true',
                    help='restrict the search to descriptors with a '
                         'silhouette counterpart, so the law stays '
                         'deployable on 2D data')
    ap.add_argument('--iterations', type=int, default=1800)
    a = ap.parse_args()
    feats = PROJ if a.proj else (PHYS if a.phys else FULL)
    os.makedirs(OUT, exist_ok=True)

    if a.summary:
        rows = [pd.read_csv(p) for p in
                sorted(glob.glob(os.path.join(OUT, 'rep*',
                                              'scores.csv')))]
        if not rows:
            sys.exit('no folds yet')
        t = pd.concat(rows, ignore_index=True)
        t.to_csv(os.path.join(OUT, 'cv_summary.csv'), index=False)
        h = t[t.subset == 'held-out families']
        print(f'CROSS-VALIDATED ({h.rep.nunique()} repetitions, '
              f'held-out FAMILIES)')
        print(f'  drag  {h.drag.mean():5.2f} +/- {h.drag.std():.2f} %')
        print(f'  speed {h.speed.mean():5.2f} +/- {h.speed.std():.2f} %')
        print('\nper fold:')
        print(h[['rep', 'drag', 'speed', 'complexity',
                 'kappa']].to_string(index=False))
        print('\nSTRUCTURAL AGREEMENT - the five searched corrections:')
        u = t.drop_duplicates('g')[['g', 'complexity']]
        print(f'  {len(u)} distinct structures over '
              f'{t.rep.nunique()} repetitions:')
        for _, r in u.iterrows():
            n = int((t.drop_duplicates('rep').g == r.g).sum())
            print(f'    x{n}  k={r.complexity:.0f}  {r.g}')
        return

    allrep = a.rep == 'all'
    d = load(None if allrep else int(a.rep))
    tag = 'all' if allrep else f'rep{int(a.rep)}'
    train = d if allrep else d[d.split == 'train']
    o = os.path.join(OUT, tag)
    os.makedirs(o, exist_ok=True)

    cs_hs, ct, newt, w, sl = parts(train)
    # Search target, eq. (13). With P1_TARGET=blended (the paper's, and
    # the default) it is formed on the kappa = 1 blend of eq. (10), not
    # on the H-S viscous term alone, which is up to 2.4x too small on
    # fibres. The share and the mask use the same base.
    _tgt = os.environ.get('P1_TARGET', 'blended')
    if _tgt != 'blended':
        print(f'WARNING: P1_TARGET={_tgt}; the paper uses '
              f'P1_TARGET=blended')
    if _tgt == 'blended':
        cs_t = (1.0 - w)*cs_hs + w*sl          # kappa = 1
    else:
        cs_t = cs_hs
    base = cs_t/train.Re.values + ct/np.sqrt(train.Re.values)
    t_ = (train.Cd.values - base)/newt
    share = newt/(base + newt)
    mask = (t_ > 0.05) & (share > 0.3)
    # Two units. The resampling unit is the family: particles of one
    # family are near duplicates (median descriptor distance 0.3-0.6
    # against 3.48 for a random pair), so folds split on families. The
    # likelihood unit of the BIC, eq. (15), is the particle: each is a
    # distinct point in descriptor space, while the runs of one particle
    # are replicates for g, which never sees Re. Counting families
    # (n = 25) drives BIC to a constant g.
    # n counts every training particle, the same sample candidates()
    # averages the residual over, not only those in the Newton-fit mask.
    n_units = int(train.group.nunique())
    print(f'[{tag}] train {len(train)} runs / '
          f'{n_units} particles; Newton fit on '
          f'{int(mask.sum())} rows / '
          f'{int(train.loc[mask, "group"].nunique())} particles')

    f = os.path.join(o, 'front.csv')
    # the cache is keyed on the fold only; record the vocabulary so a
    # --phys run cannot reuse a FULL front
    fkey = os.path.join(o, 'front_feats.txt')
    if os.path.exists(f) and os.path.exists(fkey):
        was = open(fkey).read().split()
        if was != list(feats):
            raise SystemExit(
                f'[{tag}] cached front.csv was built on {was}, but this '
                f'run asks for {list(feats)}. Delete {o} to re-search.')
    if not os.path.exists(f):
        m = sr.make_pysr_model(niterations=a.iterations, populations=48,
                               maxsize=20, parsimony=0.01,
                               timeout_in_seconds=3600)
        m.fit(train.loc[mask, feats].values, np.log10(t_[mask]),
              variable_names=feats)
        m.equations_.to_csv(f, index=False)
    if not os.path.exists(fkey):
        open(fkey, 'w').write(' '.join(feats))

    c, rej, devs = candidates(train, d, pd.read_csv(f), feats)
    dv = np.array([x for x in devs if np.isfinite(x)])
    print(f'  rejected: {rej}; sphere deviation over the front: '
          + (f'min {dv.min():.2f} median {np.median(dv):.2f}'
             if dv.size else 'n/a'))
    if c.empty:
        sys.exit(f'[{tag}] no admissible candidate')
    c['BIC'] = sel.bic(c.mse, c.k, n_units)
    b = c.loc[c.BIC.idxmin()]
    print(f'  {len(c)} admissible, BIC n={n_units} particles -> '
          f'complexity {b.k:.0f}, kappa {b.kappa:.3f}, '
          f'sphere dev {b.sphere_dev:.1%}')
    print(f'  g = {b.g}')

    rows = []
    sets = [('training', train)]
    if not allrep:
        te = d[d.split == 'test']
        sets.append(('held-out families', te))
        for c_ in ('TRAIL', 'Kobschall', 'Tatsii'):
            s = te[te.campaign == c_]
            if len(s):
                sets.append((f'held-out {c_}', s))
    sp = d[d.family.str.endswith(':sphere')]
    if len(sp):
        sets.append(('spheres (all)', sp))
    for lab, s in sets:
        rows.append(dict(rep=a.rep, subset=lab, n=len(s),
                         drag=round(mape(cd_of(s, b.g, b.kappa, feats),
                                         s.Cd.values), 2),
                         speed=round(mape(speed(s, b.g, b.kappa, feats),
                                          s.v.values), 2),
                         complexity=b.k, kappa=round(b.kappa, 3),
                         g=b.g))
    t2 = pd.DataFrame(rows)
    t2.to_csv(os.path.join(o, 'scores.csv'), index=False)
    print()
    print(t2[['subset', 'n', 'drag', 'speed']].to_string(index=False))
    json.dump(dict(g=b.g, kappa=b.kappa, complexity=float(b.k),
                   n_bic=n_units, feats=feats,
                   env=effective_env()),
              open(os.path.join(o, 'selection.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
