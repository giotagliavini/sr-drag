#!/usr/bin/env python3
"""Rules that pick one expression from a PySR Pareto front.

The same rules apply wherever a formula is chosen and inside every
cross-validation fold, so no choice sees held-out data.

Rule 1, admissibility (monotonicity). A drag law is only useful if the fall speed it implies is unique. The
fall speed is the root of

    Cd(Re) * Re^2  =  X          (X = Best number, known a priori)

so the left-hand side must be strictly increasing in Re: then there is
exactly one root. If it decreases anywhere, two or three speeds can
balance the same weight and a small change in the inputs flips the
answer between branches.

Rule 2, sphere limit. Evaluated on a synthetic sphere row (sphere_row, every shape ratio
unity and the porosity zero), the median deviation from Clift-Gauvin
over a five-decade Reynolds grid must not exceed SPHERE_TOL, and by
default the maximum above Re = 1e3 must not exceed SPHERE_TOL_NEWTON.

Rule 3, choice. Among the admissible candidates, choose the minimum of
n log(MSE) + k log(n) (eq. 15), with n the number of particles the expression
was fitted on and k the PySR node count, summed over slots for a
combination. Accuracy is aggregated one residual per shape family, so
a large family cannot dominate.

one_standard_error() is an alternative rule (simplest candidate within
one standard error of the best). It needs an out-of-sample error, which a
full-data front does not give; only _selftest() calls it.
"""

import os

import numpy as np
import pandas as pd


def per_family_error(pred, truth, famids):
    """Mean per-family MAPE, its standard error, and the per-family
    values. Each family contributes one number regardless of size."""
    pred = np.asarray(pred, float)
    truth = np.asarray(truth, float)
    famids = np.asarray(famids)
    with np.errstate(all='ignore'):
        e = 100.0*np.abs(pred/truth - 1.0)
    fams = pd.unique(famids)
    per = np.array([np.nanmean(e[famids == f]) for f in fams], float)
    per = per[np.isfinite(per)]
    if per.size == 0:
        return np.inf, np.inf, per
    se = (float(np.std(per, ddof=1)/np.sqrt(per.size))
          if per.size > 1 else 0.0)
    return float(np.mean(per)), se, per


def is_monotone(X_grid, atol=0.0):
    """X_grid: (n_re, n_cases) of Cd*Re^2 evaluated on an ascending Re
    grid. True when it is strictly increasing in Re for every case."""
    X = np.asarray(X_grid, float)
    if not np.all(np.isfinite(X)):
        return False
    return bool(np.all(np.diff(X, axis=0) > atol))


def monotone_over_grid(cd_of_re, re_grid):
    """Build Cd*Re^2 on the grid and test it. `cd_of_re` takes one Re
    (scalar or array broadcastable over the cases) and returns Cd."""
    re_grid = np.asarray(re_grid, float)
    rows = []
    for Re in re_grid:
        with np.errstate(all='ignore'):
            rows.append(np.atleast_1d(cd_of_re(Re))*Re*Re)
    return is_monotone(np.vstack(rows))


def one_standard_error(errors, ses, complexities):
    """Simplest candidate within one standard error of the best.

    Returns (chosen_index, best_index, threshold). Ties in complexity
    are broken by error, so the rule is deterministic.
    """
    errors = np.asarray(errors, float)
    ses = np.asarray(ses, float)
    complexities = np.asarray(complexities, float)
    ok = np.isfinite(errors)
    if not ok.any():
        raise ValueError('no finite candidate errors')
    best = int(np.nanargmin(np.where(ok, errors, np.inf)))
    thr = errors[best] + (ses[best] if np.isfinite(ses[best]) else 0.0)
    cand = np.flatnonzero(ok & (errors <= thr))
    order = np.lexsort((errors[cand], complexities[cand]))
    return int(cand[order[0]]), best, float(thr)


DESCRIPTION = (
    'admissibility: (i) Cd(Re)*Re^2 strictly increasing over the '
    'measured Re range, so the fall speed is unique, and (ii) the '
    'formula, evaluated at sphere descriptors, deviates from the '
    'Clift-Gauvin sphere curve by at most 10% in median over a '
    'log-spaced grid on 0.1 <= Re <= 1e4 and by at most 15% at every '
    'grid point above Re = 1e3; '
    'choice: minimum BIC, with n the '
    'number of points the expression was fitted on')


def _selftest():
    # one-standard-error rule
    err = np.array([10.0, 9.0, 8.9, 8.8])
    se = np.full(4, 0.5)
    cx = np.array([3, 5, 9, 14])
    j, b, thr = one_standard_error(err, se, cx)
    assert b == 3 and abs(thr - 9.3) < 1e-9, (b, thr)
    assert j == 1, j        # 9.0 <= 9.3 and simpler than 8.9 / 8.8
    # an improvement larger than the noise IS worth paying for
    err2 = np.array([10.0, 9.0, 5.0])
    j2, _, _ = one_standard_error(err2, np.full(3, 0.2), np.array([3, 5, 9]))
    assert j2 == 2, j2
    # monotonicity
    re = np.logspace(-2, 4, 400)
    sphere = lambda Re: 24.0/Re*(1 + 0.15*Re**0.687) + 0.42/(1 + 42500/Re**1.16)
    assert monotone_over_grid(sphere, re)
    # a term falling faster than Re^-2 makes Cd*Re^2 dip then rise
    bad = lambda Re: 24.0/Re*(1 + 0.15*Re**0.687) + 1.0e3/Re**3
    assert not monotone_over_grid(bad, re)
    # a constant added to Cd*Re^2 is harmless, so this one must pass
    ok_ = lambda Re: 24.0/Re*(1 + 0.15*Re**0.687) + 50.0/Re**2
    assert monotone_over_grid(ok_, re)
    print('selection.py self-test OK')


if __name__ == '__main__':
    _selftest()


# Exact descriptor values of a sphere. I_star_stl is the analytic
# I_a/(rho d_eq^5) = (8 pi/15)/32 = pi/60; a tessellated sphere mesh
# reproduces it to six figures.
SPHERE = dict(epsilon=0.0, CSF=1.0, crosswise_sph=1.0, area_ratio=1.0,
              convex_hull_ratio=1.0, I_ratio_ac=1.0, flatness=1.0,
              elongation=1.0, I_star_stl=np.pi/60.0,
              I_star=np.pi/60.0, unsteadiness=1.0, sphericity=1.0)

SPHERE_2D = dict(Ar2=1.0, eps2=0.0, phi2=1.0, elong2=1.0,
                 flat2=1.0, csf2=1.0)


def sphere_row(template, two_d=False):
    """One row carrying the descriptors of an exact sphere.

    The admissibility test asks what a formula does at a sphere, which
    is a limit and must be evaluated at the exact values rather than at
    those of one tessellated mesh. It matters here because the
    Holzer-Sommerfeld plateau carries (-log10 Phi)^0.2, whose slope
    diverges as Phi -> 1: the three parts in 1e4 by which a meshed
    sphere misses unity raise that factor by 16 %.

    Shape descriptors are set to their sphere values; the density- and
    flow-carrying ones (rho_tilde, W, Ga) keep the template's values,
    since they are properties of the experiment and not of the shape,
    and the test sweeps Re in any case.
    """
    r = template.iloc[[0]].copy()
    for k, v in (SPHERE_2D if two_d else SPHERE).items():
        if k in r.columns:
            r[k] = v
    if not two_d:
        # a sphere has d_eq = D_max, so the Reynolds rescaling and the
        # area conversion are both exactly one
        if 'd_eq' in r.columns and 'D' in r.columns:
            r['d_eq'] = r['D'].values
        if 'cd_deq_to_exp' in r.columns:
            r['cd_deq_to_exp'] = 1.0
        if {'I_star_dyn', 'rho_tilde', 'I_star_stl'} <= set(r.columns):
            r['I_star_dyn'] = (r['rho_tilde'].values
                               * r['I_star_stl'].values)
    elif 'conv2' in r.columns:
        r['conv2'] = 1.0
    return r


SPHERE_TOL = 0.10          # see the note in sphere_admissible
# Tolerance on the maximum deviation for Re > 1e3 (unless
# P1_SPHERE_NEWTON=0). Looser than the median one: the H-S scaffold
# cannot track Clift-Gauvin to better than 7.6 % there for any delta,
# so 10 % would leave a window in delta(sphere) 0.024 wide; 15 % leaves
# 0.075.
SPHERE_TOL_NEWTON = 0.15


def newton_max_on():
    """Is the Newton-regime maximum of the sphere condition in force?

    On by default: the paper's condition is "no more than 10 % in median
    and 15 % above Re = 10^3", and all its numbers use it. With
    P1_SPHERE_NEWTON=0 only the median applies and the constants change
    (held-out C_D error of eq. (18) 15.09 % instead of 15.32 %).
    """
    return os.environ.get('P1_SPHERE_NEWTON', '1') != '0'


_WINDOW_CACHE = {}


def sphere_window(re_grid=None, step=5e-4):
    """The interval of delta at the sphere that the condition admits.

    Scanned rather than solved: the condition is a median and a
    maximum, and the two bind at opposite ends. The barriers in p1_refit
    and p1_final take their window from here.
    """
    g = (np.logspace(-1, 4, 40) if re_grid is None
         else np.asarray(re_grid, float))
    key = (round(float(g[0]), 6), round(float(g[-1]), 6), len(g),
           SPHERE_TOL, SPHERE_TOL_NEWTON, newton_max_on())
    if key in _WINDOW_CACHE:
        return _WINDOW_CACHE[key]

    def cd(R, d0):
        R = np.atleast_1d(np.asarray(R, float))
        return 24/R + 3/np.sqrt(R) + 0.42*10.0**d0
    xs = np.arange(-0.6, 0.8, step)
    ok = np.array([sphere_admissible(lambda R, m=x: cd(R, m), g)[0]
                   for x in xs])
    if not ok.any():
        out = (np.nan, np.nan)
    else:
        i = np.where(ok)[0]
        out = (float(xs[i[0]]), float(xs[i[-1]]))
    _WINDOW_CACHE[key] = out
    return out


def sphere_admissible(cd_at_sphere, re_grid, tol=SPHERE_TOL):
    """Does the formula still describe a sphere when handed a sphere?

    `cd_at_sphere` takes a Reynolds number and returns the formula's Cd
    evaluated at sphere descriptor values. Admissible when the median
    relative deviation from the Clift-Gauvin sphere curve over `re_grid`
    is at most `tol` (SPHERE_TOL, 0.10) and, unless P1_SPHERE_NEWTON=0,
    the maximum over the grid points above Re = 1e3 is at most
    SPHERE_TOL_NEWTON (0.15). Condition (iii) of the paper. Every caller
    uses 40 log-spaced points on [0.1, 1e4]; the grid does not contain
    1e3, so the maximum starts at Re = 1266.

    Monotonicity alone does not keep a formula physical: without this
    test a selection can pick a formula 45 % off on spheres.

    Tolerance: on stored fronts, at none / 0.50 / 0.25 four of five folds
    select the same expression, so the filter removes candidates that
    cannot describe a sphere without deciding the winner. Selected
    formulas sit at 0.06-0.07, so 0.10 is not tight.
    """
    from drag_correlations import cd_sphere_clift_gauvin
    re_grid = np.asarray(re_grid, float)
    try:
        got = np.array([float(np.atleast_1d(cd_at_sphere(R))[0])
                        for R in re_grid])
    except Exception:
        return False, np.nan
    if not np.all(np.isfinite(got)) or np.any(got <= 0):
        return False, np.nan
    rel = np.abs(got/cd_sphere_clift_gauvin(re_grid) - 1.0)
    dev = float(np.median(rel))
    ok = dev <= tol
    # The median over five decades is dominated by viscous-regime points
    # the correction cannot move, and alone it admits a law 20 % below
    # Clift-Gauvin at Re = 1e4. So also bound the maximum where the
    # Newton term dominates, Re > 1e3.
    if newton_max_on():
        hi = re_grid > 1.0e3
        if hi.any():
            ok = ok and bool(np.max(rel[hi]) <= SPHERE_TOL_NEWTON)
    return ok, dev


def bic(mse, complexity, n):
    """Bayesian information criterion, n log(MSE) + k log(n).

    Eq. (15). Needs no tolerance and no held-out data, so the same rule
    serves one front and a combination of fronts. `complexity` is the
    PySR node count, summed over slots for a combination.

    Other rules on the same fronts and filters, scored on Köbschall
    (176 runs, not fitted): BIC 18.5-20.3 %, minimum log-MSE 20.9 %,
    minimum per-family error 21.6 %, error + lambda*complexity 22.8 %.

    `n` is the number of points the expression was fitted on, not the
    number of rows the assembled law is evaluated on; confusing them
    under-penalises complexity by log(n_eval)/log(n_fit).
    """
    mse = np.asarray(mse, float)
    k = np.asarray(complexity, float)
    with np.errstate(all='ignore'):
        return n*np.log(mse) + k*np.log(n)
