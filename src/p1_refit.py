#!/usr/bin/env python3
"""Refit the constants of any front candidate with a barrier that holds its
sphere value inside the admissible window.

Front selection and the final fit both call this, so every candidate gets
the same refit as the winner before its admissibility is judged. On the
full-data front 1 of 18 candidates passes with PySR's constants and 15 of 18
after the refit. The caller passes the drag
model as callables, so p1_hs can import this without a cycle.

P1_EQUAL_TREATMENT=0 screens with PySR's constants instead.
"""
import os
import re

import numpy as np
from scipy.optimize import least_squares

# PySR writes optimised constants as decimals. Integer literals are left
# alone: refitting them would change the structure, not its constants.
NUM = re.compile(r'(?<![\w.])(-?\d+\.\d+(?:[eE][-+]?\d+)?)')
BARRIER_WEIGHT = 30.0


def enabled():
    return os.environ.get('P1_EQUAL_TREATMENT', '1') != '0'


def templatise(expr):
    """'0.3*sqrt(CSF) + 0.2' -> ('@0#*sqrt(CSF) + @1#', [0.3, 0.2])."""
    vals = []

    def sub(m):
        vals.append(float(m.group(1)))
        return f'@{len(vals) - 1}#'
    return NUM.sub(sub, str(expr)), vals


def fill(tmpl, p):
    """Put constants back. Plain float repr: a numpy scalar renders as
    'np.float64(-0.3)', which the expression evaluator cannot parse,
    and the failure is silent - every refit returns its starting point
    and the whole selection reads as 'nothing is admissible'."""
    out = tmpl
    for i, v in enumerate(p):
        out = out.replace(f'@{i}#', f'({float(v)!r})')
    return out


def refit(expr, train, window, cd_of, g_at_sphere, p0=None,
          barrier=True, max_nfev=600, target='Cd'):
    """Refit every constant of `expr` on the training rows.

    One residual per family, so that TRAIL cannot dominate 26 families
    to 7 by run count, plus one barrier residual holding the sphere
    value inside `window`. Returns the expression with the new
    constants; if it has none, returns it unchanged.

    cd_of(expr)        -> drag coefficient on the training rows
    g_at_sphere(expr)  -> the correction evaluated at sphere
                          descriptors, all of which are unity by
                          definition, so no measurement enters here
    target             -> the column cd_of is fitted against. 'Cd' for
                          the 3D arm; the silhouette arm regresses
                          'Cd_obs', and fitting the wrong one produces
                          a plausible refit of a different problem.
    """
    tmpl, start = templatise(expr)
    if not start:
        return str(expr)
    if p0 is not None:
        start = list(p0)
    lo, hi = window
    y = np.log10(train[target].values)
    fam = train.family.values
    uf = np.unique(fam)

    def resid(p):
        e = fill(tmpl, p)
        with np.errstate(all='ignore'):
            try:
                cd = cd_of(e)
            except Exception:                            # noqa: BLE001
                return np.full(len(uf) + 1, 10.0)
            r = np.log10(np.clip(cd, 1e-12, None)) - y
        r = np.nan_to_num(r, nan=10.0, posinf=10.0, neginf=10.0)
        out = [r[fam == f].mean() for f in uf]
        pen = 0.0
        if barrier:
            with np.errstate(all='ignore'):
                try:
                    ds = float(np.atleast_1d(g_at_sphere(e))[0])
                    pen = BARRIER_WEIGHT*max(0.0, lo - ds, ds - hi)
                except Exception:                        # noqa: BLE001
                    pen = 0.0
        out.append(pen)
        return np.array(out, float)

    try:
        return fill(tmpl, least_squares(resid, start,
                                        max_nfev=max_nfev).x)
    except Exception:                                    # noqa: BLE001
        return str(expr)
