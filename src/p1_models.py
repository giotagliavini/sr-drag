#!/usr/bin/env python3
"""Every drag law of Table 3 evaluated on the pooled frame.

SR-3D (eq. 18) and the published laws, all returned in the experimental
convention (C_D on the projected area, Re on D_max) so they compare row by
row. p1_perfamily.py, p1_reference.py and p1_figures.py import this module,
so figures and tables share one evaluation.

Fall speed: native where the authors published one (H-W, M-W), and
otherwise derived by solving C_D(Re) Re^2 = X for Re - the same
inversion the paper applies to its own law. Derived speeds are flagged
in DERIVED_SPEED.

CORE  - the four laws that reach our shapes: H-S, C-C, H-W, M-W
EXTRA - the rest, kept for the supplement: C-G (the sphere law, a null
        model), B-B, K-P. Goral et al. (2023) is implemented in
        drag_correlations but not carried here: its sphericity
        correction saturates at 0.44/psi^2 and it has no length scale
        for our habits. Add 'Goral' to EXTRA to include it.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_final as F
from drag_correlations import (cd_bagheri_bonadonna, cd_condo_colcha,
                               cd_goral_irregular,
                               cd_heymsfield_westbrook,
                               cd_holzer_sommerfeld,
                               cd_kalman_portnikov,
                               cd_mccorquodale_westbrook,
                               cd_sphere_clift_gauvin,
                               re_mccorquodale_westbrook)

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Read P1_TAG like the rest of the chain; otherwise a tagged run would
# score the untagged law on the tagged frame without any warning.
_TAG = os.environ.get('P1_TAG', '')
G = 9.81

# SR-3D, eq. (18), in the paper.
NAME = 'SR-HS'
# Freed-Newton variant: same scaffold, but the pressure term is built
# from a sphere anchor instead of correcting H-S's own factor.
#     C_D = C_S/Re + C_T/sqrt(Re) + 0.44 * 10^(a^sqrt(Phi_perp))
# One fitted number, refitted on all families.
NAME_FREE = 'SR-free'
A_FREE, C_N_FREE = 0.16772756634041616, 0.44

CORE = [NAME, 'H-S', 'C-C', 'H-W', 'M-W']
# The freed variant stays out of CORE so results/p1_hs holds only the
# paper's law; ask for it with which=CORE_FREE.
CORE_FREE = [NAME_FREE, NAME, 'H-S', 'C-C', 'H-W', 'M-W']
EXTRA = ['C-G', 'B-B', 'K-P']
DERIVED_SPEED = {'H-S', 'C-C', 'C-G', 'B-B', 'Goral', NAME,
                 NAME_FREE}
LONG = {NAME: 'this work (corrects H-S Newton term)',
        NAME_FREE: 'this work (freed Newton term)', 'H-S': 'Holzer & Sommerfeld (2008)',
        'C-C': 'Condo-Colcha et al. (2026)',
        'H-W': 'Heymsfield & Westbrook (2010)',
        'M-W': 'McCorquodale & Westbrook (2021)',
        'C-G': 'Clift & Gauvin (1971)',
        'B-B': 'Bagheri & Bonadonna (2016)',
        'K-P': 'Kalman & Portnikov (2024)',
        'Goral': 'Goral et al. (2023)'}


def invert(cd_of_re, X, nu, D, n=90):
    """Solve C_D(Re) Re^2 = X for Re, then v = Re nu / D."""
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(n):
        m = np.sqrt(lo*hi)
        with np.errstate(all='ignore'):
            f = np.asarray(cd_of_re(m), float)*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return np.sqrt(lo*hi)*nu/D


def geom(d):
    """The derived inputs the published laws ask for."""
    D, nu = d.D.values, d.nu.values
    g = dict(D=D, nu=nu, X=d.X.values, deq=d.d_eq.values,
             conv=d.cd_deq_to_exp.values, phi=d.sphericity.values,
             cross=d.crosswise_sph.values, Ar_=d.area_ratio.values)
    g['dq'] = g['deq']/D                     # Re_deq = Re * dq
    g['dA'] = D*np.sqrt(g['Ar_'])            # area-equivalent diameter
    # Habit class for M-W, from each campaign's own category column. Do
    # not rebuild it from `family`: those are particle codes, so 'Plate'
    # never matches and a bare 'CC' also catches CCR (a rosette).
    g['plate'] = d.plate.values.astype(bool)
    L = D
    I = d.elongation.values*L
    S = d.flatness.values*I
    g['deq3_LIS'] = g['deq']**3/(L*I*S)
    g['Ar_num'] = (np.abs(d.rho_tilde.values - 1.0)*G*g['deq']**3
                   / nu**2)
    return g


def _cd_funcs(d):
    """name -> C_D(Re on D_max), in the experimental convention."""
    g = geom(d)
    return {
        'H-S': lambda R: cd_holzer_sommerfeld(
            R*g['dq'], g['phi'], g['cross'])*g['conv'],
        'C-C': lambda R: cd_condo_colcha(R*g['dA']/g['D'], g['deq'],
                                         g['dA']),
        'C-G': lambda R: cd_sphere_clift_gauvin(R*g['dq'])*g['conv'],
        'B-B': lambda R: cd_bagheri_bonadonna(
            R*g['dq'], d.flatness.values, d.elongation.values,
            d.rho_tilde.values, g['deq3_LIS'])*g['conv'],
        'Goral': lambda R: cd_goral_irregular(R*g['dq'],
                                              g['phi'])*g['conv'],
        'K-P': lambda R: cd_kalman_portnikov(g['Ar_num'],
                                             g['phi'])*g['conv'],
    }


def predictions(d, which=None, p=None):
    """{name: (Cd, v)} on every row of d. Where the authors published no
    speed law, v is derived by inverting C_D(Re) Re^2 = X."""
    which = list(CORE if which is None else which)
    g = geom(d)
    fn = _cd_funcs(d)
    out = {}
    for n in which:
        if n == NAME_FREE:
            import p1_hs as _H
            cs_hs, ct_, _, w_, sl_ = _H.parts(d)
            cs_ = (1 - w_)*cs_hs + w_*sl_
            NG = C_N_FREE*10.0**np.clip(
                A_FREE**np.sqrt(d.crosswise_sph.values), -3, 3)
            cd = cs_/d.Re.values + ct_/np.sqrt(d.Re.values) + NG
            X = d.X.values
            lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
            for _ in range(80):
                mm = np.sqrt(lo*hi)
                ff = cs_*mm + ct_*mm**1.5 + NG*mm*mm - X
                lo = np.where(ff < 0, mm, lo)
                hi = np.where(ff < 0, hi, mm)
            out[n] = (cd, np.sqrt(lo*hi)*d.nu.values/d.D.values)
        elif n == NAME:
            if p is None:
                fin = json.load(open(os.path.join(
                    P, 'results', 'p1_hs' + _TAG, 'final.json')))
                p = [fin['a'], fin['b']]
            out[n] = (F.drag(d, p), F.speed(d, p))
        elif n == 'H-W':
            cd = cd_heymsfield_westbrook(g['X'], g['Ar_'])
            out[n] = (cd, np.sqrt(g['X']/cd)*g['nu']/g['D'])
        elif n == 'M-W':
            out[n] = (cd_mccorquodale_westbrook(g['X']*0 + d.Re.values
                                                * g['dq'], g['Ar_'],
                                                g['plate']),
                      re_mccorquodale_westbrook(
                          g['X']*g['dq']**2, g['Ar_'], g['plate'])
                      * g['nu']/g['deq'])
        else:
            f = fn[n]
            out[n] = (f(d.Re.values),
                      invert(f, g['X'], g['nu'], g['D']))
    return out
