#!/usr/bin/env python3
"""Routed two-branch C_D correlation from the exploratory stage of the
project, not eq. (18). template_search.py imports it as a reference.

  route to C when convex_hull_ratio < 0.4 and I_ratio_ac < 0.75
                  and crosswise_sph (face-on) > 0.45
  else A.

A: face-on H-S base x 10^g_A (g_A below).
C: Clift-Gauvin sphere x 10^h_C (a PySR expression of complexity 23).

Branch A errors: training Cd 11.6 %, leave-one-family-out 11.8 %, Köbschall
(not used in fitting) 17.3 %; fall speed 7.5 % training, 10.4 % Köbschall.
"""

import numpy as np

from drag_correlations import cd_holzer_sommerfeld, cd_sphere_clift_gauvin

# Branch A correction (PySR, complexity 19). It has no bare offset, so
# it vanishes with its drivers (porosity, wobble) and returns the H-S
# base outside its calibrated domain instead of shifting it.
A_CONST = dict(a=-1.2032362, b=0.35329422, c=-0.03555568)
ROUTER = dict(hull_max=0.40, i_ratio_ac_max=0.75, crosswise_min=0.45)


def g_A(Re, U, eps, CSF):
    k = A_CONST
    expo = np.clip((Re / U + k['a']) * CSF, -50, 50)
    return (np.sqrt(np.clip(k['b'] * eps**expo, 1e-12, None))
            + k['c'] * np.log(U) * eps)


def h_C(Re, rho_tilde, eps):
    """Branch C correction, the PySR expression verbatim."""
    return ((eps * 1.3304421)
            ** (3.190015 / np.sqrt((rho_tilde / eps**0.046531823)
                                   ** np.sqrt(Re)))
            / ((eps / rho_tilde) * 2.6154342 + 1.2560831))


# Variant 'v3': corrects only H-S's pressure-drag (Newton) term. The
# viscous terms are untouched, so the Re->0 limit is H-S's Stokes law
# (sphere: Cd*Re -> 24) and the Re->inf limit a constant. g_N does not
# depend on velocity, so Cd(Re) is monotone and the fall-speed
# inversion has one root. PySR expression of complexity 18.
N_CONST = dict(a=0.0836587, b=0.1702907, c=0.46148714,
               d=0.10351439, e=1.636517)


def hs_terms(Re_deq, sphericity, crosswise_sph, conv):
    """H-S split into (viscous, Newton) parts, force-converted."""
    visc = (8/(Re_deq*np.sqrt(crosswise_sph))
            + 16/(Re_deq*np.sqrt(sphericity))
            + 3/(np.sqrt(Re_deq)*sphericity**0.75)) * conv
    newt = (0.42*10**(0.4*(-np.log10(sphericity))**0.2)
            / crosswise_sph) * conv
    return visc, newt


def g_N(eps, CSF, W, verbose=True):
    k = N_CONST
    with np.errstate(all='ignore'):
        core = ((k['a']**((CSF + k['b'])/eps))
                ** ((eps + k['c'])**np.log(W)))
    core = np.asarray(core, float)
    bad = ~np.isfinite(core)
    if bad.any() and verbose:
        print(f"    g_N: {bad.sum()}/{bad.size} rows undefined -> "
              f"bare-plateau fallback (g = {-k['d']/k['e']:.4f})")
    return (np.where(bad, 0.0, core) - k['d'])/k['e']


ONELINE_C = 0.45746043


def re_oneline(Ga, eps, W, verbose=True):
    """One-line settling law: Re = (Ga^(1/ln10) - eps - c^sqrt(W))^ln10.

    The bracket can go non-positive outside the calibrated domain; such
    rows are clipped to Re ~ 0 and counted."""
    Ga = np.asarray(Ga, float)
    bracket = (Ga**(1.0/np.log(10.0)) - np.asarray(eps, float)
               - ONELINE_C**np.sqrt(np.asarray(W, float)))
    viol = ~(bracket > 0)
    if viol.any() and verbose:
        print(f"    re_oneline: {viol.sum()}/{viol.size} rows outside "
              f"domain (bracket <= 0) -> clipped to Re ~ 0")
    return np.clip(bracket, 1e-9, None)**np.log(10.0)


def cd_A_v3(df, Re=None):
    """Branch A of variant v3: H-S with the Newton-term-only correction
    (face-on conventions, as cd_A)."""
    Re = df['Re'] if Re is None else Re
    D_conv = df['Diameter'] if 'Diameter' in df.columns else df['D_phys']
    Re_deq = Re * df['d_eq'] / D_conv
    visc, newt = hs_terms(Re_deq, df['sphericity'], df['crosswise_sph'],
                          df['cd_deq_to_exp'])
    g = g_N(np.asarray(df['epsilon'], float),
            np.asarray(df['CSF'], float),
            np.asarray(df['unsteadiness'], float))
    return visc + newt * 10.0**g


def cd_portfolio_v3(df, Re=None):
    """Variant v3: same router and branch C as cd_portfolio."""
    return np.where(route_to_C(df), cd_C(df, Re), cd_A_v3(df, Re))


def cd_synthetic(version='v3'):
    """Adapter for evaluate.sanity_checks: returns
    cd_fn(Re, W, eps, CSF, Phi, Phi_perp) for branch A of variant 'v3'
    or the base portfolio (unit force conversion, d_eq = D)."""
    def fn(Re, W, eps, CSF, Phi, Pp):
        Re = np.asarray(Re, float)
        visc, newt = hs_terms(Re, Phi, Pp, 1.0)
        newt = np.broadcast_to(np.asarray(newt, float), Re.shape)
        if version == 'v3':
            g = g_N(np.asarray(eps, float), np.asarray(CSF, float),
                    np.asarray(W, float), verbose=False)
            return visc + newt*10.0**g
        return (visc + newt)*10.0**g_A(Re, W, eps, CSF)
    return fn


def route_to_C(df):
    """Boolean mask: True where the compound/rosette branch applies."""
    return ((df['convex_hull_ratio'] < ROUTER['hull_max'])
            & (df['I_ratio_ac'] < ROUTER['i_ratio_ac_max'])
            & (df['crosswise_sph'] > ROUTER['crosswise_min']))


def cd_A(df, Re=None):
    """Formula A at the rows' shape/fluid state; Re overridable (for the
    v_fall inversion, where Re is the unknown).

    Re_deq must use the diameter the dataset's Re is built on, so that
    Re_deq = v*d_eq/nu exactly: 'Diameter' in the training table, D_phys in
    the older layout. The A constants were fitted under that convention."""
    Re = df['Re'] if Re is None else Re
    D_conv = df['Diameter'] if 'Diameter' in df.columns else df['D_phys']
    Re_deq = Re * df['d_eq'] / D_conv
    base = (cd_holzer_sommerfeld(Re_deq, df['sphericity'],
                                 df['crosswise_sph'])
            * df['cd_deq_to_exp'])
    return base * 10.0**g_A(Re, df['unsteadiness'], df['epsilon'],
                            df['CSF'])


def cd_C(df, Re=None):
    Re = df['Re'] if Re is None else Re
    return (cd_sphere_clift_gauvin(Re)
            * 10.0**h_C(Re, df['rho_tilde'], df['epsilon']))


def cd_portfolio(df, Re=None):
    """Portfolio Cd prediction for an enriched DataFrame (training or
    old-campaign layout)."""
    return np.where(route_to_C(df), cd_C(df, Re), cd_A(df, Re))
