#!/usr/bin/env python3
"""Published drag correlations, evaluated as the baselines of Table 3.

The measured C_D is referenced to the projected area, C_D = 2W/(rho_f u^2 A_p),
with Re = u D_max/nu (eq. 1). Check: back-solving rho_f from the force balance
gives ~1005 kg/m3 for the water runs (the d_eq convention would give ~1143),
and Best_number == Cd*Re^2 exactly.

Papers differ:
- A_p-referenced, D_max/D_A-based Re: Heymsfield-Westbrook, Goral,
  Condo-Colcha  -> directly comparable.
- (pi/4*d_eq^2)-referenced, d_eq-based Re: Holzer-Sommerfeld,
  Bagheri-Bonadonna, Dioguardi, Kalman-Portnikov -> evaluate at
  Re_deq = Re_exp*d_eq/D_max, then force-convert:
      Cd_exp = Cd_deq * (pi/4*d_eq^2) / A_p
  The registry marks these with cd_ref='d_eq'; callers multiply by the
  precomputed column 'cd_deq_to_exp'.

"aspect_ratio" (t/D) and "area_ratio" (A_p/A_circle) are never conflated.

Two corrections to the printed formulas, both checked numerically:
- Bagheri Eq. 34: the trailing ]^2 is omitted. With it, the sphere limit
  (k_S=k_N=1) gives Cd(Re=1000)=4.45 instead of ~0.40; B&B state their
  sphere limit matches Clift-Gauvin within ~2%, which requires no square.
- Kalman Eq. 18: '18/Ar' must be '18' (else Re_T ~ Ar^1.5 in the Newton
  regime instead of the physical sqrt(Ar); with 18, Stokes limit
  Re_T = Ar/18 is exact).
"""

import numpy as np


# Clift & Gauvin (1971), spheres, Re < 3e5

def cd_sphere_clift_gauvin(Re):
    """Cd = (24/Re)(1 + 0.15 Re^0.687) + 0.42/(1 + 42500/Re^1.16).

    Schiller-Naumann viscous form plus a Newton plateau term; the sphere
    baseline, applied in the experimental convention.
    """
    return (24.0 / Re * (1.0 + 0.15 * Re**0.687)
            + 0.42 / (1.0 + 42500.0 / Re**1.16))


def cd_sphere_schiller_naumann(Re):
    """Schiller & Naumann (1935), Re < 800. Kept for reference."""
    return 24.0 / Re * (1.0 + 0.15 * Re**0.687)


# Hölzer & Sommerfeld (2008), Eq. 10 simplified (psi_perp for
# psi_parallel). d_eq-based Re, (pi/4 d_eq^2)-referenced Cd.

def cd_holzer_sommerfeld(Re, sphericity, crosswise_sph):
    """Four terms: low-Re form drag, low-Re friction drag, transitional,
    Newton-regime form drag. Mean deviation 14.4% on their 2061 points.

    Args:
        Re: d_eq-based Reynolds number (pass Re_deq)
        sphericity: Phi = pi*d_eq^2 / A_surface
        crosswise_sph: Phi_perp = (pi/4*d_eq^2) / A_p
    """
    return (8.0 / Re / np.sqrt(crosswise_sph)
            + 16.0 / Re / np.sqrt(sphericity)
            + 3.0 / np.sqrt(Re) / sphericity**0.75
            + 0.42 * 10.0**(0.4 * (-np.log10(sphericity))**0.2)
            / crosswise_sph)


# Bagheri & Bonadonna (2016), full form factors with d_eq^3/(L I S).
# d_eq-based Re, (pi/4 d_eq^2)-referenced Cd.

def cd_bagheri_bonadonna(Re, flatness, elongation, rho_ratio,
                         deq3_LIS=1.0):
    """Stokes (k_S) / Newton (k_N) corrections from bounding-box shape.

    F_S = f*e^1.3 * d_eq^3/(L*I*S);  F_N = f^2*e * d_eq^3/(L*I*S)
    (the last factor = 1 for ellipsoids; pass deq3_LIS=1 for the
    ellipsoid approximation).

    Args:
        Re: d_eq-based Reynolds number (pass Re_deq)
        flatness: f = S/I;  elongation: e = I/L
        rho_ratio: rho_p/rho_f (enters Newton correction exponents)
        deq3_LIS: d_eq^3/(L*I*S), scale-invariant (STL-scale values)
    """
    f = flatness
    e = elongation
    F_S = f * e**1.3 * deq3_LIS
    F_N = f**2 * e * deq3_LIS
    K_S = (F_S**(1.0/3.0) + F_S**(-1.0/3.0)) / 2.0
    # 2019 erratum form: the additive constant is outside the
    # exponential. The 2016 printing reads exp(2.5 log rho' + 30),
    # which degenerates to alpha = 0.45 and beta = 1 for every density
    # ratio in this study and, per the authors, degrades accuracy at
    # high Re. See the erratum to Bagheri & Bonadonna (2016).
    alpha = 0.45 + 10.0 / (np.exp(2.5 * np.log10(rho_ratio)) + 30.0)
    beta = 1.0 - 37.0 / (np.exp(3.0 * np.log10(rho_ratio)) + 100.0)
    K_N = 10.0**(alpha * (-np.log10(F_N))**beta)
    # No ]^2 on term1, see module docstring.
    term1 = 24.0 * K_S / Re * (1.0 + 0.125 * (Re * K_N / K_S)**(2.0/3.0))
    term2 = 0.46 * K_N / (1.0 + 5330.0 / (Re * K_N / K_S))
    return term1 + term2


# Fibre benchmarks.
#
#  Tatsii et al. (2024), ES&T 58, 671: Bagheri-Bonadonna with the
#  simplified form factors (d_eq^3/(LIS) set to 1, which the B&B
#  erratum calls "simpler but less accurate") and the averaged
#  orientation, defined in their Sec. 3.1 as "the arithmetic mean of
#  the predictions for the maximum and random orientations".
#
#  The two orientations are not separate correlations. B&B Eq. (32),
#  log k_N,max = 0.77 [-log F_N]^0.63, is exactly their k_N evaluated
#  at rho' -> 1, because the erratum coefficients give alpha2 = 0.7726
#  and beta2 = 0.6337 there. So the maximum-drag member is Eq. (34)
#  with rho' = 1 and the random member is Eq. (34) at the true rho'.
#
#  Goral et al. (2023): fibre branch, a plateau-capped power law.

def cd_bagheri_orientation(Re, flatness, elongation, rho_ratio,
                           deq3_LIS=1.0, orientation='random'):
    """B&B Eq. (34) with the orientation selected through rho'.

    orientation='random'  -> evaluated at the true density ratio
    orientation='max'     -> evaluated at rho' = 1, i.e. B&B Eq. (32)
    """
    r = (np.ones_like(np.asarray(rho_ratio, float))
         if orientation == 'max' else rho_ratio)
    return cd_bagheri_bonadonna(Re, flatness, elongation, r, deq3_LIS)



def cd_goral_fibre(Re_deq):
    """C_D = max(19 Re^-0.6, 0.86), Re on the volume-equivalent
    diameter, referenced to A = L d."""
    return np.maximum(19.0 * np.clip(Re_deq, 1e-9, None)**(-0.6), 0.86)


# Dioguardi et al. (2018), corrected Eq. 14. d_eq-based Re,
# (pi/4 d_eq^2)-referenced Cd.

def cd_dioguardi(Re, sphericity, circularity):
    """Psi = sphericity/circularity (Dellino shape factor).

    Cd = (24/Re)((1-Psi)/(Re+1) + 1)^0.25
       + (24/Re)(0.1806 Re^0.6459) Psi^(-Re^0.08)
       + 0.4251/(1 + (6880.95/Re) Psi^(-5.05))

    Args:
        Re: d_eq-based Reynolds number (pass Re_deq)
        sphericity: Phi;  circularity: chi = P_mp/(pi*d_2D) >= 1
    """
    psi = sphericity / circularity
    term1 = 24.0 / Re * ((1.0 - psi) / (Re + 1.0) + 1.0)**0.25
    term2 = 24.0 / Re * 0.1806 * Re**0.6459 * psi**(-Re**0.08)
    term3 = 0.4251 / (1.0 + 6880.95 / Re * psi**(-5.05))
    return term1 + term2 + term3


# Heymsfield & Westbrook (2010), native experimental convention
# (A_p-referenced Cd, D_max-based Re).

def cd_heymsfield_westbrook(Best, area_ratio):
    """HW10 modified Best number; Abraham-type inversion.

    HW10 define X* = 8 m g rho / (pi eta^2 sqrt(Ar)). The experimental
    (A_p-referenced) Best number already contains 1/Ar:
        Best = Cd*Re^2 = 8 m g rho / (pi eta^2 Ar)
    so the conversion is X* = Best * sqrt(Ar), a multiplication. Dividing
    instead inflates X* by 1/Ar (3.3x at Ar=0.3) and makes HW10 look far
    worse than it is.

    Re = (delta_0^2/4) [sqrt(1 + 4 sqrt(X*)/(delta_0^2 sqrt(C_0))) - 1]^2
    Cd = X / Re^2,  with delta_0 = 8.0, C_0 = 0.35.

    Args:
        Best: X = Cd*Re^2 (experimental convention)
        area_ratio: A_p/(pi/4*D_max^2)
    """
    delta_0 = 8.0
    C_0 = 0.35
    X_star = Best * np.sqrt(area_ratio)
    Re_pred = (delta_0**2 / 4.0) * (
        np.sqrt(1.0 + 4.0 * np.sqrt(X_star) / (delta_0**2 * np.sqrt(C_0)))
        - 1.0
    )**2
    return Best / Re_pred**2


# Condo-Colcha, Niven & Kramer (2026), Haider-Levenspiel form with
# D_A-based Re; their Cd with D_V^3/D_A^2 equals the A_p-referenced one.

def cd_condo_colcha(Re_pA, d_eq, d_A):
    """Cd = 24 k_S/Re_pA + (24 k_N/Re_pA) A Re_pA^B + C k_N/(1+D/Re_pA)
    with A=0.1806, B=0.6459, C=0.4251, D=6880.95, k_S = 1.

    k_N = (D_V/D_A)^(-1.4) (their Eq. 22, cylinders/fibers/disks,
    the class closest to ice-crystal analogs; ellipsoids/prisms would
    use k_N = 1.7).

    Their Cd = (4/3)(D_V^3/D_A^2) g (Gamma-1)/w^2 equals the
    A_p-referenced experimental Cd (algebraic identity via
    D_V^3/D_A^2 = 1.5 V/A+), so no output conversion is needed.

    Args:
        Re_pA: D_A-based Reynolds number (pass Re_dA)
        d_eq: volume-equivalent sphere diameter D_V [m]
        d_A: disk-area equivalent diameter sqrt(4 A_p/pi) [m]
    """
    A, B, C, D = 0.1806, 0.6459, 0.4251, 6880.95
    k_S = 1.0
    k_N = (d_eq / d_A)**(-1.4)
    return (24.0 * k_S / Re_pA
            + 24.0 * k_N / Re_pA * A * Re_pA**B
            + C * k_N / (1.0 + D / Re_pA))


# Goral et al. (2023), irregular-shape branch (Eqs. 20-22).
# Cd = 2 (V/A) g (s-1)/w^2 == A_p-referenced experimental Cd.

def cd_goral_irregular(Re, sphericity):
    """Cd = Gamma(Re) * Upsilon(psi):
    Gamma = 1 + 3.2/sqrt(Re) + 32/Re;  Upsilon = min(0.44 psi^-2, 1).

    Their sphericity uses d_n = (6V/pi)^(1/3) = our d_eq, so our
    'sphericity' column matches. Re_p per-shape length scales are only
    tabulated for regular shapes, so the volume-equivalent Re (Re_deq)
    is used here as an approximation.

    Args:
        Re: d_eq-based Reynolds number (pass Re_deq)
        sphericity: psi = pi*d_eq^2 / A_surface
    """
    gamma = 1.0 + 3.2 / np.sqrt(Re) + 32.0 / Re
    upsilon = np.minimum(0.44 * sphericity**(-2.0), 1.0)
    return gamma * upsilon


# Kalman & Portnikov (2024): Re_T(Ar, phi), then Cd from the force
# balance. d_eq conventions throughout.

def cd_kalman_portnikov(Ar, sphericity):
    """Re_T = Ar / (18 + 0.75 (3.1131 - 2.3252 phi) sqrt(Ar))
    ('18', not the printed '18/Ar', see module docstring), then
    Cd = (4/3) Ar / Re_T^2 (d_eq-based force balance, their Eq. 31).

    Args:
        Ar: Archimedes number (rho'-1) g d_eq^3 / nu^2
        sphericity: phi
    """
    Re_T = Ar / (18.0 + 0.75 * (3.1131 - 2.3252 * sphericity)
                 * np.sqrt(Ar))
    return 4.0 / 3.0 * Ar / Re_T**2


def cd_mccorquodale_westbrook(Re_d, area_ratio, plate_like):
    """McCorquodale & Westbrook (2021), doi:10.1002/qj.3936, Eq. (9),
    the parametrisation derived from the TRAIL campaign itself.

        C_D A_r^0.4 = C_D,steady h + C_1 (1 - h)
        C_D,steady  = C_0 (1 + delta_0 Re_d^-1/2)^2,
                      C_0 = 0.498, delta_0 = 3.71   (their Sec. 6.1)
        h           = exp[-(Re_d/Re_T)^1.6]          (their Sec. 6.2)
        plate-like:            Re_T = 182.5, C_1 = 0.402 + 1.665 A_r
        columns/rosettes/agg.: Re_T = 142.5, C_1 = 0.379 + 0.674 A_r

    Constants are those of the authors' own reference implementation
    (Supplemental_Material_snow_fallspeed_function.m), which carries
    one more digit than the printed text (182.5/142.5 rather than
    183/142). Re_d is built on the volume-equivalent diameter and
    C_D is referenced to the projected area, which is our
    experimental convention: no output conversion is needed.

    Their plate-like class follows Kikuchi et al. (2013) and
    includes capped columns and crossed plates, not only plates.

    Stated validity: 1 < Re_d < 1e3 and 0.2 <= A_r <= 0.83.

    Args:
        Re_d: Reynolds number on the volume-equivalent diameter
        area_ratio: A_r = A_p/(pi/4 D_max^2)
        plate_like: boolean mask selecting their plate-like branch
    """
    C0, d0 = 0.498, 3.71
    Re_T = np.where(plate_like, 182.5, 142.5)
    C1 = np.where(plate_like, 0.402 + 1.665*area_ratio,
                  0.379 + 0.674*area_ratio)
    cd_steady = C0*(1.0 + d0/np.sqrt(Re_d))**2
    h = np.exp(-(Re_d/Re_T)**1.6)
    return (cd_steady*h + C1*(1.0 - h))/area_ratio**0.4


def re_mccorquodale_westbrook(Be_d, area_ratio, plate_like):
    """Their Eq. (11): the explicit fall-speed route, as implemented
    in the authors' reference MATLAB function. Re_d follows from the
    Best number Be_d = C_D Re_d^2 = X (d_eq/D_max)^2 (their Eq. 6),
    and the fall speed from u_t = Re_d nu/d_eq.
    """
    C0, d0 = 0.498, 3.71
    Re_T = np.where(plate_like, 182.5, 142.5)
    C1 = np.where(plate_like, 0.402 + 1.665*area_ratio,
                  0.379 + 0.674*area_ratio)
    q = Be_d*area_ratio**0.4
    Re_steady = (d0*d0/4.0)*(
        np.sqrt(1.0 + (4.0/d0**2)*np.sqrt(q/C0)) - 1.0)**2
    g = np.exp(-(Re_steady/Re_T)**1.6)
    return Re_steady*g + (1.0 - g)*np.sqrt(q/C1)


# cd_ref='d_eq' marks predictions referenced to pi/4*d_eq^2: multiply by
# the 'cd_deq_to_exp' column to compare with measured Cd.
CORRELATIONS = {
    'Clift-Gauvin': {
        'func': cd_sphere_clift_gauvin,
        'features': ['Re'],
        'cd_ref': 'exp',
        'notes': 'Naive sphere baseline, experimental convention. '
                 'Large residual = all shape effects.'
    },
    'Holzer-Sommerfeld': {
        'func': cd_holzer_sommerfeld,
        'features': ['Re_deq', 'sphericity', 'crosswise_sph'],
        'cd_ref': 'd_eq',
        'notes': 'Eq. 10 simplified form; d_eq conventions.'
    },
    'Bagheri-Bonadonna': {
        'func': cd_bagheri_bonadonna,
        'features': ['Re_deq', 'flatness', 'elongation', 'rho_tilde',
                     'deq3_LIS'],
        'cd_ref': 'd_eq',
        'notes': 'Full form factors incl. d_eq^3/(LIS); d_eq conventions.'
    },
    'Dioguardi': {
        'func': cd_dioguardi,
        'features': ['Re_deq', 'sphericity', 'circularity'],
        'cd_ref': 'd_eq',
        'deprecated': 'removed from active baseline set (user decision '
                      '2026-08-24): evaluated far outside its volcanic-'
                      'ash calibration domain, ~318% MAPE here',
        'notes': 'Corrected Eq. 14; d_eq conventions.'
    },
    'Heymsfield-Westbrook': {
        'func': cd_heymsfield_westbrook,
        'features': ['Best_computed', 'area_ratio'],
        'cd_ref': 'exp',
        'history': 'removed 2026-08-24 on a 66% MAPE that turned out '
                   'to be our own misplaced sqrt(Ar) exponent (see '
                   'function docstring); REINSTATED 2026-08-26 (user '
                   'decision) with the corrected conversion: 25.4% Cd '
                   '/ 17.0% v on TRAIL.',
        'notes': 'Native experimental convention (A_p, D_max).'
    },
    'Condo-Colcha': {
        'func': cd_condo_colcha,
        'features': ['Re_dA', 'd_eq', 'd_A'],
        'cd_ref': 'exp',
        'notes': 'k_N for cylinders/fibers/disks class; A_p-equivalent Cd.'
    },
    'Goral': {
        'func': cd_goral_irregular,
        'features': ['Re_deq', 'sphericity'],
        'cd_ref': 'exp',
        'notes': 'Irregular-shape branch (Eqs. 20-22); Re_deq approx.'
    },
    'McCorquodale-Westbrook': {
        'func': cd_mccorquodale_westbrook,
        'features': ['Re_deq', 'area_ratio', 'plate_like'],
        'cd_ref': 'exp',
        'notes': 'Eq. 9 with the authors\' reference constants; '
                 'plate-like branch follows their Kikuchi habit list '
                 '(includes capped columns and crossed plates). '
                 'Stated validity 0.2 <= A_r <= 0.83, 1 < Re_d < 1e3. '
                 'Calibrated on the primary campaign itself.'
    },
    'Kalman-Portnikov': {
        'func': cd_kalman_portnikov,
        'features': ['Ar', 'sphericity'],
        'cd_ref': 'd_eq',
        'notes': 'Re_T(Ar,phi) inversion; graphical R1/R2 fits omitted.'
    },
}
