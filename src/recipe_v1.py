#!/usr/bin/env python3
"""Four formulas of an earlier calibration, each the minimum-BIC
candidate with
C_D Re^2 increasing in Re (src/selection.py). p1_reference.py scores
C3 and C4 next to the published laws; eq. (18) does not use them.

Constants are hard-coded so the file never depends on search outputs.
Conventions: C_D on the projected area A_p, Re on the maximum
dimension D, X = 2|rho_s-rho_f| g V D^2/(rho_f nu^2 A_p) = Ga^2,
known before the fall. Inputs are shape descriptors of the 3D shape
plus the fluid forcing.

  cd_liquid    drag, liquid domain, exact Stokes limit
  cd_extended  drag, extended domain including filaments
  re_liquid    fall speed, liquid calibration
  re_extended  fall speed, extended calibration

Validity: liquid formulas for density ratio 0.7-1.2 and all TRAIL
shape classes; the extended ones add filaments at Re up to about 100.
cd_liquid uses W, so it is liquid-only.
"""
import numpy as np


def _sig(x):
    return 1.0/(1.0 + np.exp(-x))


def cs_hs(conv, D_over_deq, phi, phi_perp):
    """A-priori Stokes coefficient from the H-S viscous terms."""
    return conv*D_over_deq*(8.0/np.sqrt(phi_perp) + 16.0/np.sqrt(phi))


def cs_backbone(conv, D_over_deq, phi, phi_perp, area_ratio, p, eps):
    """Theory backbone: H-S Stokes coefficients blended to cylinder
    slender-body theory by the filament gate (p = L/S)."""
    cs_sl = 32.0/(np.clip(area_ratio, 1e-4, None)
                  * (np.log(2.0*p) + 0.146))
    w = (_sig(3.0*(np.log(p) - np.log(10.0)))
         * _sig(60.0*(eps - 0.85)))
    return (1.0 - w)*cs_hs(conv, D_over_deq, phi, phi_perp) + w*cs_sl


def cd_liquid(Re, Re_deq, conv, phi, phi_perp, eps, csf, W):
    """Drag, liquid domain: H-S viscous terms untouched (exact Stokes
    limit), Newton term rescaled by the discovered g."""
    visc = conv*(8.0/(Re_deq*np.sqrt(phi_perp))
                 + 16.0/(Re_deq*np.sqrt(phi))
                 + 3.0/(np.sqrt(Re_deq)*phi**0.75))
    newt = conv*0.42*10.0**(0.4*(-np.log10(phi))**0.2)/phi_perp
    with np.errstate(all='ignore'):
        core = ((0.0837**((csf + 0.170)/eps))
                ** ((eps + 0.461)**np.log(W)))
    g = (np.nan_to_num(core, nan=0.0) - 0.104)/1.637
    return visc + newt*10.0**np.clip(g, -3, 3)


def cd_extended(Re, phi_perp, area_ratio, flatness, elongation):
    """Drag, extended domain: sphere-curve scaffold, discovered
    shape factors (incl. the slenderness enhancement in F_S)."""
    ar = np.clip(area_ratio, 1e-4, None)
    FS = 10.0**np.clip(np.log(ar**-0.3205178)/np.exp(phi_perp), -3, 3)
    FN = 10.0**np.clip(1.0/(3.5886507**flatness + np.log(elongation))
                       + area_ratio, -3, 3)
    return (FS*24.0/Re*(1.0 + 0.15*Re**0.687)
            + FN*0.42/(1.0 + 42500.0/Re**1.16))


def re_liquid(Ga, conv, D_over_deq, phi, phi_perp, eps, csf, W):
    """Fall speed, liquid calibration: Re = Ga^2/(C_S + Ga sqrt(C_N));
    v = Re*nu/D. C_S entirely from the H-S viscous coefficients."""
    C_S = cs_hs(conv, D_over_deq, phi, phi_perp)
    with np.errstate(all='ignore'):
        t = ((1.0166816 - (W**0.3431157)**np.log(1.557824 - eps))
             - (eps - np.sqrt(csf)))
    C_N = 10.0**np.clip(t*(-0.49816874)/np.exp(csf), -3, 3)
    return Ga**2/(C_S + Ga*np.sqrt(C_N))


def re_extended(Ga, conv, D_over_deq, phi, phi_perp, area_ratio, p,
                eps, csf, istar, elongation, hull):
    """Fall speed, extended calibration: theory backbone C_S (incl.
    slender-body blend); C_N on the inertia shape number."""
    C_S = cs_backbone(conv, D_over_deq, phi, phi_perp, area_ratio,
                      p, eps)
    C_N = 10.0**np.clip((elongation + hull)
                       * (istar - 0.2966496*csf)*eps, -3, 3)
    return Ga**2/(C_S + Ga*np.sqrt(C_N))
