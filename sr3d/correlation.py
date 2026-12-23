"""Drag coefficient of SR-3D, eq. (18), and of its silhouette form SR-2D.

C_D is referenced to the projected area A_p and Re to the maximum
dimension D_max (eq. 1). All functions take numpy arrays or scalars.
"""
import numpy as np

A = 0.7346
B = 0.8502
KAPPA = 1.0


def _sigmoid(x):
    return 1.0/(1.0 + np.exp(-x))


def w(p, eps, d_spread=None):
    """Slender-body weight, eq. (12).

    p: aspect ratio L/S of the bounding box. eps: shape porosity 1 - A_r.
    d_spread: d_max/d_min over the three camera views; pass it for SR-2D
    only, where it adds the third factor that keeps edge-on plates out.
    """
    out = _sigmoid(3.0*np.log(np.asarray(p, float)/10.0)) \
        * _sigmoid(60.0*(np.asarray(eps, float) - 0.85))
    if d_spread is not None:
        out = out*_sigmoid(6.0*np.log(np.asarray(d_spread, float)/1.3))
    return out


def delta(CSF, a=A, b=B):
    """Correction of the pressure coefficient, eq. (18)."""
    return a**np.asarray(CSF, float) - b


def coefficients(Phi, Phi_perp, CSF, p, eps, a=A, b=B, kappa=KAPPA):
    """C_S, C_T and C_N of eqs. (10)-(11), with the correction applied.

    Phi: sphericity. Phi_perp: crosswise sphericity. CSF: Corey shape
    factor. p: L/S. eps: shape porosity.
    """
    Phi, Phi_perp, eps = (np.asarray(x, float) for x in (Phi, Phi_perp,
                                                         eps))
    A_r = 1.0 - eps
    f_c = Phi_perp                       # pi D_eq^2 / (4 A_p)
    dq = 1.0/np.sqrt(Phi_perp*A_r)       # D_max/D_eq
    cs_hs = f_c*dq*(8.0/np.sqrt(Phi_perp) + 16.0/np.sqrt(Phi))
    cs_sl = 32.0/(A_r*(np.log(2.0*np.asarray(p, float)) + 0.146))
    ww = kappa*w(p, eps)
    cs = (1.0 - ww)*cs_hs + ww*cs_sl
    ct = 3.0*f_c*np.sqrt(dq)*Phi**-0.75
    # no f_c on the pressure term: it cancels the 1/Phi_perp of H-S
    cn = 0.42*10.0**(0.4*(-np.log10(Phi))**0.2)*10.0**delta(CSF, a, b)
    return cs, ct, cn


def cd(Re, Phi, Phi_perp, CSF, p, eps, a=A, b=B, kappa=KAPPA):
    """Drag coefficient of eq. (18) at Reynolds number Re."""
    cs, ct, cn = coefficients(Phi, Phi_perp, CSF, p, eps, a, b, kappa)
    Re = np.asarray(Re, float)
    return cs/Re + ct/np.sqrt(Re) + cn


def silhouette_descriptors(A_mean, P_mean, d_max, d_min, d_mean, alpha):
    """2D descriptors of eq. (3) from three camera views.

    A_mean, P_mean: silhouette area (m^2) and outer perimeter (m),
    averaged over the cameras. d_max, d_min, d_mean: largest, smallest
    and mean of the three maximum extents (m). alpha: mean axis ratio
    of the fitted ellipses.
    """
    d_A = 2.0*np.sqrt(np.asarray(A_mean, float)/np.pi)
    Phi2 = np.minimum(np.pi*d_A/np.asarray(P_mean, float), 1.0)
    Phi_perp2 = d_A/np.asarray(d_max, float)
    CSF2 = alpha*np.asarray(d_mean, float)/np.sqrt(d_max*d_min)
    p2 = np.asarray(d_max, float)/(alpha*np.asarray(d_min, float))
    return dict(Phi2=Phi2, Phi_perp2=Phi_perp2, CSF2=CSF2, p2=p2,
                eps2=1.0 - Phi_perp2**2, d_spread=d_max/d_min)


def cd_2d(Re, Phi2, Phi_perp2, CSF2, p2, eps2, d_spread, a=A, b=B,
          kappa=KAPPA):
    """SR-2D: eq. (18) on silhouette inputs, with the scaffold of eq. (16).

    C_D is referenced to the mean silhouette area and Re to d_max. The
    constants are those of SR-3D, not refitted.
    """
    Phi2, Phi_perp2, eps2 = (np.asarray(x, float) for x in (Phi2,
                                                            Phi_perp2, eps2))
    A_r2 = 1.0 - eps2
    dq = 1.0/Phi_perp2                   # d_max/d_A; f_c = 1 in 2D
    cs_hs = dq*(8.0/np.sqrt(Phi_perp2) + 16.0/np.sqrt(Phi2))
    cs_sl = 32.0/(A_r2*(np.log(2.0*np.asarray(p2, float)) + 0.146))
    ww = kappa*w(p2, eps2, d_spread)
    cs = (1.0 - ww)*cs_hs + ww*cs_sl
    ct = 3.0*np.sqrt(dq)*Phi2**-0.75
    # here the 1/Phi_perp of H-S stays: Phi_perp2 is a ratio of lengths
    cn = 0.42*10.0**(0.4*(-np.log10(Phi2))**0.2)/Phi_perp2 \
        * 10.0**delta(CSF2, a, b)
    Re = np.asarray(Re, float)
    return cs/Re + ct/np.sqrt(Re) + cn
