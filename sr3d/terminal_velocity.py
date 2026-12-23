"""Terminal velocity from the Best number: solve C_D(Re) Re^2 = X for Re."""
import numpy as np

from . import correlation as C

G = 9.81


def best_number(rho_s, rho_f, nu, V, D_max, A_p, g=G):
    """Best number X of eq. (2); SI units throughout."""
    return 2.0*abs(rho_s - rho_f)*g*V*D_max**2/(rho_f*nu**2*A_p)


def reynolds(X, cd_of_re, lo=1e-4, hi=1e7, n=100):
    """Re at which cd_of_re(Re) * Re^2 = X.

    C_D Re^2 increases with Re for eq. (18) (condition (ii)), so the
    root is unique; bisection in log Re, vectorised over X.
    """
    X = np.asarray(X, float)
    lo, hi = np.full(X.shape, lo), np.full(X.shape, hi)
    for _ in range(n):
        m = np.sqrt(lo*hi)
        below = cd_of_re(m)*m*m < X
        lo, hi = np.where(below, m, lo), np.where(below, hi, m)
    return np.sqrt(lo*hi)


def vt(X, nu, D_max, Phi, Phi_perp, CSF, p, eps, **kw):
    """Terminal velocity (m/s) of SR-3D for Best number X."""
    re = reynolds(X, lambda R: C.cd(R, Phi, Phi_perp, CSF, p, eps, **kw))
    return re*nu/D_max


def vt_2d(X, nu, d_max, Phi2, Phi_perp2, CSF2, p2, eps2, d_spread, **kw):
    """Terminal velocity (m/s) of SR-2D; X built on the silhouette area."""
    re = reynolds(X, lambda R: C.cd_2d(R, Phi2, Phi_perp2, CSF2, p2, eps2,
                                       d_spread, **kw))
    return re*nu/d_max
