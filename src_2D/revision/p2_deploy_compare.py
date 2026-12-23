#!/usr/bin/env python3
"""Mass-size relations retrieved from the same 95450 deployable MASCDB
flakes with SR-2D, the bare 2D scaffold and Heymsfield-Westbrook, each
compared with the weighed DEID relation of Rees et al. (2021) (Table 4,
Table S12).

Rees et al. give m against D_eff, the area-equivalent diameter of the
largest cross-section; it is mapped onto d_max with their D_max =
K D_eff^Q. The exponent is the quantity compared: the prefactor depends
on site, season and riming, and Rees sampled elsewhere than the MASC.

    python src_2D/revision/p2_deploy_compare.py

Writes results/revision_2026-10-27/P2_deploy_compare.csv and
P2_deploy_mD.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20261030)

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))

# P1_TAG isolates a rerun: reads and writes the tagged result folders
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
import p1_law
import p3_mascdb as MD                                   # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
G, RHO_ICE = 9.81, 916.7
# Rees et al. (2021), Table 2, DEID column: m = a_e D_eff^b_e, m in mg,
# D_eff in mm (their graupel row reproduces from their data against
# D_eff, not d_max). D_max = K D_eff^Q is class-specific (their Table 1):
# the aggregate row is 1.16, 1.06, not the ensemble 1.16, 1.04; the
# ensemble exponent would shift the converted exponent by 0.039.
#                     a_e     b_e    K     Q
REES = {'aggregates': (0.014, 2.17, 1.16, 1.06),
        'all':        (0.018, 2.52, 1.16, 1.04)}


def to_dmax(a, b, K, Q):
    """m = a D_eff^b  ->  m = a' d_max^b' using D_max = K D_eff^Q."""
    return a/K**(b/Q), b/Q


def head(t):
    print(f'\n{"="*72}\n{t}\n{"="*72}')


def drag(d, law):
    """C_D at the measured Reynolds number for formulation `law`.

    Returns (C_D, retrieved mass in kg, Re, Phi_2).
    """
    T = d.env_T.values + 273.15
    p = d.env_P.values*100.0
    rho = p/(287.05*T)
    nu = (1.458e-6*T**1.5/(T + 110.4))/rho
    A, Pm = d.A_cam.values, d.perim.values
    Dx, Dn, Dm = d.D_ref.values, d.D_min.values, d.D_mean.values
    v = d.fallspeed.values
    d_A = 2*np.sqrt(A/np.pi)
    Ph = np.clip(np.pi*d_A/Pm, 1e-4, 1.0)
    Pp = np.clip(d_A/Dx, 1e-4, 1.0)
    alpha = d.alpha.values
    csf2 = np.clip(alpha*Dm/np.sqrt(Dx*Dn), 1e-6, None)
    Ar2 = np.clip(A/(np.pi/4*Dx**2), 1e-6, 1.0)
    Re = v*Dx/nu
    if law == 'H-W':
        # invert the published Best-number relation at the measured
        # Re, so all three are compared at the same Re
        d0, C0 = 8.0, 0.35
        s = 2*np.sqrt(Re)/d0
        X = (d0**2*np.sqrt(C0)*(s*s + 2*s)/4.0)**2/np.sqrt(Ar2)
        cd = X/Re**2
    else:
        Dq = Dx/d_A
        cs_hs = Dq*(8/np.sqrt(Pp) + 16/np.sqrt(Ph))
        ct = np.sqrt(Dq)*3.0/Ph**0.75
        newt = 0.42*10**(0.4*(-np.log10(Ph))**0.2)/Pp
        pr = 1.0/np.clip(alpha*(Dn/Dx), 1e-4, None)
        w = (1.0/(1.0 + np.exp(-3.0*(np.log(pr) - np.log(10.0))))
             / (1.0 + np.exp(-60.0*(1.0 - Ar2 - 0.85)))
             / (1.0 + np.exp(-6.0*(np.log(Dx/np.clip(Dn, 1e-12, None))
                                   - np.log(1.3)))))
        cs = (1 - w)*cs_hs + w*32.0/(Ar2*(np.log(2.0*pr) + 0.146))
        g = (p1_law.eval2({'csf2': csf2})
             if law == 'SR-2D' else 0.0)
        cd = cs/Re + ct/np.sqrt(Re) + newt*10.0**np.clip(g, -3, 3)
    # force balance at terminal velocity, the retrieval
    return cd, cd*v**2*A*rho/(2*G), Re, Ph


def main():
    os.makedirs(OUT, exist_ok=True)
    d = MD.load(require_mass=False)
    cd0, m0, Re, Ph = drag(d, 'SR-2D')
    ok = ((Re > MD.RE_MIN) & (Ph < 1.0 - 1e-9)
          & (d.D_ref.values >= MD.DMAX_MIN_PX*MD.PX))
    d = d[ok].reset_index(drop=True)
    print(f'deployable flakes: {len(d)}')

    # sanity: the H-W inversion must undo the published forward form
    cdh, _, Reh, _ = drag(d, 'H-W')
    Xh = cdh*Reh**2
    AR = np.clip(np.asarray(d.A_cam/(np.pi/4*d.D_ref**2)), 1e-6, 1.0)
    d0_, C0_ = 8.0, 0.35
    fwd = (d0_**2/4)*(np.sqrt(1 + 4*np.sqrt(Xh*np.sqrt(AR))
                              / (d0_**2*np.sqrt(C0_))) - 1)**2
    print(f'H-W inversion check, max |Re_fwd/Re - 1|: '
          f'{np.abs(fwd/Reh - 1).max():.2e}')

    head('Three retrievals of the same 95450 flakes')
    rows, md = [], []
    Dmm = d.D_ref.values*1e3
    for law in ('SR-2D', 'scaffold', 'H-W'):
        _, m, _, _ = drag(d, law)
        mmg = m*1e6
        rho_e = m/(np.pi/6*d.D_ref.values**3)
        g_ = (mmg > 0) & np.isfinite(mmg)
        b, a = np.polyfit(np.log10(Dmm[g_]), np.log10(mmg[g_]), 1)
        a = 10**a
        rec = dict(law=law, n=int(g_.sum()), a_mg_mm=a, b=b,
                   rho_median=float(np.median(rho_e)),
                   rho_p90=float(np.percentile(rho_e, 90)),
                   frac_above_ice=100*float((rho_e > RHO_ICE).mean()))
        for nm, (ar, br, K, Q) in REES.items():
            ad, bd = to_dmax(ar, br, K, Q)
            rec[f'db_{nm}'] = b - bd
            for D in (1, 2, 4):
                rec[f'r{D}_{nm}'] = (a*D**b)/(ad*D**bd)
        # Rees used ordinary least squares (their graupel and
        # all-snowflake rows reproduce with it), so OLS is the
        # like-for-like exponent; RMA and binned medians show how much
        # the estimator matters
        lx, ly = np.log10(Dmm[g_]), np.log10(mmg[g_])
        sx, sy = lx.std(), ly.std()
        rec['b_rma'] = np.sign(np.corrcoef(lx, ly)[0, 1])*sy/sx
        ed = np.linspace(lx.min(), lx.max(), 13)
        ib = np.digitize(lx, ed[1:-1])
        bx = np.array([lx[ib == i].mean() for i in range(12)
                       if (ib == i).sum() > 30])
        by = np.array([np.median(ly[ib == i]) for i in range(12)
                       if (ib == i).sum() > 30])
        rec['b_binned'] = np.polyfit(bx, by, 1)[0]
        bs = []
        for _ in range(300):
            j = RNG.integers(0, len(lx), len(lx))
            bs.append(np.polyfit(lx[j], ly[j], 1)[0])
        rec['b_lo'], rec['b_hi'] = np.percentile(bs, [2.5, 97.5])
        rows.append(rec)
        md.append(pd.DataFrame(dict(law=law, D_mm=Dmm, m_mg=mmg,
                                    rho=rho_e)).sample(
                                        min(4000, len(d)),
                                        random_state=1))
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print('\nfitted m = a D^b, mm and mg, against d_max')
    print(t[['law', 'a_mg_mm', 'b', 'db_aggregates', 'db_all']].to_string(
        index=False, float_format=lambda x: f'{x:9.4f}'))
    print('\nrobustness of our exponent: estimator and 95 % bootstrap')
    print(t[['law', 'b', 'b_lo', 'b_hi', 'b_rma', 'b_binned']].to_string(
        index=False, float_format=lambda x: f'{x:9.3f}'))
    print('\nratio to Rees et al. (2021) aggregates, on d_max')
    print(t[['law', 'r1_aggregates', 'r2_aggregates',
             'r4_aggregates']].to_string(
                 index=False, float_format=lambda x: f'{x:9.3f}'))
    print('\neffective density, kg/m^3')
    print(t[['law', 'rho_median', 'rho_p90', 'frac_above_ice']].to_string(
        index=False, float_format=lambda x: f'{x:9.3f}'))
    for nm, q in REES.items():
        ad, bd = to_dmax(*q)
        print(f'\nRees {nm:11s} on d_max (K={q[2]}, Q={q[3]}): '
              f'm = {ad:.5f} d_max^{bd:.4f}')
    t.to_csv(os.path.join(OUT, 'P2_deploy_compare.csv'), index=False)
    pd.concat(md).to_csv(os.path.join(OUT, 'P2_deploy_mD.csv'),
                         index=False)
    return t


if __name__ == '__main__':
    main()
