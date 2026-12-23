#!/usr/bin/env python3
"""Apply SR-2D, eq. (18) with silhouette inputs and nothing refitted, to the
MASCDB field flakes. load() and law() serve the field scripts (Fig. 8,
Table 6); main() writes a deployment summary.

    Cd = (8/sqrt(Pp) + 16/sqrt(Ph))/Re_dA
       + 3/(sqrt(Re_dA) Ph^0.75)
       + 0.42*10^(0.4(-log10 Ph)^0.2)/Pp * 10^delta(csf2)

    d_A = 2 sqrt(A/pi)   Ph = pi d_A/perim   Pp = d_A/Dmax
    csf2 = alpha * Dmax_mean/sqrt(Dmax_max * Dmax_min)
    Re_dA = Re * d_A/Dmax,  Cd on A (camera mean), Re on max-cam Dmax
    + slender blend gated on alpha*elong, eps2, D_spread (p3_slots)

This is not a validation: MASCDB has no measured mass, and gan3d_mass is
itself a retrieval. The check is whether the law gives physical numbers at
scale and how it sits against independent anchors (solid-ice density
bound, Rees m-D, GAN-3D).

Filters: quality >= 9, wind < 5 m/s, fall speed in (0.05, 5) m/s, no
blowing snow, Re > 10. Deployment is further restricted to flakes whose
perimeter is meaningful:

    Phi_2 < 1        the isoperimetric bound: a measured Phi_2 >= 1 is
                     geometrically impossible and marks a failed
                     perimeter (a documented small-object limitation
                     of MATLAB regionprops' pixel-centre perimeter,
                     which MASCDB inherits via Praz et al. 2017 -
                     27.8 % of single-camera outlines violate it)
    Dmax >= 1.2 mm   (35 px at 33 um): size-matched emulation on our
                     silhouettes puts the retrieved-mass bias at -14 %
                     for 0.5 mm flakes, -3 % at 1.2 mm, 0 % at 3.5 mm.
                     The cut sits where the bias falls below the law's
                     other systematics. Fall speed is insensitive
                     (<= 1 pp at every size).

Like Re > 10, this is a validity limit of the instrument chain, not a
correction of MASCDB; the remaining <= 3 % mass bias is a known
systematic.

    python src_2D/p3_mascdb.py   ->  results_2D_armB<TAG>/mascdb/
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(HERE)

# P1_TAG reads tagged Part 1 results and writes tagged outputs, so a
# rerun cannot overwrite the baseline.
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(P, 'src'))
import p1_law

SRC = os.path.join(P, 'MASCDB')
OUT = os.path.join(P, 'results_2D_armB' + _TAG, 'mascdb')
G = 9.81
RE_MIN = 10.0
PX = 33e-6                               # MASC pixel pitch [m]
DMAX_MIN_PX = 35                         # validity: >= 1.2 mm
# Constants of eq. (18), never refitted; read from final.json rather than
# retyped so they cannot drift from the fitted law.
with open(os.path.join(P, 'results', 'p1_hs' + _TAG, 'final.json')) as _f:
    _p1 = json.load(_f)
A_P1, B_P1 = float(_p1['a']), float(_p1['b'])


def load(require_mass=False):
    t = pd.read_parquet(os.path.join(SRC, 'MASCdb_triplet.parquet'))
    if 'flake_fallspeed' in t.columns:
        t = t.rename(columns={'flake_fallspeed': 'fallspeed'})
    keep = ((t.env_FF < 5) & (t.flake_quality_xhi >= 9)
            & t.fallspeed.between(0.05, 5, inclusive='neither')
            & (t.bs_precip_class_name != 'blowing_snow'))
    if require_mass:
        keep &= t.gan3d_mass.notna()
    t = t[keep].set_index('flake_id')
    cols = ['flake_id', 'area', 'perim', 'Dmax', 'ell_fit_a_r']
    cams = [pd.read_parquet(os.path.join(SRC, f'MASCdb_cam{k}.parquet'),
                            columns=cols).set_index('flake_id')
            for k in (0, 1, 2)]
    cat = lambda c: pd.concat([x[c] for x in cams], axis=1)
    t['A_cam'] = cat('area').mean(axis=1)
    t['perim'] = cat('perim').mean(axis=1)
    t['D_ref'] = cat('Dmax').max(axis=1)
    t['D_min'] = cat('Dmax').min(axis=1)
    t['D_mean'] = cat('Dmax').mean(axis=1)
    t['alpha'] = cat('ell_fit_a_r').mean(axis=1)
    return t.dropna(subset=['A_cam', 'perim', 'D_ref', 'D_min',
                            'alpha']).reset_index()


def law(d):
    """SR-2D on each flake, as evaluated on the laboratory frame. Air
    properties from the MASC station T and P; returns Re, the 2D inputs,
    C_D, X and the retrieved mass m_ours [kg]."""
    T = d.env_T.values + 273.15
    p = d.env_P.values*100.0
    rho = p/(287.05*T)
    nu = (1.458e-6*T**1.5/(T + 110.4))/rho
    A, Pm = d.A_cam.values, d.perim.values
    Dx, Dn, Dm = d.D_ref.values, d.D_min.values, d.D_mean.values
    v = d.fallspeed.values
    d_A = 2*np.sqrt(A/np.pi)
    Ph = np.clip(np.pi*d_A/Pm, 1e-4, 1.0)       # Phi_2
    Pp = np.clip(d_A/Dx, 1e-4, 1.0)             # Phi_perp_2
    alpha = d.alpha.values
    csf2 = np.clip(alpha*Dm/np.sqrt(Dx*Dn), 1e-6, None)
    Ar2 = np.clip(A/(np.pi/4*Dx**2), 1e-6, 1.0)
    eps2 = 1.0 - Ar2
    elong2 = Dn/Dx
    Dspread = Dx/np.clip(Dn, 1e-12, None)
    Re = v*Dx/nu
    Re_dA = Re*d_A/Dx
    Dq = Dx/d_A
    cs_hs = Dq*(8/np.sqrt(Pp) + 16/np.sqrt(Ph))
    ct = np.sqrt(Dq)*3.0/Ph**0.75
    newt = 0.42*10**(0.4*(-np.log10(Ph))**0.2)/Pp
    # slender gate + blend, as p3_slots (flat2 = alpha)
    pr = 1.0/np.clip(alpha*elong2, 1e-4, None)
    w = (1.0/(1.0 + np.exp(-3.0*(np.log(pr) - np.log(10.0))))
         / (1.0 + np.exp(-60.0*(eps2 - 0.85)))
         / (1.0 + np.exp(-6.0*(np.log(Dspread) - np.log(1.3)))))
    cs_sl = 32.0/(Ar2*(np.log(2.0*pr) + 0.146))
    cs = (1 - w)*cs_hs + w*cs_sl
    g = p1_law.eval2({'csf2': csf2})
    cd = cs/Re + ct/np.sqrt(Re) + newt*10.0**np.clip(g, -3, 3)
    X = cd*Re**2
    return pd.DataFrame(dict(
        Re=Re, Ar2=Ar2, phi2=Ph, perp2=Pp, csf2=csf2, gate=w,
        Cd=cd, X=X, rho_air=rho, nu=nu,
        m_ours=X*rho*nu**2*A/(2*G*Dx**2)))


def main():
    tb = os.path.join(OUT, 'paper_tables')
    os.makedirs(tb, exist_ok=True)
    n_db = len(pd.read_parquet(os.path.join(SRC, 'MASCdb_triplet.parquet'),
                               columns=['flake_id']))
    dep = load(require_mass=False)
    dep = pd.concat([dep.reset_index(drop=True), law(dep)], axis=1)
    n_q = len(dep)
    dep = dep[dep.Re > RE_MIN].copy()
    n_re = len(dep)
    # perimeter validity domain
    ok = (dep.phi2 < 1.0 - 1e-9) & (dep.D_ref >= DMAX_MIN_PX*PX)
    n_phi = int((dep.phi2 >= 1.0 - 1e-9).sum())
    dep = dep[ok].copy()
    dep['rho_eff'] = dep.m_ours/(np.pi/6*dep.D_ref**3)
    print(f'MASCDB {n_db} flakes; {n_q} pass quality; {n_re} above '
          f'Re = {RE_MIN:g}; {len(dep)} in the perimeter-validity '
          f'domain ({100*len(dep)/n_db:.1f} % of the database)')
    print(f'  excluded: {n_phi} with Phi_2 >= 1 (failed perimeter), '
          f'{n_re - len(dep) - 0} total outside domain')
    rows = []
    for q, col, sc in (('retrieved mass (mg)', 'm_ours', 1e6),
                       ('effective density (kg/m^3)', 'rho_eff', 1.0),
                       ('Re', 'Re', 1.0), ('A_r,2D', 'Ar2', 1.0),
                       ('Phi_2', 'phi2', 1.0), ('csf2', 'csf2', 1.0)):
        rows.append(dict(quantity=q,
                         p10=round(float(sc*dep[col].quantile(.1)), 4),
                         median=round(float(sc*dep[col].median()), 4),
                         p90=round(float(sc*dep[col].quantile(.9)), 4)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(tb, 'deployment_summary.csv'), index=False)
    print(); print(t.to_string(index=False))
    ice = (dep.rho_eff > 916.7).mean()
    print(f'\nabove solid-ice density: {100*ice:.2f} % of deployable flakes')
    gate = (dep.gate > 0.5).mean()
    print(f'slender gate fires on {100*gate:.2f} % (field flakes: expect ~0)')

    # comparison subset: GAN-3D cross-retrieval
    cmp_ = load(require_mass=True)
    cmp_ = pd.concat([cmp_.reset_index(drop=True), law(cmp_)], axis=1)
    cmp_ = cmp_[(cmp_.Re > RE_MIN) & (cmp_.phi2 < 1.0 - 1e-9)
                & (cmp_.D_ref >= DMAX_MIN_PX*PX)].copy()
    r = cmp_.m_ours/cmp_.gan3d_mass
    print(f'\nGAN-3D comparison subset (n={len(cmp_)}; SIZE-BIASED, '
          f'see run2 notes):')
    print(f'  m_ours/m_gan3d: p10 {r.quantile(.1):.3f}  '
          f'median {r.median():.3f}  p90 {r.quantile(.9):.3f}')
    pd.DataFrame([dict(n=len(cmp_), p10=round(float(r.quantile(.1)),3),
                       median=round(float(r.median()),3),
                       p90=round(float(r.quantile(.9)),3))]).to_csv(
        os.path.join(tb, 'gan3d_comparison.csv'), index=False)

    # Rees m-D anchor: m = a D^b fit on the deployable set
    m, D = dep.m_ours.values, dep.D_ref.values
    ok = (m > 0) & (D > 0)
    # mg and mm, the units Rees et al. quote
    b, a = np.polyfit(np.log10(D[ok]*1e3), np.log10(m[ok]*1e6), 1)
    print(f'\nm-D power law (mm, mg): m = {10**a:.4f} D^{b:.3f}')
    print('  Rees et al. 2021 (ACP, DEID-weighed, PUBLISHED): all '
          'particles a=0.018 b=2.52;')
    print('  aggregates a=0.011 b=2.17; densely rimed a=0.017 b=2.57; '
          'graupel a=0.047 b=2.73')
    pd.DataFrame([dict(a=round(float(10**a),5), b=round(float(b),3),
                       n=int(ok.sum()))]).to_csv(
        os.path.join(tb, 'mD_anchor.csv'), index=False)
    print(f'\n-> {tb}')


if __name__ == '__main__':
    main()
