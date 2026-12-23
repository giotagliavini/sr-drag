#!/usr/bin/env python3
"""Sensitivity of the field mass-size retrieval to the still-air
assumption, which equates the measured speed with the terminal speed.

Donovan et al. (2025, ACP 25:16729) found event-mean ratios Vp/Vt of
0.43 and 0.72 in two turbulent events and 1.19 and 2.55 in two quiet
ones. Their correction cannot be applied: it needs turbulence intensity
from a sonic anemometer (MASCDB has mean wind only) and a shape-density
index that depends on the mass being retrieved. Instead:

  A  rescale the measured speed by each observed ratio, redo the
     retrieval and domain selection, refit m = a D^b;
  B  compare each refit with the weighed relation of Rees et al. (2021)
     and find the uniform ratio that best matches it;
  C  within the retained low-wind set (env_FF < 5, no blowing snow),
     refit by wind quartile: a retrieval that drifts with wind is
     seeing turbulence.

    P1_TAG=<tag> python src_2D/p3_turbulence_sensitivity.py

Writes results_2D_armB<TAG>/paper_tables/turbulence_sensitivity.csv and
turbulence_by_wind.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_mascdb as M

# the law comes through p3_mascdb, so the output follows P1_TAG
_TAG = os.environ.get('P1_TAG', '')
OUT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'results_2D_armB' + _TAG, 'paper_tables')
os.makedirs(OUT, exist_ok=True)

# Rees et al. 2021, ACP 21:14235, all particles, weighed with the DEID
REES_A, REES_B = 0.018, 2.52
D_CMP = (1.0, 2.0, 4.0)                  # mm, where we quote the ratio

CASES = [('turbulent event 1', 0.43), ('turbulent event 2', 0.72),
         ('still air (as reported)', 1.00),
         ('quiet event 1', 1.19), ('quiet event 2', 2.55)]


def deploy(dep, k=1.0):
    """Divide the measured speed by k and re-apply the deployment domain
    of p3_mascdb.main. Only the Reynolds condition moves with k; the
    other two are geometry."""
    d = dep.copy()
    d['fallspeed'] = d.fallspeed.values/k
    f = pd.concat([d.reset_index(drop=True), M.law(d)], axis=1)
    f = f[f.Re > M.RE_MIN]
    return f[(f.phi2 < 1.0 - 1e-9) & (f.D_ref >= M.DMAX_MIN_PX*M.PX)]


def fit_mD(f):
    """m = a D^b in (mg, mm), as p3_mascdb writes mD_anchor.csv."""
    D, m = f.D_ref.values, f.m_ours.values
    ok = (m > 0) & (D > 0)
    b, a = np.polyfit(np.log10(D[ok]*1e3), np.log10(m[ok]*1e6), 1)
    return 10**a, b, int(ok.sum())


# Rees et al. fit against D_eff, the area-equivalent diameter of the
# largest cross-section, with D_max = 1.16 D_eff^1.04 (mm). Our D is
# d_max, so their curve is mapped onto it before comparing.
REES_K, REES_Q = 1.16, 1.04


def rees_at_dmax(D):
    """Rees mass (mg) as a function of OUR d_max (mm)."""
    return REES_A*((D/REES_K)**(1.0/REES_Q))**REES_B


def rees_ratio(a, b, D):
    return (a*D**b)/rees_at_dmax(D)


def main():
    dep = M.load(require_mass=False)
    print(f'deployable pool: {len(dep)} flakes '
          f'(env_FF < 5 and blowing snow already excluded by the '
          f'quality filter)\n')

    # A and B
    print('A/B  speed rescaling, and agreement with weighed masses')
    print(f'  {"assumed Vp/Vt":26s} {"n":>7s} {"a":>7s} {"b":>6s}'
          + ''.join(f'{f"m/Rees@{d:g}mm":>14s}' for d in D_CMP))
    rows = []
    for label, k in CASES:
        f = deploy(dep, k)
        a, b, n = fit_mD(f)
        rr = [rees_ratio(a, b, D) for D in D_CMP]
        rows.append(dict(case=label, Vp_over_Vt=k, n_deployable=n,
                         a_mg_mm=round(a, 4), b=round(b, 3),
                         median_mass_mg=round(
                             float(np.nanmedian(f.m_ours))*1e6, 4),
                         **{f'ratio_to_Rees_{D:g}mm': round(r, 2)
                            for D, r in zip(D_CMP, rr)}))
        print(f'  {label:26s} {n:7d} {a:7.4f} {b:6.3f}'
              + ''.join(f'{r:14.2f}' for r in rr))
    pd.DataFrame(rows).to_csv(
        os.path.join(OUT, 'turbulence_sensitivity.csv'), index=False)

    # which uniform ratio best reconciles the retrieval with Rees?
    grid = np.linspace(0.4, 2.6, 45)
    Dg = np.linspace(1.2, 5.0, 40)
    best, bestk = np.inf, None
    for k in grid:
        a, b, _ = fit_mD(deploy(dep, k))
        err = np.sqrt(np.mean(np.log10(rees_ratio(a, b, Dg))**2))
        if err < best:
            best, bestk = err, k
    print(f'\n  the uniform Vp/Vt that best reconciles the retrieval '
          f'with Rees et al. over 1.2-5 mm is {bestk:.2f} '
          f'(residual {best:.3f} decades)')

    # C
    print('\nC  within the retained low-wind set, split by wind')
    f = deploy(dep, 1.0)
    q = f.env_FF.quantile([0, .25, .5, .75, 1.0]).values
    print(f'  env_FF quartile edges (archive units, undocumented): '
          f'{np.round(q, 2)}')
    wrows = []
    for i in range(4):
        lo, hi = q[i], q[i+1]
        s = f[(f.env_FF >= lo) & (f.env_FF <= hi)] if i == 3 else \
            f[(f.env_FF >= lo) & (f.env_FF < hi)]
        a, b, n = fit_mD(s)
        wrows.append(dict(quartile=f'Q{i+1}', ff_lo=round(float(lo), 2),
                          ff_hi=round(float(hi), 2), n=n,
                          a_mg_mm=round(a, 4), b=round(b, 3),
                          median_mass_mg=round(
                              float(np.nanmedian(s.m_ours))*1e6, 4),
                          median_fallspeed=round(
                              float(np.nanmedian(s.fallspeed)), 3),
                          ratio_to_Rees_2mm=round(rees_ratio(a, b, 2.0), 2)))
        print(f'  Q{i+1} env_FF {lo:4.1f}-{hi:4.1f}  n {n:6d}  '
              f'a {a:7.4f}  b {b:6.3f}  '
              f'median m {wrows[-1]["median_mass_mg"]:7.4f} mg  '
              f'v {wrows[-1]["median_fallspeed"]:.2f}')
    w = pd.DataFrame(wrows)
    w.to_csv(os.path.join(OUT, 'turbulence_by_wind.csv'), index=False)
    print(f'\n  across wind quartiles: a spans '
          f'{w.a_mg_mm.min():.4f}-{w.a_mg_mm.max():.4f} '
          f'({w.a_mg_mm.max()/w.a_mg_mm.min():.2f}x), '
          f'b spans {w.b.min():.3f}-{w.b.max():.3f}')
    print(f'  for comparison, the speed rescalings above move a by '
          f'{max(r["a_mg_mm"] for r in rows)/min(r["a_mg_mm"] for r in rows):.1f}x')
    print(f'\n-> {OUT}/turbulence_sensitivity.csv, turbulence_by_wind.csv')


if __name__ == '__main__':
    main()
