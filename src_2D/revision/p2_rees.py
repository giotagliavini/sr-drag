#!/usr/bin/env python3
"""Diameter at which the Rees et al. (2021) mass-size curve is compared
with the field retrieval (Table S11).

Rees et al. fit m = 0.018 D_eff^2.52 (mg, mm), D_eff being the
area-equivalent diameter of the largest cross-section on the hot plate,
and give D_max = 1.16 D_eff^1.04. The retrieval works in d_max. The
script compares the curve evaluated directly at d_max ("as coded") with
the one at D_eff = (d_max/1.16)^(1/1.04), and checks that conversion on
MASCDB flakes, where the largest camera area gives D_eff directly.

    python src_2D/revision/p2_rees.py

Writes results/revision_2026-10-27/ITEM1_*.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))

# P1_TAG isolates a rerun: reads and writes the tagged result folders
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
import p3_mascdb as MD                                   # noqa: E402
import p3_turbulence_sensitivity as TS                   # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
TB = os.path.join(P, 'results_2D_armB' + _TAG, 'paper_tables')
REES_A, REES_B = 0.018, 2.52
RHO_ICE = 917.0
K, Q = 1.16, 1.04            # D_max = K * D_eff^Q, in mm


def head(t):
    print(f'\n{"="*72}\n{t}\n{"="*72}')


def d_eff_from_dmax(Dmm):
    return (Dmm/K)**(1.0/Q)


def rees_at_dmax(Dmm):
    """Rees mass (mg) at OUR d_max, converting to their D_eff first."""
    return REES_A*d_eff_from_dmax(Dmm)**REES_B


def main():
    os.makedirs(OUT, exist_ok=True)

    # the deployed flakes, plus the largest cross-section
    base = MD.load(require_mass=False)
    f = pd.concat([base.reset_index(drop=True), MD.law(base)], axis=1)
    keep = ((f.Re > MD.RE_MIN) & (f.phi2 < 1.0 - 1e-9)
            & (f.D_ref >= MD.DMAX_MIN_PX*MD.PX))
    # A_cam is the mean over cameras; Rees's D_eff is from the largest
    # cross-section, so take the maximum of the per-camera areas
    cols = ['flake_id', 'area']
    cams = [pd.read_parquet(os.path.join(MD.SRC, f'MASCdb_cam{k}.parquet'),
                            columns=cols).set_index('flake_id')
            for k in (0, 1, 2)]
    A_max = pd.concat([c.area for c in cams], axis=1).max(axis=1)
    # MD.load ends with reset_index(), so flake_id is a column
    f['A_max'] = base.flake_id.map(A_max).values
    dep = f[keep].copy()
    Dmm = dep.D_ref.values*1e3
    mmg = dep.m_ours.values*1e6
    dA_max_mm = 2*np.sqrt(dep.A_max.values/np.pi)*1e3   # measured D_eff
    dA_conv_mm = d_eff_from_dmax(Dmm)                   # published route
    ok = np.isfinite(dA_max_mm) & (dA_max_mm > 0)

    head('1a  Which diameter the code uses')
    print('LIT in p3_figures.py and rees_ratio in '
          'p3_turbulence_sensitivity.py both evaluate')
    print('    m = 0.018 D^2.52')
    print('at D = our d_max (D_ref, the largest Dmax over the three')
    print('cameras). No D_eff conversion appears anywhere in the tree.')
    print('Rees fit the same relation against D_eff, so as coded the')
    print('two relations are compared at different abscissae.')

    head('1b  The published conversion, tested on our own flakes')
    print('we carry both diameters, so D_max = 1.16 D_eff^1.04 can be '
          'checked directly')
    r = Dmm[ok]/dA_max_mm[ok]
    print(f'  flakes with a measured largest cross-section: {int(ok.sum())}')
    print(f'  d_max / D_eff(measured): median {np.median(r):.4f}, '
          f'5-95 % {np.percentile(r,5):.3f} to {np.percentile(r,95):.3f}')
    pred = K*dA_max_mm[ok]**Q
    print(f'  published conversion predicts d_max to within '
          f'{100*np.median(np.abs(pred/Dmm[ok]-1)):.1f} % (median)')
    b_, a_ = np.polyfit(np.log(dA_max_mm[ok]), np.log(Dmm[ok]), 1)
    print(f'  our own flakes give d_max = {np.exp(a_):.3f} D_eff^{b_:.3f}'
          f'   (published: {K} D_eff^{Q})')
    print(f'  D_eff from the conversion vs measured: median ratio '
          f'{np.median(dA_conv_mm[ok]/dA_max_mm[ok]):.4f}')

    head('1c  Ratios of our relation to Rees, at 1, 2 and 4 mm')
    a_our, b_our, n = TS.fit_mD(dep)
    print(f'our relation (unchanged): m = {a_our:.4f} d_max^{b_our:.3f} '
          f'on {n} flakes')
    rows = []
    for D in (1, 2, 4):
        old = (a_our*D**b_our)/(REES_A*D**REES_B)
        new = (a_our*D**b_our)/rees_at_dmax(D)
        rows.append(dict(D_mm=D, ratio_as_coded=old, ratio_converted=new,
                         D_eff_mm=d_eff_from_dmax(D)))
        print(f'  {D} mm: as coded {old:.4f}   converted {new:.4f}   '
              f'(D_eff = {d_eff_from_dmax(D):.3f} mm)')
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'ITEM1_ratios.csv'),
                              index=False)

    head('1d  Table S5 recomputed with the converted Rees curve')
    rows = []
    for label, k in TS.CASES:
        g = TS.deploy(base, k)
        a_, b_, nn = TS.fit_mD(g)
        rec = dict(case=label, Vp_over_Vt=k, n=nn, a_mg_mm=round(a_, 4),
                   b=round(b_, 3))
        for D in (1, 2, 4):
            rec[f'as_coded_{D}mm'] = round((a_*D**b_)/(REES_A*D**REES_B), 2)
            rec[f'converted_{D}mm'] = round((a_*D**b_)/rees_at_dmax(D), 2)
        rows.append(rec)
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(t.to_string(index=False))
    t.to_csv(os.path.join(OUT, 'ITEM1_tableS5.csv'), index=False)

    head('1e  The best-matching V_p/V_t, with the converted curve')
    Dg = np.linspace(1.2, 5.0, 40)
    out = {}
    for lab, fn in (('as coded', lambda a, b, D: (a*D**b)/(REES_A*D**REES_B)),
                    ('converted', lambda a, b, D: (a*D**b)/rees_at_dmax(D))):
        best, bk = np.inf, None
        for k in np.round(np.arange(0.30, 3.001, 0.01), 2):
            a_, b_, _ = TS.fit_mD(TS.deploy(base, k))
            e = np.sqrt(np.mean(np.log10(fn(a_, b_, Dg))**2))
            if e < best:
                best, bk = e, k
        out[lab] = (bk, best)
        print(f'  {lab:10s} V_p/V_t = {bk:.2f}   residual {best:.4f} decades'
              f'   -> speeds {100*(bk-1):+.1f} % of the measured')
    pd.DataFrame([dict(basis=k, Vp_over_Vt=v[0], rms_log_misfit=v[1])
                  for k, v in out.items()]).to_csv(
        os.path.join(OUT, 'ITEM1_best_Vp.csv'), index=False)

    head('1f  Effective density on the two definitions')
    rows = []
    for lab, D in (('d_max (as reported)', Dmm),
                   ('D_eff via the published conversion', dA_conv_mm),
                   ('D_eff measured, largest cross-section', dA_max_mm)):
        rho = (mmg*1e-6)/(np.pi/6*(D*1e-3)**3)
        g = np.isfinite(rho) & (rho > 0)
        rows.append(dict(definition=lab, n=int(g.sum()),
                         median=np.median(rho[g]),
                         p10=np.percentile(rho[g], 10),
                         p90=np.percentile(rho[g], 90),
                         pct_above_ice=100*(rho[g] > RHO_ICE).mean()))
        print(f'  {lab:38s} median {np.median(rho[g]):8.2f} kg/m3   '
              f'above ice {100*(rho[g] > RHO_ICE).mean():.4f} %')
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'ITEM1_density.csv'),
                              index=False)


if __name__ == '__main__':
    main()


def measured_route():
    """Refit the retrieved relation against the measured D_eff and
    compare it with Rees at equal D_eff, without the 1.16 D_eff^1.04
    conversion. Not called by main().

    Returns (a, b) of m = a D_eff^b, mg and mm.
    """
    base = MD.load(require_mass=False)
    f = pd.concat([base.reset_index(drop=True), MD.law(base)], axis=1)
    cams = [pd.read_parquet(os.path.join(MD.SRC, f'MASCdb_cam{k}.parquet'),
                            columns=['flake_id', 'area']).set_index('flake_id')
            for k in (0, 1, 2)]
    A_max = pd.concat([c.area for c in cams], axis=1).max(axis=1)
    f['A_max'] = base.flake_id.map(A_max).values
    dep = f[(f.Re > MD.RE_MIN) & (f.phi2 < 1.0 - 1e-9)
            & (f.D_ref >= MD.DMAX_MIN_PX*MD.PX)].copy()
    De = 2*np.sqrt(dep.A_max.values/np.pi)*1e3
    m = dep.m_ours.values*1e6
    ok = (De > 0) & (m > 0) & np.isfinite(De)
    b, la = np.polyfit(np.log10(De[ok]), np.log10(m[ok]), 1)
    a = 10**la
    head('1g  Our relation refitted against the MEASURED D_eff')
    print(f'  m = {a:.4f} D_eff^{b:.3f}   on {int(ok.sum())} flakes')
    print(f'  Rees                     m = {REES_A} D_eff^{REES_B}')
    rows = []
    for D in (1, 2, 4):
        r = (a*D**b)/(REES_A*D**REES_B)
        rows.append(dict(D_eff_mm=D, ratio=r))
        print(f'    at D_eff = {D} mm : ratio to Rees {r:.4f}')
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'ITEM1_measured_route.csv'),
                              index=False)
    return a, b
