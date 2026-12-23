#!/usr/bin/env python3
"""Separates the two input substitutions that cost M-W its accuracy on
silhouettes. Driving McCorquodale & Westbrook (2021) by silhouettes
replaces the volume-equivalent diameter d_eq (in its Re and Best number)
by d_A = 2 sqrt(A_cam/pi), and its area ratio A_r (projection normal to
the flow) by the side-view A_r,2. main() runs the intermediate case:

  variant        diameter in Re_d, Be_d      area ratio
  full 2D        d_A                         A_r,2   (as in Table 3)
  mass d_eq      d_eq = (6V/pi)^(1/3)        A_r,2   (here)
  own 3D         d_eq                        A_r

d_eq is built by p3_frame.py from the measured volume. Nothing is
refitted; the protocol is that of Table 3 (Re_obs > 10, the same 20
held-out family sets, the five columns as p2_campaign computes them).
main() feeds no number in the paper; table_s4a_rows() writes the M-W
rows of the supplementary Part 2 table.

    P1_TAG=<tag> python src_2D/revision/p2_mw_split.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
sys.path.insert(0, HERE)
import drag_correlations as DC                           # noqa: E402
import p1_hs as H                                        # noqa: E402
from p2_lab import load, preds, SR2D                     # noqa: E402

CAMP = ['TRAIL', 'Kobschall', 'Tatsii']


def mw_with(d, length):
    """M-W as published, with `length` in place of d_eq and A_r,2."""
    dq = length/d.D_obs.values
    AR = np.clip(d.Ar2.values, 1e-6, 1.0)
    plate = d.plate.values.astype(bool)
    cd = DC.cd_mccorquodale_westbrook(d.Re_obs.values*dq, AR, plate)
    Re_d = DC.re_mccorquodale_westbrook(d.X_obs.values*dq**2, AR, plate)
    return cd, Re_d*d.nu.values/length


def five(d, per, cd, v, camp):
    """The five columns of Table 3, as p2_campaign computes them."""
    vo, co = d.v.values, d.Cd_obs.values
    w = d.d_eq.values**3                     # particle mass, up to rho_s
    cm = (d.campaign == camp).values
    e = {k: [] for k in ('cd1', 'v1', 'Mm', 'Vm', 'R')}
    for _, m, _p in per:
        k = m & cm
        if k.sum() < 5:
            continue
        rD = cd[k]/co[k]
        ww = w[k]
        e['cd1'].append(H.mape(cd[k], co[k]))
        e['v1'].append(H.mape(v[k], vo[k]))
        mm = (ww*rD).sum()/ww.sum()
        vm = (ww*v[k]).sum()/(ww*vo[k]).sum()
        rr = (ww*rD*vo[k]).sum()/(ww*vo[k]).sum()
        e['Mm'].append(100*abs(mm - 1))
        e['Vm'].append(100*abs(vm - 1))
        e['R'].append(100*abs(rr - 1))
    return {k: float(np.mean(x)) for k, x in e.items()}, len(e['cd1'])


def main():
    d_all, d, folds, a, b = load()
    per = preds(d, a, b, folds)
    VAR = [('full 2D  (d_A, A_r,2)', d.d_A.values),
           ('mass d_eq (d_eq, A_r,2)', d.d_eq.values)]
    print('M-W on the Part 2 protocol: Re_obs > 10, the same 20 family '
          'sets,\nno constant refitted, target Cd_obs.\n')
    print(f'{"dataset":11s} {"variant":26s} {"reps":>5s} {"C_D":>7s} '
          f'{"v_t":>7s} {"mass":>7s} {"V_m":>7s} {"rate":>7s}')
    rows = []
    for c in CAMP:
        for lab, L in VAR:
            cd, v = mw_with(d, L)
            r, n = five(d, per, cd, v, c)
            rows.append(dict(campaign=c, variant=lab, n_reps=n, **r))
            print(f'{c:11s} {lab:26s} {n:5d} {r["cd1"]:7.1f} '
                  f'{r["v1"]:7.1f} {r["Mm"]:7.1f} {r["Vm"]:7.1f} '
                  f'{r["R"]:7.1f}')
        # SR-2D on the same runs, for scale
        p0 = per[0][2][SR2D]
        r, n = five(d, per, p0[0], p0[1], c)
        print(f'{"":11s} {"SR-2D, for scale":26s} {n:5d} {r["cd1"]:7.1f} '
              f'{r["v1"]:7.1f} {r["Mm"]:7.1f} {r["Vm"]:7.1f} '
              f'{r["R"]:7.1f}')
        print()
    t = pd.DataFrame(rows)
    out = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG,
                       'P2_mw_input_split.csv')
    t.to_csv(out, index=False)
    print(f'-> {out}')


# the five rows of the M-W block of the supplementary Part 2 table
ORD6 = ['TRAIL', 'Kobschall', 'Tatsii']


def _held(d, per, cd, v, camp, cdcol, vcol, mask=None):
    co, vo = d[cdcol].values, d[vcol].values
    cm = (d.campaign == camp).values
    if mask is not None:
        cm = cm & mask
    dr, sp = [], []
    for _, m, _p in per:
        k = m & cm
        if k.sum() < 5:
            continue
        dr.append(H.mape(cd[k], co[k]))
        sp.append(H.mape(v[k], vo[k]))
    return ((np.mean(dr), np.mean(sp)) if dr else (np.nan, np.nan))


def table_s4a_rows():
    """M-W block of the supplementary Part 2 table, v_t then C_D,
    TRAIL / Köbschall / Tatsii; writes P2_mw_rows_tabS4a.csv."""
    d_all, d, folds, a, b = load()
    per = preds(d, a, b, folds)
    # 3D area ratio per run, from columns of the Part 2 frame so the run
    # set stays that of Table 3: crosswise_sph = (pi/4 d_eq^2)/A_p, so
    # area_ratio = (d_eq/D)^2/crosswise_sph (equal to
    # pooled_frame.area_ratio to 1e-12)
    Ar3 = (d.d_eq.values/d.D.values)**2/d.crosswise_sph.values

    def mw(length, AR, Re, X, Dmax):
        # Dmax must match the convention of Re and X: the 3D D for the
        # own-inputs row, D_obs for the silhouette rows
        dq = length/Dmax
        plate = d.plate.values.astype(bool)
        cd = DC.cd_mccorquodale_westbrook(Re*dq, AR, plate)
        Re_d = DC.re_mccorquodale_westbrook(X*dq**2, AR, plate)
        return cd, Re_d*d.nu.values/length

    AR2 = np.clip(d.Ar2.values, 1e-6, 1.0)
    Re_e = d.Re_obs.values*(d.d_A.values/d.D_obs.values)
    inr = ((Re_e >= 1.0) & (Re_e <= 1e3)
           & (d.Ar2.values >= 0.2) & (d.Ar2.values <= 0.83))
    cd_own, v_own = mw(d.d_eq.values, np.clip(Ar3, 1e-6, 1.0),
                       d.Re.values, d.X.values, d.D.values)
    cd_deq, v_deq = mw(d.d_eq.values, AR2, d.Re_obs.values,
                       d.X_obs.values, d.D_obs.values)
    cd_dA, v_dA = mw(d.d_A.values, AR2, d.Re_obs.values,
                     d.X_obs.values, d.D_obs.values)
    sr = per[0][2][SR2D]
    ROWS = [('own inputs', cd_own, v_own, 'Cd', None),
            ('d_eq and Ar2', cd_deq, v_deq, 'Cd_obs', None),
            ('d_A and Ar2', cd_dA, v_dA, 'Cd_obs', None),
            ('d_A and Ar2, inside range', cd_dA, v_dA, 'Cd_obs', inr),
            ('SR-2D on those runs', sr[0], sr[1], 'Cd_obs', inr)]
    out = []
    for lab, cd, v, cdcol, msk in ROWS:
        rec = dict(row=lab)
        for c in ORD6:
            dd, vv = _held(d, per, cd, v, c, cdcol, 'v', msk)
            rec[f'{c}_cd'] = dd
            rec[f'{c}_vt'] = vv
        out.append(rec)
    t = pd.DataFrame(out)
    p = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG,
                     'P2_mw_rows_tabS4a.csv')
    t.to_csv(p, index=False)
    print('\nM-W block of Table S4a (v_t then C_D, '
          'TRAIL / Koebschall / Tatsii):')
    for r in out:
        print(f"  {r['row']:28s} "
              + ' '.join(f'{r[f"{c}_vt"]:6.1f}' for c in ORD6) + '  |  '
              + ' '.join(f'{r[f"{c}_cd"]:6.1f}' for c in ORD6))
    print(f'-> {p}')
    return t


if __name__ == '__main__':
    main()
    table_s4a_rows()
