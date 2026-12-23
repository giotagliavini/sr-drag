#!/usr/bin/env python3
"""Two diagnostics of the silhouette law (Part 2).

Vertical anisotropy. A horizontal camera measures the projection on a
vertical plane; the drag is set by the projection on a horizontal plane,
normal to the flow. The two coincide only for a quasi-isotropic or randomly
oriented particle. For a plate falling face down they are as
different as they can be: the camera sees D x t, the flow sees
pi D^2/4.

The ratio that measures this is already in the frame,

    psi = A_p / A_cam

with A_p the flow-facing projected area used by Part 1 and A_cam the
mean silhouette area over the three cameras. psi is about 1 for an
isotropic particle and large for a plate seen edge-on. If this is the
mechanism, psi should predict the cost of going to silhouettes across the
27 families, where the across-camera spread (horizontal anisotropy) did not.

Size trend. In the laboratory H-W has a roughly constant mass bias; in the
field it has an exponent deficit. A constant bias cannot produce an
exponent deficit, so the link must be a size trend in the laboratory
residual. Regressing ln(Cd_pred/Cd_obs) on ln d_max gives a slope
beta; since the retrieved mass is proportional to Cd_pred, the
fitted field exponent should be b_true + beta. The difference
between two laws' beta should therefore equal the difference
between their field exponents (Table 6), 2.052 - 1.794 = 0.258.

    python src_2D/revision/p2_anisotropy.py

-> results/revision_2026-10-27<TAG>/P2_psi_family.csv
   results/revision_2026-10-27<TAG>/P2_size_trend.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))

# P1_TAG reads tagged Part 1 results and writes tagged outputs, so a
# rerun cannot overwrite the baseline.
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
sys.path.insert(0, HERE)
import p1_hs as H                                        # noqa: E402
from p2_lab import SR2D, SCAF, HW, load, preds           # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)


def head(t):
    print(f'\n{"="*72}\n{t}\n{"="*72}')


def clean(f):
    return (str(f).split(':', 1)[1].replace('mct_snowflake_', 'mct_')
            .replace('_closed', '').replace('phasefield_', 'pf_')
            .replace('_final', ''))


def main():
    d_all, d, folds, a, b = load()
    per = preds(d, a, b, folds)

    # psi = flow-facing area / side-view area
    head('B2. psi = A_p / A_cam, the vertical anisotropy')
    print('A_p is the flow-facing projected area Part 1 uses;')
    print('A_cam = A_obs is the mean silhouette area of the cameras.')
    d3 = H.load()
    d3 = d3[d3.group.isin(set(d.group))]
    Ap = (d3.area_ratio.values*np.pi/4*d3.D.values**2)
    ap = pd.DataFrame(dict(group=d3.group.values, A_p=Ap)
                      ).groupby('group').A_p.median()
    ac = d.groupby('group').A_obs.median()
    # A_cam is in physical units already (A_obs); A_p likewise
    psi = (ap/ac).rename('psi')
    fam = d.groupby('group').family.first()
    camp = d.groupby('group').campaign.first()
    t = pd.concat([psi, fam, camp], axis=1).dropna()
    g = t.groupby('family').agg(psi=('psi', 'median'),
                                campaign=('campaign', 'first'),
                                n=('psi', 'size')).reset_index()
    g['family'] = g.family.map(clean)

    pf = pd.read_csv(os.path.join(OUT, 'P2_per_family.csv'))
    m = g.merge(pf[['family', 'speed_cost', 'speed2D', 'speed3D',
                    'drag2D', 'drag3D']], on='family', how='inner')
    m['drag_cost'] = m.drag2D - m.drag3D
    m = m.sort_values('psi')
    pd.set_option('display.width', 220)
    print(m.to_string(index=False, float_format=lambda x: f'{x:8.2f}'))
    m.to_csv(os.path.join(OUT, 'P2_psi_family.csv'), index=False)
    for q in ('speed_cost', 'drag_cost'):
        r = stats.spearmanr(m.psi, m[q])
        rl = stats.spearmanr(np.log(m.psi), m[q])
        print(f'\nSpearman psi vs {q}: rho = {r.statistic:+.3f} '
              f'(p = {r.pvalue:.4f}, n = {len(m)})')
        print(f'  on log psi:            rho = {rl.statistic:+.3f} '
              f'(p = {rl.pvalue:.4f})')
    print('\ncompare: the across-camera spread gave rho = -0.38, and')
    print('the 3D error +0.05, neither of which predicted the cost.')
    print('\nthe three groups the review asks about:')
    for k in ('Agg', 'R', 'Agg15-30', 'Agg30-45', 'Agg45-60'):
        q = m[m.family.str.fullmatch(k, case=False)]
        if len(q):
            r = q.iloc[0]
            print(f'  {r.family:12s} {r.campaign:10s} psi {r.psi:6.2f} '
                  f'cost_v {r.speed_cost:+6.1f}')

    # size trend of the laboratory residual
    head('B3. slope of ln(Cd_pred/Cd_obs) against ln d_max, held out')
    print('m_retrieved is proportional to Cd_pred, so a slope beta')
    print('shifts a fitted field exponent by beta.\n')
    co, D = d.Cd_obs.values, d.D_obs.values
    rows = []
    for sub, mask in (('all', np.ones(len(d), bool)),
                      ('snow (TRAIL + Kobschall)',
                       (d.campaign != 'Tatsii').values),
                      ('Kobschall', (d.campaign == 'Kobschall').values),
                      ('TRAIL', (d.campaign == 'TRAIL').values)):
        for n in (SR2D, SCAF, HW):
            sl = []
            for _, mm, p in per:
                k = mm & mask
                if k.sum() < 20:
                    continue
                y = np.log(np.clip(p[n][0][k]/co[k], 1e-12, None))
                x = np.log(D[k])
                sl.append(np.polyfit(x, y, 1)[0])
            if sl:
                rows.append(dict(subset=sub, law=n, n_reps=len(sl),
                                 beta=np.mean(sl),
                                 sd=np.std(sl, ddof=1)))
    tt = pd.DataFrame(rows)
    print(tt.to_string(index=False, float_format=lambda x: f'{x:8.3f}'))
    tt.to_csv(os.path.join(OUT, 'P2_size_trend.csv'), index=False)
    print('\nthe prediction to check: beta(SR-2D) - beta(H-W) should')
    print('equal the field exponent gap, 2.0519 - 1.7940 = +0.258')
    for sub in tt.subset.unique():
        q = tt[tt.subset == sub].set_index('law')
        if SR2D in q.index and HW in q.index:
            dd = q.loc[SR2D].beta - q.loc[HW].beta
            print(f'  {sub:26s} measured {dd:+.3f}  '
                  f'({"matches" if abs(dd - 0.258) < 0.12 else "does NOT match"})')


if __name__ == '__main__':
    main()
