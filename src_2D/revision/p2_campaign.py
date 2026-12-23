#!/usr/bin/env python3
"""Part 2 errors per campaign (dataset) for SR-2D, the bare scaffold, H-W
and M-W, held out on the 20 Part 1 family folds.

A silhouette law is used in two ways in the field, each using a different
half of the law, so both are reported.

  retrieval (a disdrometer or a MASC):  the speed is measured and the
      mass is unknown. From the force balance at terminal velocity,
          m = rho_f Cd v^2 A / (2 g),
      so with v and A observed the retrieved mass is proportional to
      the predicted drag, and
          m_pred / m_obs  =  Cd_pred / Cd_obs  =  r_D   exactly.
      The population quantity is the total retrieved mass,
          Mm = sum(m_i r_D,i) / sum(m_i),
      which is the ice water content of the sampled volume, and with
      the measured speeds also the snowfall rate.

  sedimentation (a model):  the mass is known and the speed is not.
      The population quantity is the mass-weighted fall speed,
          Vm = sum(m_i v_i) / sum(m_i).

Both weights are the particle mass. Within one campaign the print
material is fixed, so m is exactly proportional to d_eq^3 and no
density enters. Across campaigns the fluid differs by three orders
of magnitude, so nothing is pooled.

Four levels are reported per campaign: the per-flake error in drag
and in speed, and the two population errors above.

    python src_2D/revision/p2_campaign.py

-> results/revision_2026-10-27<TAG>/P2_campaign_full.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))

# P1_TAG reads tagged Part 1 results and writes tagged outputs, so a
# rerun cannot overwrite the baseline.
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
sys.path.insert(0, HERE)
import p1_hs as H                                        # noqa: E402
from p2_lab import SR2D, SCAF, HW, MW, load, preds       # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
# MW is M-W driven by the same silhouette inputs, with d_A in place of
# the volume-equivalent diameter
LAWS = [SR2D, SCAF, HW, MW]
CAMP = [('Kobschall', 'aggregates'), ('TRAIL', 'pristine habits'),
        ('Tatsii', 'fibres')]


def head(t):
    print(f'\n{"="*72}\n{t}\n{"="*72}')


def main():
    os.makedirs(OUT, exist_ok=True)
    d_all, d, folds, a, b = load()
    per = preds(d, a, b, folds)
    vo, co = d.v.values, d.Cd_obs.values
    w = d.d_eq.values**3                     # particle mass, up to rho_s

    head('Per campaign, held out on the 20 folds')
    print('weight for the population rows is d_eq^3, the particle mass')
    print('within a campaign. Mm is the total retrieved mass, Vm the')
    print('mass-weighted fall speed.\n')
    rows = []
    for c, _ in CAMP:
        cm = (d.campaign == c).values
        for n in LAWS:
            e = {k: [] for k in ('cd1', 'v1', 'Mm', 'Vm',
                                 'Mm_r', 'Vm_r', 'R')}
            for _, m, p in per:
                k = m & cm
                if k.sum() < 5:
                    continue
                cdp, vp = p[n][0][k], p[n][1][k]
                e['cd1'].append(H.mape(cdp, co[k]))
                e['v1'].append(H.mape(vp, vo[k]))
                rD = cdp/co[k]
                ww = w[k]
                mm = (ww*rD).sum()/ww.sum()              # total mass
                vm = (ww*vp).sum()/(ww*vo[k]).sum()      # mass-wtd speed
                # snowfall rate: retrieved mass carried at the
                # measured speed, as a disdrometer reports it
                rr = (ww*rD*vo[k]).sum()/(ww*vo[k]).sum()
                e['Mm_r'].append(mm); e['Vm_r'].append(vm)
                e['Mm'].append(100*abs(mm - 1))
                e['Vm'].append(100*abs(vm - 1))
                e['R'].append(100*abs(rr - 1))
            rows.append(dict(
                campaign=c, law=n, n_reps=len(e['Vm']),
                drag_flake=np.mean(e['cd1']), speed_flake=np.mean(e['v1']),
                Mm_err=np.mean(e['Mm']), Vm_err=np.mean(e['Vm']),
                R_err=np.mean(e['R']),
                Mm_ratio=np.mean(e['Mm_r']), Vm_ratio=np.mean(e['Vm_r']),
                Vm_sd=np.std(e['Vm'], ddof=1), Mm_sd=np.std(e['Mm'], ddof=1),
                # spread over the splits, for error bars in the figures
                drag_flake_sd=np.std(e['cd1'], ddof=1),
                speed_flake_sd=np.std(e['v1'], ddof=1),
                R_sd=np.std(e['R'], ddof=1)))
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(t[['campaign', 'law', 'n_reps', 'drag_flake', 'speed_flake',
             'Mm_err', 'Vm_err', 'R_err']].to_string(
                 index=False, float_format=lambda x: f'{x:8.2f}'))
    print('\nbias of the two population quantities (1 = unbiased)')
    print(t[['campaign', 'law', 'Mm_ratio', 'Vm_ratio']].to_string(
        index=False, float_format=lambda x: f'{x:8.3f}'))
    t.to_csv(os.path.join(OUT, 'P2_campaign_full.csv'), index=False)

    head('The same four levels pooled over all campaigns, for scale')
    for n in LAWS:
        q = [[], []]
        for _, m, p in per:
            q[0].append(H.mape(p[n][0][m], co[m]))
            q[1].append(H.mape(p[n][1][m], vo[m]))
        print(f'  {n:20s} per-flake drag {np.mean(q[0]):6.1f} %   '
              f'per-flake speed {np.mean(q[1]):6.1f} %')
    print('\n(no pooled population row: the weight is not comparable')
    print(' across fluids, see the docstring)')
    return t


if __name__ == '__main__':
    main()
