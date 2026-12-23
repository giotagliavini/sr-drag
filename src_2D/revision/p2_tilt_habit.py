#!/usr/bin/env python3
"""Part 2 errors on broadside against tilted silhouettes (Table S6), and
TRAIL split by habit, written as D_tilt_vs_broadside.csv and
B6_habit_table.csv.

Both views use p2_lab.preds on the same folds with the Part 1 constants
fixed; they differ only in the silhouette frame read:

  broadside  results_2D_armB<TAG>/p3_frame.csv
  tilted     results_2D_armB<TAG>/p3_frame_masctilt.csv (one inclination
             per particle, drawn from the TRAIL distribution, seed
             20260925)

Blocks: the three campaigns, then TRAIL split into the plate-like
families of Table 1 and the rest (rosettes, column-like, aggregates).
Per block and formulation: MAPE of C_D and v_t, population errors in
total mass, mass-weighted fall speed and snowfall rate, and the signed
mass and V_m ratios, so that biases of opposite sign that cancel between
habits are visible.

    P1_TAG=<tag> python src_2D/revision/p2_tilt_habit.py

Writes to results/revision_2026-10-27<TAG>/.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
# P1_TAG selects the Part 1 results read and suffixes the outputs
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
sys.path.insert(0, HERE)
import p1_hs as H                                        # noqa: E402
from p2_lab import SR2D, SCAF, HW, load, preds, with_habit  # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
ARM = os.path.join(P, 'results_2D_armB' + _TAG)
LAWS = [SR2D, SCAF, HW]

# plate-like families of Table 1, spelled as in the frame (pf_1 is
# phasefield_1_final) and prefixed by the campaign
PLATE = ['TRAIL:' + f for f in
         ['BBP', 'CD', 'D', 'D1', 'DP', 'F', 'HP', 'PB', 'PD', 'S',
          'Wang_BBP', 'Wang_S', 'phasefield_1_final',
          'phasefield_5_final', 'phasefield_7_final']]


def blocks(d):
    """(label, boolean mask) for every row block of the two tables."""
    camp = d.campaign.values
    fam = d.family.values
    out = [('TRAIL', camp == 'TRAIL'),
           ('Kobschall', camp == 'Kobschall'),
           ('Tatsii', camp == 'Tatsii')]
    plate = (camp == 'TRAIL') & np.isin(fam, PLATE)
    assert plate.sum() > 0, 'no plate-like family matched: check the ' \
        'family spelling in the frame against PLATE'
    out += [('TRAIL plate-like', plate),
            ('TRAIL rosette/column/aggregate',
             (camp == 'TRAIL') & ~plate)]
    return out


def score(d, per, mask):
    """Per-formulation errors on one block, averaged over repetitions.

    Population columns weight each particle by its mass, proportional to
    d_eq^3 within a campaign. The signed columns tell two groups whose
    biases cancel from two groups that are both right.
    """
    vo, co = d.v.values, d.Cd_obs.values
    w = d.d_eq.values**3
    rows = []
    for n in LAWS:
        acc = {k: [] for k in ('cd', 'vt', 'Mm', 'Vm', 'R', 'Ms', 'Vs')}
        for _, m, p in per:
            if n not in p:
                continue
            k = m & mask
            if k.sum() < 5:
                continue
            cd, v = p[n]
            ww = w[k]
            acc['cd'].append(H.mape(cd[k], co[k]))
            acc['vt'].append(H.mape(v[k], vo[k]))
            # the retrieved mass carries the error in C_D exactly,
            # m_pred/m_obs = Cd_pred/Cd_obs (Section 2.2)
            rD = cd[k]/co[k]
            mr = (ww*rD).sum()/ww.sum()
            vr = (ww*v[k]).sum()/(ww*vo[k]).sum()
            # snowfall rate: retrieved mass carried at the measured
            # speed, as in p2_campaign.py, since a disdrometer reports
            # the speed it measured
            rr = (ww*rD*vo[k]).sum()/(ww*vo[k]).sum()
            acc['Mm'].append(100*abs(mr - 1))
            acc['Vm'].append(100*abs(vr - 1))
            acc['R'].append(100*abs(rr - 1))
            acc['Ms'].append(100*(mr - 1))
            acc['Vs'].append(100*(vr - 1))
        if not acc['cd']:
            continue
        rec = dict(law=n, n_reps=len(acc['cd']))
        for q, x in acc.items():
            x = np.array(x)
            rec[q] = x.mean()
            rec[f'{q}_sd'] = x.std(ddof=1) if len(x) > 1 else np.nan
        rows.append(rec)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    views = [('broadside', 'p3_frame.csv'),
             ('tilted', 'p3_frame_masctilt.csv')]
    rows = []
    for view, fname in views:
        path = os.path.join(ARM, fname)
        if not os.path.exists(path):
            print(f'  {view}: {fname} missing, skipped')
            continue
        d_all, d, folds, a, b = load()
        if view != 'broadside':
            # same selection as load(), on the tilted renderings;
            # with_habit adds the plate-like flag M-W needs
            d_all = with_habit(pd.read_csv(path))
            d = d_all[d_all.Re_obs > 10].reset_index(drop=True)
        per = preds(d, a, b, folds)
        for lab, mask in blocks(d):
            for rec in score(d, per, mask):
                rows.append(dict(view=view, group=lab, **rec))
        print(f'  {view:10s} {len(d)} runs, '
              f'{d.group.nunique()} particles')
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'D_tilt_vs_broadside.csv'), index=False)

    # habit split: the two TRAIL groups and all of TRAIL, both views.
    # The all-TRAIL rows are in the table too (broadside repeats
    # Table 4, tilted is the inclination test)
    h = t[t.group.str.startswith('TRAIL')
          & t.law.isin([SR2D, HW])].copy()
    h['group'] = h.group.where(h.group != 'TRAIL', 'all TRAIL')
    h['group'] = h.group.str.replace('TRAIL ', '', regex=False)
    h.to_csv(os.path.join(OUT, 'B6_habit_table.csv'), index=False)

    show = ['view', 'group', 'law', 'n_reps', 'cd', 'vt', 'Mm', 'Vm',
            'R', 'Ms', 'Vs']
    print()
    print(t[show].to_string(index=False,
                            float_format=lambda x: f'{x:8.2f}'))
    print(f'\n-> {OUT}/D_tilt_vs_broadside.csv')
    print(f'-> {OUT}/B6_habit_table.csv')
    return t


if __name__ == '__main__':
    main()
