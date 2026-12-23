#!/usr/bin/env python3
"""Cost of silhouettes per campaign: the same law on 3D descriptors and on
2D ones, and SR-2D against the bare scaffold, both paired per repetition.

The 3D arm is computed here with the same folds, the same fixed Part 1
constants and the same per-repetition averaging as the 2D arm, so the two
differ only in where the descriptors come from. The 2D per-flake errors are
read from P2_campaign_full.csv (p2_campaign.py).

    python src_2D/revision/p2_story_tables.py

-> results/revision_2026-10-27<TAG>/P2_ladder.csv, P2_paired_campaign.csv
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

from p2_lab import SR2D, SCAF, HW, load, preds           # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
MD = os.path.join(OUT, 'REVISION_PART2.md')
CAMP = [('Kobschall', 'aggregates'), ('TRAIL', 'pristine habits'),
        ('Tatsii', 'fibres')]
NICE = {'SR-2D': 'SR-2D', 'scaffold, delta = 0': 'scaffold',
        'scaffold': 'scaffold', 'H-W': 'H-W'}


def md(df, cols, heads, fmt):
    out = ['| ' + ' | '.join(heads) + ' |',
           '|' + '---|'*len(heads)]
    for _, r in df.iterrows():
        cells = []
        for c, f in zip(cols, fmt):
            v = r[c]
            cells.append(f(v) if callable(f) else
                         (f % v if isinstance(v, (int, float, np.floating))
                          else str(v)))
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def ladder(d, folds, a, b, per):
    """The same law on 3D descriptors, per campaign, same folds.

    Keeps the per-repetition spreads, and scores the 2D arm on the same
    folds, so the cost is a paired difference per repetition with its
    standard deviation."""
    # Score the 3D arm on the same rows as the 2D arm. Taking every run
    # of the particles with silhouettes is not the same: on TRAIL it
    # keeps 869 runs against 867, which moves the cost by ~0.08 points.
    # The merged frame holds the shared rows, keyed by
    # (group, within-group index).
    mg = pd.read_csv(os.path.join(OUT, 'P2_merged_frame.csv'))
    d3 = H.load().reset_index(drop=True)
    d3['cc'] = d3.groupby('group').cumcount()
    key = set(zip(mg.group, mg.cc))
    d3 = d3[[(g, c) in key for g, c in zip(d3.group, d3.cc)]
            ].reset_index(drop=True)
    import p2_closure as C
    g1, gf = C.correction()
    cd3 = H.cd_of(d3, g1, 1.0, gf)
    v3 = H.speed(d3, g1, 1.0, gf)
    vo, co = d.v.values, d.Cd_obs.values
    rows = []
    for c, lab in CAMP:
        m3c = (d3.campaign == c).values
        m2c = (d.campaign == c).values
        d3r, s3r, d2r, s2r = [], [], [], []
        for r_ in sorted(folds.rep.unique()):
            te = set(folds[(folds.rep == r_)
                           & (folds.split == 'test')].group)
            k = d3.group.isin(te).values & m3c
            k2 = d.group.isin(te).values & m2c
            if k.sum() < 5 or k2.sum() < 5:
                continue
            d3r.append(H.mape(cd3[k], d3.Cd.values[k]))
            s3r.append(H.mape(v3[k], d3.v.values[k]))
            d2r.append(H.mape(per2(per, r_)[0][k2], co[k2]))
            s2r.append(H.mape(per2(per, r_)[1][k2], vo[k2]))
        d3r, s3r = np.array(d3r), np.array(s3r)
        d2r, s2r = np.array(d2r), np.array(s2r)
        rows.append(dict(campaign=c, label=lab,
                         n_runs3=int(m3c.sum()), n_reps3=len(d3r),
                         drag3D=d3r.mean(), drag3D_sd=d3r.std(ddof=1),
                         speed3D=s3r.mean(), speed3D_sd=s3r.std(ddof=1),
                         drag2D=d2r.mean(), drag2D_sd=d2r.std(ddof=1),
                         speed2D=s2r.mean(), speed2D_sd=s2r.std(ddof=1),
                         cost_d_paired=(d2r - d3r).mean(),
                         cost_d_sd=(d2r - d3r).std(ddof=1),
                         cost_v_paired=(s2r - s3r).mean(),
                         cost_v_sd=(s2r - s3r).std(ddof=1)))
    return pd.DataFrame(rows)


def per2(per, rep):
    """The SR-2D prediction of one repetition, (Cd, v)."""
    for r_, _m, p in per:
        if r_ == rep:
            return p[SR2D]
    raise KeyError(rep)


def paired(d, per):
    """SR-2D against the bare scaffold, paired per repetition."""
    vo, co = d.v.values, d.Cd_obs.values
    w = d.d_eq.values**3
    rows = []
    for c, _ in CAMP:
        cm = (d.campaign == c).values
        acc = {k: [] for k in ('v', 'Vm')}
        for _, m, p in per:
            k = m & cm
            if k.sum() < 5:
                continue
            acc['v'].append(H.mape(p[SCAF][1][k], vo[k])
                            - H.mape(p[SR2D][1][k], vo[k]))
            e = []
            for n in (SR2D, SCAF):
                ww = w[k]
                e.append(100*abs((ww*p[n][1][k]).sum()
                                 / (ww*vo[k]).sum() - 1))
            acc['Vm'].append(e[1] - e[0])
        rec = dict(campaign=c, n_reps=len(acc['v']))
        for q in ('v', 'Vm'):
            x = np.array(acc[q])
            rec[f'{q}_gain'] = x.mean()
            rec[f'{q}_sd'] = x.std(ddof=1)
            rec[f'{q}_wins'] = int((x > 0).sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    d_all, d, folds, a, b = load()
    per = preds(d, a, b, folds)
    lad = ladder(d, folds, a, b, per)
    par = paired(d, per)
    full = pd.read_csv(os.path.join(OUT, 'P2_campaign_full.csv'))
    lad = lad.merge(full[full.law == 'SR-2D'][
        ['campaign', 'drag_flake', 'speed_flake']], on='campaign')
    lad['cost_v'] = lad.speed_flake - lad.speed3D
    lad['cost_d'] = lad.drag_flake - lad.drag3D
    lad.to_csv(os.path.join(OUT, 'P2_ladder.csv'), index=False)
    par.to_csv(os.path.join(OUT, 'P2_paired_campaign.csv'), index=False)
    print(lad.to_string(index=False, float_format=lambda x: f'{x:8.2f}'))
    print()
    print(par.to_string(index=False, float_format=lambda x: f'{x:8.2f}'))
    return lad, par


if __name__ == '__main__':
    main()
