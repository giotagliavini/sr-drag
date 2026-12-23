#!/usr/bin/env python3
"""Part 2 held-out error per family beside the 3D law on the same folds
(Table S7), and whether adding the across-camera spreads (tier 2) to
the 2D search vocabulary lowers the error.

The tier-2 part reads the fronts of p3_slots.py, run with and without
--tier2.

    python src_2D/revision/p2_family_tier2.py

Writes results/revision_2026-10-27/P2_per_family.csv and P2_tier2.csv.
"""
import json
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
sys.path.insert(0, HERE)
import p1_hs as H                                        # noqa: E402
import p1_structures as ST                               # noqa: E402
import p3_slots as S                                     # noqa: E402
import p1_law
from p2_lab import SR2D, load, preds                     # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
ARM = os.path.join(P, 'results_2D_armB' + _TAG)


def head(t):
    print(f'\n{"="*72}\n{t}\n{"="*72}')


def clean(f):
    return (str(f).split(':', 1)[1].replace('mct_snowflake_', 'mct_')
            .replace('_closed', '').replace('phasefield_', 'pf_')
            .replace('_final', ''))


def eq15(p, dd):
    return p1_law.eval_params(p, dd)


def main():
    os.makedirs(OUT, exist_ok=True)
    d_all, d, folds, a, b = load()
    per_rep = preds(d, a, b, folds)

    # per family, 2D against 3D
    head('Part 2 held-out error per family, with the 3D law alongside')
    d3 = H.load().reset_index(drop=True)
    rows = []
    for fam in sorted(d.family.unique()):
        sm = (d.family == fam).values
        dr, sp, n = [], [], 0
        for _, msk, p in per_rep:
            k = msk & sm
            if k.sum() < 5:
                continue
            dr.append(H.mape(p[SR2D][0][k], d.Cd_obs.values[k]))
            sp.append(H.mape(p[SR2D][1][k], d.v.values[k]))
            n += 1
        if not dr:
            continue
        # the same folds in 3D, eq. (18) refitted on each training part
        d3r, s3r = [], []
        for r_ in sorted(folds.rep.unique()):
            te = set(folds[(folds.rep == r_) & (folds.split == 'test')].group)
            tr = set(folds[(folds.rep == r_) & (folds.split == 'train')].group)
            m3 = d3.group.isin(te).values & (d3.family == fam).values
            if m3.sum() < 5:
                continue
            # start from the reported constants; p1_law's template
            # negates the second one
            pp = ST.fit(eq15, list(p1_law.fn3()[1]),
                        d3[d3.group.isin(tr)])
            cd3, v3 = ST.score(eq15, pp, d3[m3]), None
            d3r.append(cd3[0]); s3r.append(cd3[1])
        rows.append(dict(family=clean(fam),
                         campaign=d.loc[sm, 'campaign'].iloc[0],
                         n_runs=int(sm.sum()), n_reps=n,
                         drag2D=np.mean(dr), speed2D=np.mean(sp),
                         drag3D=np.mean(d3r) if d3r else np.nan,
                         speed3D=np.mean(s3r) if s3r else np.nan))
    t = pd.DataFrame(rows)
    t['speed_cost'] = t.speed2D - t.speed3D
    t = t.sort_values('speed2D')
    pd.set_option('display.width', 220)
    print(t.to_string(index=False, float_format=lambda x: f'{x:7.1f}'))
    t.to_csv(os.path.join(OUT, 'P2_per_family.csv'), index=False)

    # tier 1 against tier 2, from the stored p3_slots fronts
    head('Tier 2: do the across-camera spreads help?')
    print('tier-2 vocabulary adds a_spread, D_spread, asp_spread, which')
    print('have no 3D counterpart and describe how the silhouette')
    print('changes between cameras.\n')
    rows = []
    for tag, sub in (('tier 1', ''), ('tier 2', '_t2')):
        per_c = {c: [] for c in ('TRAIL', 'Kobschall', 'Tatsii', 'all')}
        for r_ in sorted(folds.rep.unique()):
            f = os.path.join(ARM, f'rep{r_}_re10_tol0.3{sub}', 'scores.csv')
            if not os.path.exists(f):
                continue
            sc = pd.read_csv(f)
            h = sc[sc.subset == 'held-out families']
            if not len(h):
                continue
            g = str(h.iloc[0].g)
            kap = float(h.iloc[0].kappa)
            te = set(folds[(folds.rep == r_) & (folds.split == 'test')].group)
            m = d.group.isin(te).values
            feats = S.VOCAB + (['a_spread', 'D_spread', 'asp_spread']
                               if sub else [])
            try:
                v = S.speed(d, g, kap, feats)
                cd = S.cd_of(d, g, kap, feats)
            except Exception:                            # noqa: BLE001
                continue
            for c in ('TRAIL', 'Kobschall', 'Tatsii'):
                k = m & (d.campaign == c).values
                if k.sum() >= 5:
                    per_c[c].append((H.mape(cd[k], d.Cd_obs.values[k]),
                                     H.mape(v[k], d.v.values[k])))
            per_c['all'].append((H.mape(cd[m], d.Cd_obs.values[m]),
                                 H.mape(v[m], d.v.values[m])))
        rec = dict(tier=tag)
        for c, vals in per_c.items():
            if vals:
                arr = np.array(vals)
                rec[f'{c} drag'] = arr[:, 0].mean()
                rec[f'{c} speed'] = arr[:, 1].mean()
                rec[f'{c} n'] = len(vals)
        rows.append(rec)
    t2 = pd.DataFrame(rows)
    print(t2.to_string(index=False, float_format=lambda x: f'{x:7.2f}'))
    t2.to_csv(os.path.join(OUT, 'P2_tier2.csv'), index=False)


if __name__ == '__main__':
    main()
