#!/usr/bin/env python3
"""Drag and speed error of SR-3D and the published formulations on each
of the 33 shape families, and how many families each keeps under 20 %
(per-family comparison of the paper).

Models come from p1_models.py, as in the figures. Speeds are native for
H-W and M-W and found by inverting the drag law for the rest.

    python src/p1_perfamily.py

Writes results/p1_hs/paper_tables/per_family.csv and model_summary.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_final as F
import p1_hs as H
import p1_models as M

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P1_TAG suffixes the result folders, so a convention variant (e.g.
# TRAIL_AP=area_ratio) cannot overwrite the baseline run.
_TAG = os.environ.get('P1_TAG', '')

OUT = os.path.join(P, 'results', 'p1_hs' + _TAG)



def main():
    d = H.load()
    # EXTRA adds B-B, K-P and C-G, which the paper's table also reports
    pred = M.predictions(d, M.CORE + M.EXTRA)

    # SR-3D above uses the all-data (a, b), so its per-family error is
    # in-sample while the published formulations never saw these data.
    # The LOFO columns average, per family, only the repetitions that
    # held it out, with the constants refitted on the training part.
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG, 'folds.csv'))
    lofo = {}
    for rep in sorted(folds.rep.unique()):
        fr = folds[folds.rep == rep]
        p_ = F.fit(d[d.group.isin(fr[fr.split == 'train'].group)])
        cd_, v_ = F.drag(d, p_), F.speed(d, p_)
        for f in fr[fr.split == 'test'].family.unique():
            m = (d.family == f).values
            lofo.setdefault(f, []).append(
                (H.mape(cd_[m], d.Cd.values[m]),
                 H.mape(v_[m], d.v.values[m])))

    fams = sorted(d.family.unique())
    rows = []
    for f in fams:
        m = (d.family == f).values
        r = dict(family=f, campaign=d.campaign[m].iloc[0],
                 n=int(m.sum()))
        for name, (cd, v) in pred.items():
            r[f'{name} drag'] = round(H.mape(cd[m], d.Cd.values[m]), 1)
            r[f'{name} speed'] = (None if v is None else
                                  round(H.mape(v[m], d.v.values[m]), 1))
        e = np.array(lofo.get(f, []))
        r[f'{M.NAME} drag LOFO'] = (None if not len(e)
                                    else round(e[:, 0].mean(), 1))
        r[f'{M.NAME} speed LOFO'] = (None if not len(e)
                                     else round(e[:, 1].mean(), 1))
        r['n_reps_held_out'] = len(e)
        rows.append(r)
    t = pd.DataFrame(rows)
    tb = os.path.join(OUT, 'paper_tables')
    os.makedirs(tb, exist_ok=True)
    t.to_csv(os.path.join(tb, 'per_family.csv'), index=False)

    dcols = [f'{n} drag' for n in pred]
    print('DRAG error per family (%)\n')
    print(t[['family', 'n'] + dcols].to_string(index=False))
    print('\n' + '=' * 62)
    print(f'{"model":10s} {"families <20%":>15s} {"median":>8s} '
          f'{"worst":>8s}  worst family')
    for n in pred:
        col = t[f'{n} drag']
        w = t.family[col.idxmax()]
        print(f'{n:10s} {int((col < 20).sum()):9d} / {len(t):<4d} '
              f'{col.median():8.1f} {col.max():8.1f}  {w}')
    scols = [f'{n} speed' for n in pred if pred[n][1] is not None]
    print('\nSPEED, same view  (derived by inversion except H-W, M-W)')
    print(f'{"model":10s} {"families <20%":>15s} {"median":>8s} '
          f'{"worst":>8s}')
    for c_ in scols:
        col = t[c_].dropna()
        print(f'{c_[:-6]:10s} {int((col < 20).sum()):9d} / {len(col):<4d} '
              f'{col.median():8.1f} {col.max():8.1f}')
    # the summary table, as CSV
    srows = []
    for n in pred:
        col = t[f'{n} drag']
        sc = t.get(f'{n} speed')
        sc = sc.dropna() if sc is not None else pd.Series(dtype=float)
        srows.append(dict(
            model=n, n_families=len(t),
            drag_under20=int((col < 20).sum()),
            drag_median=round(col.median(), 1),
            drag_worst=round(col.max(), 1),
            drag_worst_family=t.family[col.idxmax()],
            speed_under20=(int((sc < 20).sum()) if len(sc) else None),
            speed_median=(round(sc.median(), 1) if len(sc) else None),
            speed_worst=(round(sc.max(), 1) if len(sc) else None)))
    pd.DataFrame(srows).to_csv(
        os.path.join(tb, 'model_summary.csv'), index=False)
    print(f'\n-> {tb}/per_family.csv, model_summary.csv')


if __name__ == '__main__':
    main()
