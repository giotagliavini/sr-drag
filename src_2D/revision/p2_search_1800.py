#!/usr/bin/env python3
"""Search for the correction on silhouette descriptors at 1800 iterations
(Table S3, search on silhouettes).

Settings as src_2D/p3_slots.py (same make_pysr_model call, target
newton_target with kappa = 1, Newton-fit mask t > 0.05 and phi_N > 0.3,
vocabulary p3_frame.VOCAB, Re_obs > 10, same folds), with 1800
iterations and the 3600 s limit of Part 1. PySR is multithreaded, so two
runs with the same settings differ.

Writes results_2D_armB<TAG>/search_it1800/<all|repK>/front.csv and
timing.json (wall-clock of the fit). A folder that already has a front
is skipped, so the run can be resumed.

    P1_TAG=<tag> python src_2D/revision/p2_search_1800.py [all 0 1 ...]
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
import symbolic_regression as sr                          # noqa: E402
import p3_slots as S                                      # noqa: E402
from p3_frame import VOCAB                                # noqa: E402

ITER = 1800
RE_MIN = 10.0
ARM = os.path.join(P, 'results_2D_armB' + _TAG)
OUT = os.path.join(ARM, 'search_it1800')


def run(rep, d, folds):
    tag = 'all' if rep == 'all' else f'rep{int(rep)}'
    o = os.path.join(OUT, tag)
    f = os.path.join(o, 'front.csv')
    if os.path.exists(f):
        print(f'[{tag}] front exists, skipped')
        return
    os.makedirs(o, exist_ok=True)
    if rep == 'all':
        train = d
    else:
        fr = folds[folds.rep == int(rep)]
        train = d[d.group.isin(set(fr[fr.split == 'train'].group))]
    t_, m = S.newton_target(train, 1.0)
    print(f'[{tag}] train {len(train)} runs / {train.group.nunique()} '
          f'particles; Newton fit on {int(m.sum())} rows', flush=True)
    mdl = sr.make_pysr_model(niterations=ITER, populations=48,
                             maxsize=20, parsimony=0.01,
                             timeout_in_seconds=3600)
    t0 = time.time()
    mdl.fit(train.loc[m, VOCAB].values,
            np.log10(np.clip(t_[m], 1e-12, None)), variable_names=VOCAB)
    wall = time.time() - t0
    mdl.equations_.to_csv(f, index=False)
    open(f + '.feats', 'w').write(' '.join(VOCAB))
    json.dump(dict(rep=str(rep), iterations=ITER, wall_s=wall,
                   n_rows=int(m.sum()), n_front=len(mdl.equations_),
                   started=time.strftime('%F %T', time.localtime(t0))),
              open(os.path.join(o, 'timing.json'), 'w'), indent=1)
    print(f'[{tag}] {len(mdl.equations_)} expressions, '
          f'{wall/60:.1f} min', flush=True)


def main():
    d_all = pd.read_csv(os.path.join(ARM, 'p3_frame.csv'))
    d = d_all[d_all.Re_obs > RE_MIN].reset_index(drop=True)
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                     'folds.csv'))
    reps = sys.argv[1:] or (['all'] + [str(k) for k in range(20)])
    for r in reps:
        try:
            run(r, d, folds)
        except Exception as e:                           # noqa: BLE001
            print(f'!! rep {r} failed: {e}', flush=True)


if __name__ == '__main__':
    main()
