#!/usr/bin/env python3
"""Held-out errors per repetition, formulation and dataset, in long form.

The predictions are those of p1_heldout.build(), which also feeds
Table 3 and the held-out parity figures; nothing else is refitted.
Metrics on the held-out runs of one repetition:
  mape_cd, mape_vt   eq. (17)
  r2log_cd           R^2 of log10 C_D, as printed in the parity panels
  bias_vt, scatter_vt  exp(mean) - 1 and exp(sd) - 1 of ln(v_pred/v_obs)

    python src/revision/p6_heldout_errors.py [--rep K]

Writes results/revision_2026-10-27<TAG>/heldout_errors.csv. With
--rep K only repetition K is scored and compared with that file.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import p6_basis as PB                                    # noqa: E402

_TAG = os.environ.get('P1_TAG', '')
OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
F = os.path.join(OUT, 'heldout_errors.csv')


def rows(B, reps=None):
    d = B.d
    out = []
    for r, m, pr in B.per:
        if reps is not None and r not in reps:
            continue
        for long_name, (cd, v) in pr.items():
            cd, v = np.asarray(cd, float), np.asarray(v, float)
            for ds, k in B.masks.items():
                s = m & k
                if s.sum() == 0:
                    continue
                lv = np.log(v[s]/d.v.values[s])
                vals = dict(
                    mape_cd=PB.H.mape(cd[s], d.Cd.values[s]),
                    mape_vt=PB.H.mape(v[s], d.v.values[s]),
                    r2log_cd=PB.r2_log(d.Cd.values[s], cd[s]),
                    bias_vt=float(np.exp(lv.mean()) - 1),
                    scatter_vt=float(np.exp(lv.std(ddof=1)) - 1)
                    if s.sum() > 1 else np.nan)
                for met, x in vals.items():
                    out.append(dict(rep=r, formulation=PB.NAME.get(
                        long_name, long_name), dataset=ds,
                        n_runs=int(s.sum()), metric=met, value=x))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rep', type=int, default=None)
    a = ap.parse_args()
    B = PB.basis()
    if a.rep is None:
        t = rows(B)
        t.to_csv(F, index=False)
        print(f'{len(t)} rows -> {F}')
        return
    t = rows(B, {a.rep})
    ref = pd.read_csv(F)
    ref = ref[ref.rep == a.rep]
    key = ['rep', 'formulation', 'dataset', 'metric']
    j = t.merge(ref, on=key, suffixes=('', '_file'))
    dev = (j.value - j.value_file).abs().max()
    print(f'rep {a.rep}: {len(t)} values, {len(j)} matched in '
          f'heldout_errors.csv, largest difference {dev:.3g}')


if __name__ == '__main__':
    main()
