#!/usr/bin/env python3
"""Builds P2_merged_frame.csv, read by p2_closure: the Part 2 frame
p3_frame.csv restricted to Re_obs > 10, with the Part 1 columns
cd_deq_to_exp, elongation, epsilon and flatness the forward model needs.

    P1_TAG=<tag> python src_2D/revision/p2_merged_frame.py [--check]

--check rebuilds and compares with the stored file instead of
overwriting it.
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), 'src'))
import p1_hs as H

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_TAG = os.environ.get('P1_TAG', '')
ARM = os.path.join(P, 'results_2D_armB' + _TAG)
OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
FROM_3D = ['cd_deq_to_exp', 'elongation', 'epsilon', 'flatness']


def build():
    # p3_frame has one row per run in the row order of the 3D frame, so
    # the two align by position within each group. (group, Re) is not a
    # key: some Tatsii runs repeat at the same Re.
    f = pd.read_csv(os.path.join(ARM, 'p3_frame.csv'))
    f['_i'] = f.groupby('group').cumcount()
    d3 = H.load()
    d3['_i'] = d3.groupby('group').cumcount()
    m = f.merge(d3, on=['group', '_i'], how='left',
                suffixes=('', '_3'), validate='one_to_one')
    m['Re_chk'] = m['Re_3']
    assert len(m) == len(f), f'join changed the row count {len(f)} -> {len(m)}'
    assert not m[FROM_3D].isna().any().any(), 'unmatched rows in the join'
    # the alignment is only valid if the Re carried by both sides agrees
    import numpy as np
    assert np.allclose(m.Re, m.Re_chk, rtol=1e-9), \
        'positional join misaligned: Re disagrees between the two frames'
    # 'cc' is the within-group counter; no script reads it, it is kept
    # so the rebuild matches the deposited file column for column
    m = m.rename(columns={'_i': 'cc'}).drop(columns=['Re_chk'])
    return m[m.Re_obs > 10].reset_index(drop=True)


def main():
    m = build()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'P2_merged_frame.csv')
    if '--check' in sys.argv:
        old = pd.read_csv(path)
        import numpy as np
        shared = [c for c in m.columns if c in old.columns
                  and pd.api.types.is_numeric_dtype(m[c])]
        bad = [c for c in shared
               if not np.allclose(m[c], old[c], rtol=1e-9, equal_nan=True)]
        print(f'rebuilt {len(m)} rows; stored {len(old)} rows')
        print(f'shared numeric columns: {len(shared)}; differing: {bad or "none"}')
        return 0 if (len(m) == len(old) and not bad) else 1
    m.to_csv(path, index=False)
    print(f'{len(m)} runs, {m.group.nunique()} particles -> {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
