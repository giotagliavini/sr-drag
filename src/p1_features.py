#!/usr/bin/env python3
"""Count, per feature, the repetitions that offered it to PySR, that
produced an admissible candidate using it, and that selected it, with
the median BIC gap (eq. 15) of its best candidate to the winner.

Supports the statement that W and I*_dyn were offered in every
repetition and never selected. Reads results/p1_hs/rep*/selection.json
(vocabulary) and front.csv; the admissible set is rebuilt with
p1_hs.candidates, the function the selection itself runs.
Writes results/p1_hs/paper_tables/feature_usage.csv.

    python src/p1_features.py
"""
import glob
import json
import os
import re as _re

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_hs as H
import selection as sel

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P1_TAG suffixes the result folders, so a convention variant (e.g.
# TRAIL_AP=area_ratio) writes to results/p1_hs<TAG>/ and cannot
# overwrite the main run.
_TAG = os.environ.get('P1_TAG', '')

OUT = os.path.join(P, 'results', 'p1_hs' + _TAG)
TB = os.path.join(OUT, 'paper_tables')


def uses(expr, feat):
    """Whole-word match, so I_star_stl never counts as I_star_dyn."""
    return bool(_re.search(rf'(?<![\w]){_re.escape(feat)}(?![\w])',
                           str(expr)))


def main():
    os.makedirs(TB, exist_ok=True)
    all_reps = sorted(glob.glob(os.path.join(OUT, 'rep*')),
                      key=lambda p: int(p.rsplit('rep', 1)[1]))
    # A repetition with no admissible expression has a front but no
    # selection.json. It would add zero to every count and only move
    # the denominator, so counts are over the repetitions that selected
    # (the k-of-n convention of the paper).
    reps = [d for d in all_reps
            if os.path.exists(os.path.join(d, 'selection.json'))]
    if len(reps) != len(all_reps):
        missing = ', '.join(os.path.basename(d) for d in all_reps
                            if d not in reps)
        print(f'  admissible repetitions: {len(reps)} of '
              f'{len(all_reps)}   (no admissible expression in '
              f'{missing})')
    per_rep, vocab = [], None
    for dpath in reps:
        rep = int(dpath.rsplit('rep', 1)[1])
        sel_json = json.load(open(os.path.join(dpath,
                                               'selection.json')))
        vocab = sel_json['feats'] if vocab is None else vocab
        assert sel_json['feats'] == vocab, 'vocabulary changed'
        d = H.load(rep)
        train = d[d.split == 'train']
        front = pd.read_csv(os.path.join(dpath, 'front.csv'))
        c, _, _ = H.candidates(train, d, front, sel_json['feats'])
        c['BIC'] = sel.bic(c.mse, c.k, sel_json['n_bic'])
        best = float(c.BIC.min())
        per_rep.append(dict(rep=rep, feats=sel_json['feats'], cand=c,
                            chosen=sel_json['g'], best_bic=best))
        print(f'  rep{rep:<2d} {len(c):2d} admissible, '
              f'selected: {sel_json["g"]}')

    rows = []
    for f in vocab:
        offered = sum(f in r['feats'] for r in per_rep)
        adm = sum(any(uses(e, f) for e in r['cand'].g)
                  for r in per_rep)
        selected = sum(uses(r['chosen'], f) for r in per_rep)
        gaps = []
        for r in per_rep:
            m = r['cand'].g.map(lambda e: uses(e, f))
            if m.any():
                gaps.append(float(r['cand'].BIC[m].min())
                            - r['best_bic'])
        rows.append(dict(
            feature=f, reps_total=len(all_reps),
            reps_selecting=len(per_rep), reps_offered=offered,
            reps_admissible=adm, reps_selected=selected,
            median_BIC_gap=(round(float(np.median(gaps)), 1)
                            if gaps else None),
            n_reps_comparable=len(gaps)))
    t = pd.DataFrame(rows).sort_values(
        ['reps_selected', 'reps_admissible'], ascending=False)
    t.to_csv(os.path.join(TB, 'feature_usage.csv'), index=False)

    print(f'vocabulary handed to PySR in all {len(all_reps)} '
          f'repetitions ({len(vocab)} features); the counts below are '
          f'over the {len(per_rep)} that selected:')
    print('  ' + ', '.join(vocab))
    print(f'\n{"feature":18s} {"offered":>8s} {"admissible":>11s} '
          f'{"selected":>9s} {"median dBIC":>12s}')
    for _, r in t.iterrows():
        g = ('-' if r.median_BIC_gap is None
             else f'{r.median_BIC_gap:+.1f}')
        print(f'{r.feature:18s} {r.reps_offered:8d} '
              f'{r.reps_admissible:11d} {r.reps_selected:9d} {g:>12s}')
    print('\nmedian dBIC = median over repetitions of BIC(best '
          'admissible candidate\nusing that feature) - BIC(the winner). '
          '0 means it WAS the winner;\npositive means the rule saw it '
          'and preferred something else.')
    print(f'\n-> {TB}/feature_usage.csv')


if __name__ == '__main__':
    main()
