#!/usr/bin/env python3
"""Two held-out checks for Table 3 and Table S3.

p1_17  median symmetric error |log10(pred/obs)| for every formulation
       of Table 3, and whether it reorders the MAPE ranking.
p1_7b  the 18-node crosswise-sphericity replacement found by the slot
       search, its constants refitted on each training part, scored on
       the held-out families against the incumbent.

    python src/revision/p1_followup.py

Writes results/revision_2026-10-27/P1-17_symmetric_error.csv and
P1-7b_slot_heldout.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
# P1_TAG isolates a rerun: reads and writes the tagged result folders
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, HERE)
import p1_hs as H                                        # noqa: E402
import p1_slot as SL
import selection as sel                                     # noqa: E402
import p1_heldout as HO                                   # noqa: E402
from p1_heldout import build                             # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
# crosswise-sphericity replacement selected by the slot search
DISC = ('log(crosswise_sph) / (c0 - (I_star_stl ^ '
        '(sqrt(W / flatness) * area_ratio)))')


def head(k, t):
    print(f'\n{"="*72}\n{k}  {t}\n{"="*72}')


def p1_17(d, per_rep, names):
    head('P1-17', 'Symmetric error for every row of Table 4 (held-out)')
    rows = []
    for n in names:
        md, mv, mpd, mps = [], [], [], []
        for _, m, preds in HO.have(per_rep, n):
            cd, v = preds[n]
            rd = cd[m]/d.Cd.values[m]
            rv = v[m]/d.v.values[m]
            md.append(np.median(np.abs(np.log10(rd))))
            mv.append(np.median(np.abs(np.log10(rv))))
            mpd.append(H.mape(cd[m], d.Cd.values[m]))
            mps.append(H.mape(v[m], d.v.values[m]))
        rows.append(dict(
            formulation=n,
            mape_drag=np.mean(mpd), mape_speed=np.mean(mps),
            symm_drag=np.mean(md), symm_drag_sd=np.std(md, ddof=1),
            symm_speed=np.mean(mv), symm_speed_sd=np.std(mv, ddof=1),
            factor_drag=10**np.mean(md), factor_speed=10**np.mean(mv)))
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 220)
    print(t.to_string(index=False, float_format=lambda x: f'{x:8.4f}'))
    for q in ('drag', 'speed'):
        a = list(t.sort_values(f'mape_{q}').formulation)
        b = list(t.sort_values(f'symm_{q}').formulation)
        print(f'\n{q}: ranking by MAPE vs by the symmetric error')
        for i, (x, y) in enumerate(zip(a, b), 1):
            flag = '' if x == y else '   <-- differs'
            print(f'  {i:2d}. {x:34s} {y:34s}{flag}')
        print(f'  identical ranking: {a == b}')
    t.to_csv(os.path.join(OUT, 'P1-17_symmetric_error.csv'), index=False)
    return t


def _fit(S_expr, train, p0, sphere_row=None):
    """Fit the free constants with one residual per family and the
    sphere barrier, as p1_final does. Without the barrier the 18-node
    replacement can gain by leaving the sphere window that eq. (18)
    respects."""
    fam = train.family.values
    uf = np.unique(fam)
    y = np.log10(train.Cd.values)
    lo, hi = sel.sphere_window()

    def g_of(p):
        return f'{abs(float(p[0]))!r} ** CSF + ({float(p[1])!r})'

    def resid(p):
        s = S_expr.replace('c0', repr(float(p[2]))) if len(p) > 2 \
            else S_expr
        g = g_of(p)
        with np.errstate(all='ignore'):
            cd = SL.cd_of(train, s, g, 1.0, SL.FULL)
        r = np.log10(np.clip(cd, 1e-9, None)) - y
        r = np.nan_to_num(r, nan=10.0, posinf=10.0, neginf=10.0)
        out = [r[fam == f].mean() for f in uf]
        pen = 0.0
        if sphere_row is not None:
            with np.errstate(all='ignore'):
                try:
                    ds = float(np.atleast_1d(
                        H.on(g_of(p), sphere_row, SL.FULL))[0])
                    pen = 30.0*max(0.0, lo - ds, ds - hi)
                except Exception:                        # noqa: BLE001
                    pen = 0.0
        out.append(pen)
        return np.array(out, float)

    # 'lm' does not accept more residuals than parameters in every
    # case here; trf is the default and handles the extra barrier row
    return least_squares(resid, p0, max_nfev=800).x


# p1_7b fits delta in the form a**CSF + b, starting from the selected
# constants; stop if the selected law has another form.
with open(os.path.join(P, 'results', 'p1_hs' + _TAG,
                       'final.json')) as _f:
    _FJ = json.load(_f)
if '^ CSF' not in _FJ['g'].replace('**', '^'):
    raise SystemExit('p1_followup: the selected law is not a**CSF + b '
                     f'({_FJ["g"]}); p1_7b fits that form only')
_A, _B = float(_FJ['a']), float(_FJ['b'])


def p1_7b(d, folds):
    global _SROW
    _SROW = sel.sphere_row(d[d.family.str.endswith(':sphere')])
    head('P1-7b', 'The 18-node replacement, refitted per training half')
    print(f'incumbent   S = {SL.IDENTITY}')
    print(f'replacement S = {DISC}\n')
    rows = []
    for r in sorted(folds.rep.unique()):
        te = set(folds[(folds.rep == r) & (folds.split == 'test')].group)
        tr = set(folds[(folds.rep == r) & (folds.split == 'train')].group)
        train, test = d[d.group.isin(tr)], d[d.group.isin(te)]
        rec = dict(rep=r, n_test=len(test))
        for lab, S_expr, p0 in (
                ('incumbent', SL.IDENTITY, [_A, -_B]),
                ('replacement', DISC, [_A, -_B, 2.3258069])):
            p = _fit(S_expr, train, p0, sphere_row=_SROW)
            s = S_expr.replace('c0', repr(float(p[2]))) \
                if len(p) > 2 else S_expr
            g = f'{abs(float(p[0]))!r} ** CSF + ({float(p[1])!r})'
            cd = SL.cd_of(test, s, g, 1.0, SL.FULL)
            v = SL.speed(test, s, g, 1.0, SL.FULL)
            rec[f'{lab} drag'] = H.mape(cd, test.Cd.values)
            rec[f'{lab} speed'] = H.mape(v, test.v.values)
            rec[f'{lab} symm'] = np.median(
                np.abs(np.log10(cd/test.Cd.values)))
        rows.append(rec)
    t = pd.DataFrame(rows)
    for q in ('drag', 'speed', 'symm'):
        a, b = t[f'incumbent {q}'], t[f'replacement {q}']
        dd = b - a                      # negative = replacement better
        print(f'{q:6s} incumbent {a.mean():7.3f} +- {a.std(ddof=1):5.3f}'
              f'   replacement {b.mean():7.3f} +- {b.std(ddof=1):5.3f}'
              f'   paired {dd.mean():+.3f} +- {dd.std(ddof=1):.3f}'
              f'   replacement better in {int((dd < 0).sum())}/{len(t)}')
    t.to_csv(os.path.join(OUT, 'P1-7b_slot_heldout.csv'), index=False)
    return t


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    d = H.load().reset_index(drop=True)
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                     'folds.csv'))
    per_rep, names = build(d, folds)
    p1_17(d, per_rep, names)
    p1_7b(d, folds)
    print(f'\n-> {OUT}')
