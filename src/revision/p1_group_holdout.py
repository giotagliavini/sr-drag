#!/usr/bin/env python3
"""Withhold a whole dataset or habit class, refit a and b of eq. (18) on
the rest, and score the withheld runs (Table S8).

Family hold-out leaves near-identical siblings in training (Wang_S / S,
Wang_BBP / BBP, the phase-field families, the three Kobschall
aggregates); withholding a group removes them. The structure of eq. (18)
is kept and only (a, b) are refitted, with p1_final.fit, the same fit
as for the reported constants: one residual per family, kappa = 1, and
the condition-(iii) barrier on delta at the sphere.

H-S and M-W are scored with their published constants on the same
runs. The reference column is the run-weighted mean of the per-family
held-out error over the 20 repetitions ('SR-HS ... LOFO' in
paper_tables/per_family.csv, all Re).

Writes results/p1_hs<TAG>/group_holdout.csv and .tex.

    python src/revision/p1_group_holdout.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(P, 'src'))
import p1_final as F                                        # noqa: E402
import p1_hs as H                                           # noqa: E402
import p1_models as M                                       # noqa: E402

_TAG = os.environ.get('P1_TAG', '')
OUT = os.path.join(P, 'results', 'p1_hs' + _TAG)

# habit classes as in Table 1
PLATE = ['BBP', 'CD', 'D', 'D1', 'DP', 'F', 'HP', 'PB', 'PD', 'S',
         'Wang_BBP', 'Wang_S', 'phasefield_1_final',
         'phasefield_5_final', 'phasefield_7_final']
ROSETTE = ['CCP_a', 'CCR', 'CR', 'MR']
COLUMN = ['B', 'CC', 'HC']
AGG_TRAIL = ['Ag', 'R', 'mct_snowflake_932_closed',
             'mct_snowflake_949_closed']
KOB = ['Agg3-5', 'Agg6-10', 'Agg15-30']
FIB = ['cyl', 'semi', 'quarter']


def fams(campaign, names):
    return [f'{campaign}:{n}' for n in names]


GROUPS = [
    ('dataset', 'TRAIL', fams('TRAIL', PLATE + ROSETTE + COLUMN
                              + AGG_TRAIL)),
    ('dataset', 'Kobschall', fams('Kobschall', KOB)),
    ('dataset', 'Tatsii', fams('Tatsii', FIB + ['sphere'])),
    ('habit', 'plate-like', fams('TRAIL', PLATE)),
    ('habit', 'rosettes', fams('TRAIL', ROSETTE)),
    ('habit', 'column-like', fams('TRAIL', COLUMN)),
    ('habit', 'aggregates', fams('TRAIL', AGG_TRAIL)
     + fams('Kobschall', KOB)),
    ('habit', 'fibers', fams('Tatsii', FIB)),
]
# the TRAIL and Kobschall parts of the aggregates, scored with the
# 'aggregates' refit
SPLITS = [('aggregates: TRAIL part', fams('TRAIL', AGG_TRAIL)),
          ('aggregates: Kobschall part', fams('Kobschall', KOB))]

BOOT = dict(a=(0.697, 0.782), b=(0.813, 0.888))     # bootstrap ranges of a, b


def main():
    print('run settings: ' + ' '.join(f'{k}={v}' for k, v in
                                      H.effective_env().items()))
    d = H.load()
    allf = set(d.family.unique())
    for _, name, fl in GROUPS:
        miss = set(fl) - allf
        assert not miss, f'{name}: unknown families {miss}'
    pt = sorted(set(sum([g[2] for g in GROUPS[:3]], [])))
    assert set(pt) == allf, 'the three datasets must partition the data'

    pred = M.predictions(d, ['H-S', 'M-W'])
    pf = pd.read_csv(os.path.join(OUT, 'paper_tables', 'per_family.csv'))
    pf = pf.set_index('family')
    lo, hi = F.SPHERE_WINDOW
    row = F._sphere_row(d)
    p_all = F.fit(d)
    print(f'window [{lo:.4f}, {hi:.4f}]; all-family fit '
          f'p={np.round(p_all, 4)} template {F.G_TEMPLATE}')

    def score(mask, p):
        sub = d[mask]
        cd, v = F.drag(sub, p), F.speed(sub, p)
        r = dict(drag=H.mape(cd, sub.Cd.values),
                 speed=H.mape(v, sub.v.values))
        for n in ('H-S', 'M-W'):
            c_, v_ = pred[n]
            r[f'{n}_drag'] = H.mape(c_[mask], d.Cd.values[mask])
            r[f'{n}_speed'] = H.mape(v_[mask], d.v.values[mask])
        fl = sorted(sub.family.unique())
        w = pf.loc[fl, 'n'].values.astype(float)
        r['lofo_drag'] = float(np.sum(w*pf.loc[fl, 'SR-HS drag LOFO'])
                               / w.sum())
        r['lofo_speed'] = float(np.sum(w*pf.loc[fl, 'SR-HS speed LOFO'])
                                / w.sum())
        r['runs'], r['families'] = int(mask.sum()), len(fl)
        return r

    rows, fits = [], {}
    for kind, name, fl in GROUPS:
        mask = d.family.isin(fl).values
        p = F.fit(d[~mask])
        fits[name] = p
        # template is a^CSF + (-b): report a and b as the paper writes
        a, b = float(p[0]), float(p[1])
        ds = float(F.g_of(p, row)[0])
        active = (ds <= lo + 1e-3) or (ds >= hi - 1e-3)
        edge = ('lower' if ds <= lo + 1e-3 else
                'upper' if ds >= hi - 1e-3 else '--')
        r = dict(kind=kind, group=name, a=a, b=b, delta_sphere=ds,
                 cond_iii_active=active, edge=edge, **score(mask, p))
        for k, (l_, h_) in BOOT.items():
            v = r[k]
            r[f'{k}_outside_boot'] = (0.0 if l_ <= v <= h_ else
                                      (v - h_ if v > h_ else v - l_))
        rows.append(r)
    for name, fl in SPLITS:
        mask = d.family.isin(fl).values
        p = fits['aggregates']
        r = dict(kind='split', group=name, a=float(p[0]), b=float(p[1]),
                 delta_sphere=float(F.g_of(p, row)[0]),
                 **score(mask, p))
        rows.append(r)

    t = pd.DataFrame(rows)
    for k, v in H.effective_env().items():
        t[k] = v
    t.to_csv(os.path.join(OUT, 'group_holdout.csv'), index=False)
    pd.set_option('display.width', 250)
    print(t[['group', 'runs', 'families', 'a', 'b', 'delta_sphere',
             'edge', 'drag', 'speed', 'H-S_drag', 'H-S_speed',
             'M-W_drag', 'M-W_speed', 'lofo_drag', 'lofo_speed',
             'a_outside_boot', 'b_outside_boot']].round(4).to_string(
                 index=False))

    # LaTeX, supplementary style, one decimal
    lab = {'TRAIL': 'TRAIL', 'Kobschall': 'K\\"obschall',
           'Tatsii': 'Tatsii (with spheres)', 'plate-like': 'plate-like',
           'rosettes': 'rosettes', 'column-like': 'column-like',
           'aggregates': 'aggregates', 'fibers': 'fibers',
           'aggregates: TRAIL part': '\\quad TRAIL families',
           'aggregates: Kobschall part': '\\quad K\\"obschall families'}

    def line(r):
        ab = (f'{r.a:.3f} & {r.b:.3f} & '
              f'{"yes" if r.get("cond_iii_active", False) else "no"}'
              if r.kind != 'split' else '\\multicolumn{3}{c}{as above}')
        return (f'\\quad {lab[r.group]} & {r.runs} & {r.families} & {ab}'
                f' & {r.drag:.1f} & {r.speed:.1f}'
                f' & {r["H-S_drag"]:.1f} & {r["H-S_speed"]:.1f}'
                f' & {r["M-W_drag"]:.1f} & {r["M-W_speed"]:.1f}'
                f' & {r.lofo_drag:.1f} & {r.lofo_speed:.1f} \\\\')
    L = ['\\begin{tabular}{@{}lccccccccccccc@{}}', '\\toprule',
         'withheld group & runs & families & $a$ & $b$ & (iii) active'
         ' & \\multicolumn{2}{c}{Eq.~(\\ref{eq:law}), refitted}'
         ' & \\multicolumn{2}{c}{H-S} & \\multicolumn{2}{c}{M-W}'
         ' & \\multicolumn{2}{c}{family held out} \\\\',
         '\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}'
         '\\cmidrule(l){13-14}',
         ' & & & & & & $C_D$ & $v_t$ & $C_D$ & $v_t$ & $C_D$ & $v_t$'
         ' & $C_D$ & $v_t$ \\\\', '\\midrule',
         '\\multicolumn{14}{@{}l}{\\textit{datasets}}\\\\']
    rs = [r for _, r in t.iterrows()]
    for r in rs:
        if r.kind == 'dataset':
            L.append(line(r))
    L += ['\\addlinespace', '\\multicolumn{14}{@{}l}{\\textit{habit '
          'classes}}\\\\']
    for r in rs:
        if r.kind == 'habit':
            L.append(line(r))
            if r.group == 'aggregates':
                L += [line(s) for s in rs if s.kind == 'split']
    L += ['\\bottomrule', '\\end{tabular}']
    tex = '\n'.join(L)
    open(os.path.join(OUT, 'group_holdout.tex'), 'w').write(tex + '\n')
    print('\n' + tex)
    print(f'\n-> {OUT}/group_holdout.csv, group_holdout.tex')


if __name__ == '__main__':
    main()
