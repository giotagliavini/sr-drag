#!/usr/bin/env python3
"""Print the Part 1 numbers quoted in the text that need no refit:
held-out headline and baselines (Table 3), descriptor usage, form
frequency, alternative structures (Table S3), the sphere deviation of
eq. (18) in 3D and 2D, the Phi^1.15 comparison, the unsteady
extensions, the CSF range and the gated particles.

Reads the stored tables and selections; runs no search. Writes some of
them as P1-*.csv to results/revision_2026-10-27<TAG>/.

    python src/revision/p1_numbers.py
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
# P1_TAG isolates a rerun: tagged inputs and outputs, so the main run
# is never overwritten
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
import p1_hs as H                                        # noqa: E402
import selection as sel                                  # noqa: E402

HS = os.path.join(P, 'results', 'p1_hs' + _TAG)
TB = os.path.join(HS, 'paper_tables')
N_FOLDS = int(pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                       'folds.csv')).rep.nunique())
OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
NUM = re.compile(r'(?<![A-Za-z_0-9])-?\d+\.\d+(e-?\d+)?')


def csv(name, d=TB):
    return pd.read_csv(os.path.join(d, name))


def head(k, title):
    print(f'\n{"="*72}\n{k}  {title}\n{"="*72}')


def p1_1():
    head('P1-1', 'Headline and baselines (held-out, 20 repetitions)')
    ff = csv('final_formula.csv').iloc[0]
    sc = csv('structure_comparison.csv')
    eq = sc[sc.structure.str.contains('rep all')].iloc[0]
    rf = csv('reference_scores.csv')
    rows = [dict(formulation='SR-3D, search procedure',
                 drag=ff.cv_drag, drag_sd=ff.cv_drag_sd,
                 speed=ff.cv_speed, speed_sd=ff.cv_speed_sd),
            dict(formulation='SR-3D, equation (1)', drag=eq.drag,
                 drag_sd=eq.drag_sd, speed=eq.speed,
                 speed_sd=eq.speed_sd)]
    rows += [dict(formulation=r.model, drag=r.drag, drag_sd=r.drag_sd,
                  speed=r.speed, speed_sd=r.speed_sd)
             for r in rf.itertuples()]
    t = pd.DataFrame(rows)
    hs = t[t.formulation.str.startswith('Holzer')].iloc[0]
    t['gain_drag_vs_HS'] = hs.drag - t.drag
    t['gain_speed_vs_HS'] = hs.speed - t.speed
    print(t.to_string(index=False, float_format=lambda x: f'{x:8.4f}'))
    print('\nrounded as the paper prints them:')
    for r in t.itertuples():
        print(f'  {r.formulation:34s} {r.drag:5.1f} +- {r.drag_sd:3.1f}'
              f'   {r.speed:5.1f} +- {r.speed_sd:3.1f}')
    t.to_csv(os.path.join(OUT, 'P1-1_headline_baselines.csv'), index=False)
    return t


def p1_2():
    head('P1-2', 'Descriptor usage, option C (all eleven)')
    t = csv('feature_usage.csv')
    print(t.to_string(index=False))
    print(f'\nselected column sums to {int(t.reps_selected.sum())}')
    print(f'selected in more than one repetition: '
          f'{int((t.reps_selected > 1).sum())}  '
          f'({", ".join(t.loc[t.reps_selected > 1, "feature"])})')
    print(f'selected exactly once: '
          f'{", ".join(t.loc[t.reps_selected == 1, "feature"])}')
    print(f'never selected: {int((t.reps_selected == 0).sum())}')
    return t


def p1_3():
    head('P1-3', 'Form frequency over the admissible repetitions')
    # Not every repetition yields an admissible expression, so the
    # directories are not rep0..rep19 in general. Iterate the ones that
    # produced a selection and report the count, as the headline does.
    paths = sorted(glob.glob(os.path.join(HS, 'rep*', 'selection.json')),
                   key=lambda p: int(re.search(r'rep(\d+)', p).group(1)))
    gs = [json.load(open(p))['g'] for p in paths]
    n_adm = len(gs)
    print(f'admissible repetitions: {n_adm} of {N_FOLDS}')
    struct = [NUM.sub('c', g) for g in gs]
    vc = pd.Series(struct).value_counts()
    print(f'distinct selected expressions : {len(set(gs))} of {n_adm}')
    print(f'distinct structures (constants blanked) : {len(vc)}')
    print(f'maximum count for one structure : {int(vc.iloc[0])}\n')
    for k, v in vc.items():
        print(f'  x{v:<3d} {k}')
    inv = sum('c / CSF' == s for s in struct)
    print(f'\n"1/CSF" (c / CSF) selected {inv} times '
          f'-> manuscript claims four')
    pd.DataFrame(dict(structure=vc.index, count=vc.values)).to_csv(
        os.path.join(OUT, 'P1-3_form_frequency.csv'), index=False)
    return vc


def p1_4():
    head('P1-4', 'Alternative structures, held-out, paired against equation (1)')
    per = pd.read_csv(os.path.join(HS, 'structures.csv'))
    REF = [s for s in per.structure.unique() if 'rep all' in s][0]
    ref = per[per.structure == REF].set_index('rep')
    rows = []
    for s, g in per.groupby('structure'):
        g = g.set_index('rep')
        dd = g.drag - ref.drag.reindex(g.index)
        rows.append(dict(
            structure=s, n_params=int(g.npar.iloc[0]),
            drag=g.drag.mean(), drag_sd=g.drag.std(ddof=1),
            speed=g.speed.mean(), speed_sd=g.speed.std(ddof=1),
            beats_eq15=int((dd < 0).sum()), n_reps=len(g),
            paired_diff=dd.mean(), paired_sd=dd.std(ddof=1)))
    # Phi^1.15 in the scaffold, from its own cross-validation
    # (phi_slot_cv.csv)
    ph = csv('phi_slot_cv.csv')
    dd = (ph['Phi^1.15 (discovered) drag'] - ph['Phi (incumbent) drag'])
    rows.append(dict(
        structure='Phi^1.15 in the scaffold (delta = a^CSF + b)',
        n_params=2,
        drag=ph['Phi^1.15 (discovered) drag'].mean(),
        drag_sd=ph['Phi^1.15 (discovered) drag'].std(ddof=1),
        speed=ph['Phi^1.15 (discovered) speed'].mean(),
        speed_sd=ph['Phi^1.15 (discovered) speed'].std(ddof=1),
        beats_eq15=int((dd < 0).sum()), n_reps=len(ph),
        paired_diff=dd.mean(), paired_sd=dd.std(ddof=1)))
    t = pd.DataFrame(rows).sort_values('drag').reset_index(drop=True)
    print(t.to_string(index=False, float_format=lambda x: f'{x:7.3f}'))
    print(f'\nreference row (paired against): "{REF}"')
    print('code name -> paper symbol: I*_stl -> I*,  '
          'I_ratio_ac -> I_a/I_c,  c -> a fitted constant')
    t.to_csv(os.path.join(OUT, 'P1-4_structures.csv'), index=False)
    return t


def p1_6():
    head('P1-6', 'Sphere deviation of the reported law')
    fin = json.load(open(os.path.join(HS, 'final.json')))
    a, b = float(fin['a']), float(fin['b'])
    d = H.load()
    # the exact sphere, not the meshed sphere rows: a tessellated
    # sphere misses Phi = 1 by 3e-4, which shifts the H-S Newton
    # plateau and the deviation by several points
    sph = sel.sphere_row(d[d.family.str.endswith(':sphere')])
    grid = np.logspace(-1, 4, 40)
    expr = f'{a!r} ** CSF - ({b!r})'
    ok, dev = sel.sphere_admissible(
        lambda R: H.cd_of(sph, expr, 1.0, H.FULL, Re=R), grid, tol=0.10)
    print(f'3D, 40-point grid 0.1..1e4 : median deviation '
          f'{dev*100:.4f} %  -> {dev*100:.1f} %   admissible={ok}')
    print(f'   final.json sphere_dev   : {fin["sphere_dev"]*100:.4f} %')
    print(f'10^delta at CSF = 1 (sphere / circular silhouette) : '
          f'{10**(a-b):.6f}  -> {10**(a-b):.2f}')
    print(f'10^delta at CSF -> 0                               : '
          f'{10**(1-b):.6f}  -> {10**(1-b):.2f}')
    # 2D: the circular silhouette, Part 1 constants, scaffold of eq. (16)
    try:
        import p3_slots as S
        d2 = pd.read_csv(os.path.join(P, 'results_2D_armB' + _TAG,
                                     'p3_frame.csv'))
        row = sel.sphere_row(d2[d2.family.str.endswith(':sphere')],
                             two_d=True)
        e2 = f'{a!r} ** csf2 - ({b!r})'
        ok2, dev2 = sel.sphere_admissible(
            lambda R: S.cd_of(row, e2, 1.0, S.VOCAB, Re=R), grid, tol=0.10)
        print(f'2D, circular silhouette, Part 1 constants : '
              f'{dev2*100:.4f} %  -> {dev2*100:.1f} %   admissible={ok2}')
    except Exception as e:                               # noqa: BLE001
        print(f'2D leg failed: {type(e).__name__}: {e}')
    return a, b


def p1_8():
    head('P1-8', 'Phi^1.15 against the incumbent (held-out, paired)')
    t = csv('phi_slot_cv.csv')
    for q in ('drag', 'speed'):
        inc = t[f'Phi (incumbent) {q}']
        new = t[f'Phi^1.15 (discovered) {q}']
        d_ = inc - new                      # positive = Phi^1.15 better
        print(f'{q:6s} incumbent {inc.mean():6.3f} +- {inc.std(ddof=1):.3f}'
              f'   Phi^1.15 {new.mean():6.3f} +- {new.std(ddof=1):.3f}'
              f'   gain {d_.mean():+.3f} +- {d_.std(ddof=1):.3f}'
              f'   better in {int((d_ > 0).sum())}/{len(t)}')
    return t


def p1_13():
    head('P1-13', 'Unsteady extensions (constants frozen)')
    u = csv('unsteady_extension.csv')
    g = u.groupby(u.columns[0])[['drag', 'speed']].mean()
    g['npar'] = u.groupby(u.columns[0])['npar'].first()
    print(g.to_string(float_format=lambda x: f'{x:8.4f}'))
    base = g.loc['Part 1 (published)']
    worst = g.drag.max()
    print(f'\nbest - worst in drag: {worst:.4f} - {base.drag:.4f} = '
          f'{worst - base.drag:.4f}')
    return g


def p1_14():
    head('P1-14', 'CSF range')
    d = H.load()
    cs_hs, ct, newt, w, sl = H.parts(d)
    base = cs_hs/d.Re.values + ct/np.sqrt(d.Re.values)
    t_ = (d.Cd.values - base)/newt
    phiN = newt/(base + newt)
    fit = (t_ > 0.05) & (phiN > 0.3)
    for lab, m in (('all 1186 runs', np.ones(len(d), bool)),
                   ('rows with phi_N > 0.3', phiN > 0.3),
                   ('fitted rows (phi_N>0.3 and t>0.05)', fit)):
        c = d.CSF.values[m]
        print(f'{lab:36s} n={m.sum():4d}  CSF {c.min():.4f} .. '
              f'{c.max():.4f}   median {np.median(c):.4f}')
    for camp in ('TRAIL', 'Kobschall', 'Tatsii'):
        c = d.loc[d.campaign == camp, 'CSF']
        print(f'  {camp:12s} CSF {c.min():.4f} .. {c.max():.4f}')
    sph = d[d.family.str.endswith(':sphere')]
    print(f'  spheres      CSF {sph.CSF.min():.4f} .. {sph.CSF.max():.4f}')
    print('\nmanuscript says "the data reach CSF = 0.92" -- see report')


def p1_16():
    head('P1-16', 'Gated particles')
    d = H.load()
    w = H.gate(d)
    g = d[w > 0.5]
    print(f'particles in the frame        : {d.group.nunique()}')
    print(f'gated particles (w > 0.5)     : {g.group.nunique()}')
    print(f'gated runs                    : {len(g)}')
    print(f'families of the gated set     : '
          f'{sorted(g.family.unique())}')
    p = 1.0/np.clip(d.flatness.values*d.elongation.values, 1e-4, None)
    gated = (w > 0.5)
    print(f'all gated rows have p > 10    : {bool((p[gated] > 10).all())}'
          f'   (min p among gated = {p[gated].min():.2f})')
    print(f'rows with p > 10 but not gated: {int(((p > 10) & ~gated).sum())}')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    p1_1(); p1_2(); p1_3(); p1_4(); p1_6(); p1_8()
    p1_13(); p1_14(); p1_16()
    print(f'\n-> {OUT}')
