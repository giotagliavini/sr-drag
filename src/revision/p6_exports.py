#!/usr/bin/env python3
"""Exports the held-out data behind the revised figures and tables as CSV,
so the tables and text can be checked against them. Nothing here is
in-sample.

    python src/revision/p6_exports.py

Writes results/revision_2026-10-27<TAG>/D1_heldout_by_dataset.csv ...
D6_fig3d_fibers.csv. D4 and D5 read the P2_*.csv files the Part 2 scripts
put in the same folder.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
sys.path.insert(0, HERE)
import p1_hs as H                                        # noqa: E402
import p1_law                                            # noqa: E402
import p1_structures as ST                               # noqa: E402
from p6_basis import basis, NAME                         # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
DSETS = ['TRAIL', 'Kobschall', 'Tatsii fibers', 'Tatsii spheres']
# row order of D1
ROWS = ['SR-3D, search procedure', 'SR-3D, equation (1)',
        'Holzer & Sommerfeld (2008)', 'McCorquodale & Westbrook (2021)',
        'Heymsfield & Westbrook (2010)', 'Condo-Colcha et al. (2026)',
        'Bagheri & Bonadonna (2016)', 'Kalman & Portnikov (2024)',
        'Clift & Gauvin (1971)']


def d1():
    """Held-out MAPE by dataset, the basis of the accuracy and parity
    figures."""
    B = basis()
    out = []
    for ln in ROWS:
        if ln not in B.names:
            continue
        r = dict(formulation=NAME.get(ln, ln), source_row=ln)
        for ds in DSETS + ['all']:
            m = B.masks[ds]
            for q, tag in (('drag', 'Cd'), ('speed', 'vt')):
                mu, sd, n = B.mape(ln, m, q)
                r[f'{ds}_{tag}'] = mu
                r[f'{ds}_{tag}_sd'] = sd
                r[f'{ds}_n_reps'] = n
        out.append(r)
    t = pd.DataFrame(out)
    p = os.path.join(OUT, 'D1_heldout_by_dataset.csv')
    t.to_csv(p, index=False)
    print(f'D1  {len(t)} formulations x {len(DSETS)+1} subsets -> {p}')
    return t


def d6():
    """Held-out C_D error on the fiber families with and without the
    slender-body term.

    kappa = 0 is eq. (1) with the H-S viscous coefficient alone, kappa = 1
    the blend of eq. (11). The two constants are refitted on each
    repetition's training families separately for each kappa, so neither
    borrows the other's constants.
    """
    B = basis()
    d, folds = B.d, B.folds
    fn, p0 = p1_law.fn3()[0], list(p1_law.fn3()[1])
    sr = ST.sphere_row_cached()
    fib = B.masks['Tatsii fibers']
    fams = [f for f in ['Tatsii:cyl', 'Tatsii:quarter', 'Tatsii:semi']
            if (d.family == f).any()]
    groups = [(f.split(':')[1], (d.family == f).values & fib)
              for f in fams] + [('all fibers', fib)]
    acc = {(g, k): [] for g, _ in groups for k in (0.0, 1.0)}
    for rep in sorted(folds.rep.unique()):
        te = set(folds[(folds.rep == rep) & (folds.split == 'test')].group)
        tr = set(folds[(folds.rep == rep) & (folds.split == 'train')].group)
        held = d.group.isin(te).values
        train = d[d.group.isin(tr)]
        for k in (0.0, 1.0):
            p = ST.fit(fn, p0, train, kappa=k, sphere_row=sr)
            cd, _ = _predict(fn, p, d, k)
            for g, gm in groups:
                sel = gm & held
                if sel.any():
                    acc[(g, k)].append(H.mape(cd[sel], d.Cd.values[sel]))
    out = []
    for g, gm in groups:
        for k in (0.0, 1.0):
            a = np.array(acc[(g, k)], float)
            out.append(dict(family=g, kappa=int(k), runs=int(gm.sum()),
                            heldout_Cd_mape=float(a.mean()),
                            sd=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                            n_reps=len(a)))
    t = pd.DataFrame(out)
    p = os.path.join(OUT, 'D6_fig3d_fibers.csv')
    t.to_csv(p, index=False)
    print(f'D6  {len(t)} rows -> {p}')
    return t


def d2():
    """Descriptor usage counts across repetitions, plus how often each was
    the only descriptor in the selected expression."""
    import json
    import glob
    TB = os.path.join(P, 'results', 'p1_hs' + _TAG, 'paper_tables')
    t = pd.read_csv(os.path.join(TB, 'feature_usage.csv'))
    six = list(t.feature)
    alone = {f: 0 for f in six}
    for js in sorted(glob.glob(os.path.join(P, 'results', 'p1_hs' + _TAG,
                                            'rep*', 'selection.json'))):
        sel = json.load(open(js))
        g = sel.get('g', '')
        used = [f for f in six if f in g]
        if len(used) == 1:
            alone[used[0]] += 1
    t['reps_selected_alone'] = [alone[f] for f in six]
    t = t[['feature', 'reps_admissible', 'reps_selected',
           'reps_selected_alone', 'median_BIC_gap', 'reps_total']]
    p_ = os.path.join(OUT, 'D2_descriptor_counts.csv')
    t.to_csv(p_, index=False)
    print(f'D2  {len(t)} descriptors -> {p_}')
    return t


def d4():
    """Part 2 by dataset with spreads (Table 3), and the cost of the
    silhouettes."""
    g = pd.read_csv(os.path.join(OUT, 'P2_campaign_full.csv'))
    keep = ['campaign', 'law', 'n_reps', 'drag_flake', 'drag_flake_sd',
            'speed_flake', 'speed_flake_sd', 'Mm_err', 'Mm_sd',
            'Vm_err', 'Vm_sd', 'R_err', 'R_sd']
    g = g[[c for c in keep if c in g.columns]].copy()
    g = g.rename(columns={'Vm_err': 'vm_err', 'Vm_sd': 'vm_sd'})
    lad = pd.read_csv(os.path.join(OUT, 'P2_ladder.csv'))
    lk = [c for c in ['campaign', 'label', 'n_runs3', 'n_reps3',
                      'drag3D', 'drag3D_sd', 'speed3D', 'speed3D_sd',
                      'drag_cost', 'drag_cost_sd', 'speed_cost',
                      'speed_cost_sd'] if c in lad.columns]
    lad = lad[lk]
    p_ = os.path.join(OUT, 'D4_part2_by_dataset.csv')
    g.to_csv(p_, index=False)
    p2 = os.path.join(OUT, 'D4b_part2_cost.csv')
    lad.to_csv(p2, index=False)
    print(f'D4  {len(g)} rows -> {p_};  {len(lad)} cost rows -> {p2}')
    return g, lad


def d5():
    """Field retrieval by hydrometeor class (Table S11), with the
    all-class rows."""
    bc = pd.read_csv(os.path.join(OUT, 'P2_deploy_byclass.csv'))
    al = pd.read_csv(os.path.join(OUT, 'P2_deploy_allclass_rows.csv'))
    cols = ['cls', 'n', 'SR-2D', 'scaffold', 'H-W', 'gap', 'rho_SR',
            'rho_HW', 'gate_pct']
    t = pd.concat([bc[[c for c in cols if c in bc.columns]],
                   al[[c for c in cols if c in al.columns]]],
                  ignore_index=True)
    t = t.rename(columns={'scaffold': 'H-S', 'cls': 'class',
                          'gap': 'SR2D_minus_HW'})
    p_ = os.path.join(OUT, 'D5_field_by_class.csv')
    t.to_csv(p_, index=False)
    print(f'D5  {len(t)} rows -> {p_}')
    return t


def _predict(fn, p, d, kappa):
    """(Cd, v) with the scaffold at this kappa, as in p1_structures.score."""
    cs_hs, ct, newt, w, sl = H.parts(d)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    with np.errstate(all='ignore'):
        NG = newt*10.0**np.clip(fn(p, d), -3, 3)
        cd = cs/d.Re.values + ct/np.sqrt(d.Re.values) + NG
    X = d.X.values
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(80):
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return cd, np.sqrt(lo*hi)*d.nu.values/d.D.values


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    t1 = d1()
    print()
    print(t1[['formulation', 'all_Cd', 'all_vt', 'TRAIL_Cd',
              'Kobschall_Cd', 'Tatsii fibers_Cd']].to_string(
        index=False, float_format=lambda x: f'{x:7.2f}'))
    print()
    t6 = d6()
    print(t6.to_string(index=False, float_format=lambda x: f'{x:7.2f}'))
    print()
    t2 = d2()
    print(t2.to_string(index=False))
    d4()
    d5()
