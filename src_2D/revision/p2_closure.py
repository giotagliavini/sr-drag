#!/usr/bin/env python3
"""Exchange of inputs between 3D and 2D in the forward model, by
consistent groups and in both directions (Table S9).

Swapping the four descriptors alone leaves five quantities on the 2D
side: the area conversion factor (exactly 1 in 2D), the slender gate,
the slender-body limit, the Reynolds number and the target, which is
referred to A_cam rather than A_p. The script therefore

  1. prints which quantities are 2D and which 3D for single swaps;
  2. checks closure: all inputs 3D, A_p everywhere, on the same rows and
     folds, must reproduce the Part 1 law to rounding;
  3. swaps whole groups (area, sphericity, CSF, gate) both ways.

P2_merged_frame.csv carries each 2D row beside its 3D row, matched by
position within particle as p3_frame.py built them; shared columns agree
to 2.2e-16. Errors are held-out means over the 20 repetitions.

    python src_2D/revision/p2_closure.py

Writes results/revision_2026-10-27/P2_closure.csv, P2_groups.csv and
P2_groups_family.csv.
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
import p1_law                                            # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
CAMP = {'Kobschall': 'aggregates', 'TRAIL': 'pristine',
        'Tatsii': 'fibres'}

# the Part 1 correction, read from the run that selected it (p1_law)
_G = {}


def _correction():
    return p1_law.expr3()


def correction():
    if not _G:
        _G['v'] = _correction()
    return _G['v']


# every 3D input the correction may use: the group that decides whether
# it is taken from 3D, and the 2D column that replaces it otherwise
SWAP = {'CSF': ('csf', 'csf2'),
        'sphericity': ('sph', 'phi2'),
        'crosswise_sph': ('sph', 'perp2'),
        'epsilon': ('gate', 'eps2'),
        'flatness': ('gate', 'flat2'),
        'elongation': ('gate', 'elong2'),
        'area_ratio': ('gate', 'Ar2')}


def delta_of(d, g3):
    """Evaluate the correction, swapping its inputs the same way the
    rest of the forward model does: a descriptor is 2D unless its
    group is listed in g3."""
    g, feats = correction()
    rep = {k: c for k, (grp, c) in SWAP.items()
           if grp not in g3 and k in feats and c in d.columns}
    sub = d
    if rep:
        sub = d.copy()
        for k, c in rep.items():
            sub[k] = d[c].values
    return np.asarray(H.on(g, sub, feats), float)

FOCUS = ['Ag', 'R', 'Agg15-30', 'Agg6-10', 'Agg3-5']
# the ten quantities the forward model uses
QTY = ['reference area', 'length scale in Re', 'f_c (conv)',
       'Phi', 'Phi_perp', 'CSF (correction)', 'gate inputs',
       'slender limit', 'Re', 'target C_D']


def head(t):
    print(f'\n{"="*72}\n{t}\n{"="*72}')


def clean(f):
    return str(f).split(':', 1)[1]


def forward(d, a, b, g3, drop_perp=False):
    """Drag, speed and target C_D with the groups in g3 taken from 3D
    and the rest from 2D.

    Groups: 'area' (reference area, d_A/d_eq, conversion factor, length
    in Re), 'sph' (Phi, Phi_perp), 'csf', 'gate' (gate inputs and
    slender limit). a and b are unused; the correction comes from
    delta_of().
    """
    A = 'area' in g3
    # length scale, conversion factor and Reynolds number
    if A:
        Dq = d.D.values/d.d_eq.values
        conv = d.cd_deq_to_exp.values
        R = d.Re.values
        X = d.X.values
        L = d.D.values
        obs = d.Cd.values                 # target on A_p
    else:
        Dq = d.D_obs.values/d.d_A_phys.values
        conv = np.ones(len(d))            # conv_2 == 1 by construction
        R = d.Re_obs.values
        X = d.X_obs.values
        L = d.D_obs.values
        obs = d.Cd_obs.values             # target on A_cam
    phi = np.clip((d.sphericity if 'sph' in g3 else d.phi2).values,
                  1e-4, 1.0)
    perp = np.clip((d.crosswise_sph if 'sph' in g3
                    else d.perp2).values, 1e-4, 1.0)
    csf = (d.CSF if 'csf' in g3 else d.csf2).values
    cs_hs = conv*Dq*(8/np.sqrt(perp) + 16/np.sqrt(phi))
    ct = conv*np.sqrt(Dq)*3.0/phi**0.75
    newt = conv*0.42*10**(0.4*(-np.log10(phi))**0.2)/perp
    if drop_perp:
        # ablation in the last row of Table S9: C_N without its
        # 1/Phi_perp,2 factor, i.e. without the projected-area dependence
        # that makes it a form drag
        newt = newt*perp
    # gate and slender limit
    if 'gate' in g3:
        # cs_theory_v2 returns the blended (1-w) cs_hs + w cs_sl;
        # recover cs_sl by dividing out w, as p1_hs.parts does, or the
        # blend of eq. (11) below is applied twice
        pr = 1.0/np.clip(d.flatness.values*d.elongation.values,
                         1e-4, None)
        w = (1.0/(1.0 + np.exp(-3.0*(np.log(pr) - np.log(10.0))))
             / (1.0 + np.exp(-60.0*(d.epsilon.values - 0.85))))
        blend = np.asarray(H.cs_theory_v2(d), float)
        with np.errstate(all='ignore'):
            sl = np.where(w > 1e-6,
                          cs_hs + (blend - cs_hs)/np.clip(w, 1e-6, None),
                          cs_hs)
    else:
        pr = 1.0/np.clip(d.flat2.values*d.elong2.values, 1e-4, None)
        w = (1.0/(1.0 + np.exp(-3.0*(np.log(pr) - np.log(10.0))))
             / (1.0 + np.exp(-60.0*(d.eps2.values - 0.85)))
             / (1.0 + np.exp(-6.0*(np.log(np.clip(d.D_spread.values,
                                                  1e-6, None))
                                   - np.log(1.3)))))
        sl = 32.0/(np.clip(d.Ar2.values, 1e-4, None)
                   * (np.log(2.0*pr) + 0.146))
    cs = (1 - w)*cs_hs + w*sl
    NG = newt*10.0**np.clip(delta_of(d, g3), -3, 3)
    cd = cs/R + ct/np.sqrt(R) + NG
    lo, hi = np.full(len(d), 1e-4), np.full(len(d), 1e7)
    for _ in range(90):
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    v = np.sqrt(lo*hi)*d.nu.values/L
    return cd, v, obs


def heldout(d, folds, cd, v, obs, mask):
    dr, sp = [], []
    for r_ in sorted(folds.rep.unique()):
        te = set(folds[(folds.rep == r_)
                       & (folds.split == 'test')].group)
        k = d.group.isin(te).values & mask
        if k.sum() < 5:
            continue
        dr.append(H.mape(cd[k], obs[k]))
        sp.append(H.mape(v[k], d.v.values[k]))
    return (np.mean(dr), np.mean(sp), len(dr)) if dr else (np.nan,)*3


def main():
    d = pd.read_csv(os.path.join(OUT, 'P2_merged_frame.csv'))
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG, 'folds.csv'))
    fin = json.load(open(os.path.join(P, 'results', 'p1_hs' + _TAG,
                                      'final.json')))
    a, b = float(fin['a']), float(fin['b'])
    print(f'{len(d)} runs, {d.group.nunique()} particles, '
          f'{d.family.nunique()} families; resampling unit = particle')

    head('1. Inventory of the old Table M')
    inv = pd.DataFrame(
        [['none (Part 2)'] + ['2D']*10,
         ['d_A -> d_eq', '2D', '3D', '2D (=1)', '2D', '2D', '2D',
          '2D', '2D', '2D', '2D'],
         ['Phi_2 -> Phi', '2D', '2D', '2D (=1)', '3D', '2D', '2D',
          '2D', '2D', '2D', '2D'],
         ['Phi_perp,2 -> Phi_perp', '2D', '2D', '2D (=1)', '2D',
          '3D', '2D', '2D', '2D', '2D', '2D'],
         ['csf_2 -> CSF', '2D', '2D', '2D (=1)', '2D', '2D', '3D',
          '2D', '2D', '2D', '2D'],
         ['"all four"', '2D', '3D', '2D (=1)', '3D', '3D', '3D',
          '2D', '2D', '2D', '2D']],
        columns=['row'] + QTY)
    pd.set_option('display.width', 260)
    print(inv.to_string(index=False))
    print('\nFive quantities stayed 2D in every row, the reference')
    print('area and the target among them, so no row of Table M was')
    print('the Part 1 law. The row labelled "all four" mixed a drag')
    print('coefficient built on A_p with a target on A_cam.')

    head('2. Closure: all inputs 3D, A_p everywhere')
    ALL = {'area', 'sph', 'csf', 'gate'}
    cd, v, obs = forward(d, a, b, ALL)
    # the same thing straight from p1_hs, as an independent path
    g1, gf = correction()
    cd_ref = H.cd_of(d, g1, 1.0, gf)
    v_ref = H.speed(d, g1, 1.0, gf)
    print(f'  max |forward/p1_hs - 1|: drag '
          f'{np.nanmax(np.abs(cd/cd_ref - 1)):.2e}, speed '
          f'{np.nanmax(np.abs(v/v_ref - 1)):.2e}')
    rows = []
    for c, lab in CAMP.items():
        m = (d.campaign == c).values
        dr, sp, n = heldout(d, folds, cd, v, obs, m)
        dr2, sp2, _ = heldout(d, folds, cd_ref, v_ref, d.Cd.values, m)
        rows.append(dict(campaign=lab, n_reps=n, drag=dr, speed=sp,
                         drag_p1hs=dr2, speed_p1hs=sp2,
                         d_drag=dr - dr2, d_speed=sp - sp2))
    t = pd.DataFrame(rows)
    print()
    print(t.to_string(index=False, float_format=lambda x: f'{x:9.4f}'))
    ok = np.allclose(t.d_drag, 0, atol=1e-9) and \
        np.allclose(t.d_speed, 0, atol=1e-9)
    print(f'\n  CLOSURE {"PASSES" if ok else "FAILS"}: the all-3D '
          f'forward model reproduces the Part 1 law exactly.')
    t.to_csv(os.path.join(OUT, 'P2_closure.csv'), index=False)

    head('3. Grouped swaps, both directions')
    GR = [('Part 2, all 2D', set()),
          ('+ area group (ref area, d_A, f_c, Re length)', {'area'}),
          ('+ sphericity group (Phi, Phi_perp)', {'sph'}),
          ('+ correction input (CSF)', {'csf'}),
          ('+ gate and slender limit', {'gate'}),
          ('Part 1, all 3D', ALL),
          ('all 3D minus area group', ALL - {'area'}),
          ('all 3D minus sphericity group', ALL - {'sph'}),
          ('all 3D minus correction input', ALL - {'csf'}),
          ('all 3D minus gate', ALL - {'gate'})]
    rows, frows = [], []
    for lab, g3 in GR:
        cd, v, obs = forward(d, a, b, g3)
        for c, cl in CAMP.items():
            m = (d.campaign == c).values
            dr, sp, n = heldout(d, folds, cd, v, obs, m)
            rows.append(dict(swap=lab, campaign=cl, drag=dr, speed=sp))
        for fam in sorted(d.family.unique()):
            if clean(fam) not in FOCUS:
                continue
            m = (d.family == fam).values
            dr, sp, n = heldout(d, folds, cd, v, obs, m)
            frows.append(dict(swap=lab, family=clean(fam),
                              drag=dr, speed=sp))
    # the 1/Phi_perp,2 ablation, on 2D inputs throughout
    cd, v, obs = forward(d, a, b, set(), drop_perp=True)
    for c, cl in CAMP.items():
        m = (d.campaign == c).values
        dr, sp, n = heldout(d, folds, cd, v, obs, m)
        rows.append(dict(swap='2D inputs, 1/Phi_perp,2 removed from C_N',
                         campaign=cl, drag=dr, speed=sp))
    t2 = pd.DataFrame(rows)
    for q in ('speed', 'drag'):
        pv = t2.pivot_table(index='swap', columns='campaign', values=q)
        pv = pv.reindex([g for g, _ in GR]
                        + ['2D inputs, 1/Phi_perp,2 removed from C_N'])[
            ['aggregates', 'pristine', 'fibres']]
        print(f'\n{q} error (%), held out')
        print(pv.to_string(float_format=lambda x: f'{x:9.1f}'))
    t2.to_csv(os.path.join(OUT, 'P2_groups.csv'), index=False)
    t3 = pd.DataFrame(frows)
    print('\nfall speed, the families the checklist names')
    pv = t3.pivot_table(index='swap', columns='family', values='speed')
    print(pv.reindex([g for g, _ in GR])[
        [f for f in FOCUS if f in pv.columns]].to_string(
            float_format=lambda x: f'{x:8.1f}'))
    t3.to_csv(os.path.join(OUT, 'P2_groups_family.csv'), index=False)


if __name__ == '__main__':
    main()
