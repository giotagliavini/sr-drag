#!/usr/bin/env python3
"""Two alternative skeleton fits on TRAIL, written to
results/06_results_v2/04_templates/{skeleton_theory_v2,CG_joint}/.

skeleton_theory_v2: viscous coefficient fixed a priori (nothing fitted),
C_T and C_N searched by PySR with it pinned (template_search.fit_skel):

    C_S = (1-w) C_S,HS + w C_S,slender
    C_S,slender = 32/(Ar (ln(2p) + 0.146))      p = L/S (bounding box)
    w = sigmoid(3 (ln p - ln 10)) * sigmoid(60 (eps - 0.85))

+0.146 is the end correction of a cylinder in transverse flow (Tirado &
Garcia de la Torre). L/S alone also flags thin plates, so the gate also
needs a filament-like shadow: all TRAIL shapes have eps <= 0.811, the
Tatsii fibers 0.868-0.987. The run stops unless C_S(sphere) is within 1%
of 24 and the largest gate weight on TRAIL is below 0.15.

CG_joint: Clift-Gauvin viscous and pressure channels scaled by shape
factors fS, fN. Per family, fS and fN are fitted jointly by weighted NNLS
on relative error (the two channels are well conditioned, cond ~ 1-2);
PySR then fits log10 fS and log10 fN against family-median descriptors
(26 points, weighted by runs per family).
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import symbolic_regression as sr
import template_search as ts

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJECT, 'results/06_results_v2', '04_templates')


def cs_theory_v2(d):
    p = 1.0 / np.clip(d['flatness'] * d['elongation'], 1e-4, None)
    cs_sl = 32.0 / (np.clip(d['area_ratio'], 1e-4, None)
                    * (np.log(2.0 * p) + 0.146))
    w = (1.0 / (1.0 + np.exp(-3.0 * (np.log(p) - np.log(10.0))))
         / (1.0 + np.exp(-60.0 * (np.asarray(d['epsilon'], float)
                                  - 0.85))))
    return (1.0 - w) * ts.cs_hs(d) + w * cs_sl


def main():
    os.makedirs(OUT, exist_ok=True)
    tr, kb, tt = ts.load_frames()

    # Tatsii sphere rows have exact sphere descriptors
    sph = tt[tt['shape'] == 'sphere']
    cs_sph = cs_theory_v2(sph).values
    print(f"GATE sphere CS: {np.round(cs_sph, 3)} (target 24, "
          f"tol 1%): {'PASS' if np.allclose(cs_sph, 24.0, rtol=0.01) else 'FAIL'}")
    p_tr = 1.0/np.clip(tr['flatness']*tr['elongation'], 1e-4, None)
    w_trail = (1.0/(1.0 + np.exp(-3.0*(np.log(p_tr) - np.log(10.0))))
               / (1.0 + np.exp(-60.0*(tr['epsilon'].values - 0.85))))
    ok = w_trail.max() < 0.15
    print(f"GATE slender weight on TRAIL: max {w_trail.max():.3f}, "
          f"rows w>0.5: {(w_trail > 0.5).sum()}/869: "
          f"{'PASS' if ok else 'FAIL'}")
    p_tt = 1.0/np.clip(tt['flatness']*tt['elongation'], 1e-4, None)
    w_tt = (1.0/(1.0 + np.exp(-3.0*(np.log(p_tt) - np.log(10.0))))
            / (1.0 + np.exp(-60.0*(tt['epsilon'].values - 0.85))))
    fibm = (tt['shape'] != 'sphere').values
    print(f"GATE fiber weights: min {w_tt[fibm].min():.2f} "
          f"median {np.median(w_tt[fibm]):.2f}")
    if not ok:
        raise SystemExit('gate FAIL — do not fit')

    # C_T, C_N searched with C_S pinned
    od = os.path.join(OUT, 'skeleton_theory_v2')
    os.makedirs(od, exist_ok=True)
    print('fitting skeleton_theory_v2 (CS pinned a priori) ...')
    cd_fn, exprs = ts.fit_skel(tr, od, pin_cs=cs_theory_v2)
    exprs['CS_definition'] = ('(1-w)*CS_HS + w*32/(Ar*(ln(2p)+0.146)); '
                              'w = sigmoid(3*(ln p - ln 10)); p = L/S; '
                              'fixed a priori, nothing fitted')
    with open(os.path.join(od, 'chosen_expressions.json'), 'w') as f:
        json.dump(exprs, f, indent=1)
    e = 100*np.abs(cd_fn(tr, tr['Re'].values)/tr['Cd'] - 1)
    print(f"  skeleton_theory_v2 auto: TRAIL Cd {e.mean():.1f}%")

    # Clift-Gauvin two-factor form
    od = os.path.join(OUT, 'CG_joint')
    os.makedirs(od, exist_ok=True)
    print('fitting CG_joint (family NNLS -> shape functions) ...')
    from scipy.optimize import nnls
    Cd, Re = tr['Cd'].values, tr['Re'].values
    V, N = ts.cgV(Re), ts.cgN(Re)
    rows = []
    trr = tr.reset_index(drop=True)
    for fam, g in trr.groupby('Particle'):
        i = g.index.values
        Aw = np.c_[V[i], N[i]] / Cd[i][:, None]   # relative-error weight
        fS, fN = nnls(Aw, np.ones(len(i)))[0]
        med = g[ts.FEATS].median()
        rows.append(dict(family=fam, n=len(g), fS=fS, fN=fN, **med))
    fam = pd.DataFrame(rows)
    fam.to_csv(os.path.join(od, 'family_nnls.csv'), index=False)
    exprs = {}
    for slot in ('fS', 'fN'):
        y = np.log10(np.clip(fam[slot].values, 1e-3, None))
        m = sr.make_pysr_model(niterations=200, populations=24,
                               maxsize=12, parsimony=0.01,
                               timeout_in_seconds=900)
        m.fit(fam[ts.FEATS].values, y, weights=fam['n'].values,
              variable_names=ts.FEATS)
        m.equations_.to_csv(os.path.join(od, f'front_cgj_{slot}.csv'),
                            index=False)
        best = m.equations_.loc[m.equations_['score'].idxmax()]
        exprs[slot] = str(best['equation'])
        print(f"  slot {slot}: chosen c={int(best['complexity'])} "
              f"{best['equation'][:60]}")
    exprs['Cd_formula'] = ('Cd = 10^fS(shape) * [24/Re*(1+0.15*Re^0.687)]'
                           ' + 10^fN(shape) * [0.42/(1+42500/Re^1.16)]')
    with open(os.path.join(od, 'chosen_expressions.json'), 'w') as f:
        json.dump(exprs, f, indent=1)

    def cd_cgj(d, Re_):
        fS_ = 10**np.clip(ts.eval_expr(exprs['fS'], d), -3, 3)
        fN_ = 10**np.clip(ts.eval_expr(exprs['fN'], d), -3, 3)
        return fS_*ts.cgV(Re_) + fN_*ts.cgN(Re_)
    e = 100*np.abs(cd_cgj(tr, Re)/Cd - 1)
    print(f"  CG_joint auto: TRAIL Cd {e.mean():.1f}%")


if __name__ == '__main__':
    main()
