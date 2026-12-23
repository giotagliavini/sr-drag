#!/usr/bin/env python3
"""Held-out scores of Part 1: per campaign (Table 3), M-W inside and
outside its validity window, bias (Table S6), fall regime and the W
gate (Table S9), the slender-body term on fibres, and a per-family
recount.

Two SR-3D rows throughout: "search procedure", the expression each
repetition selected (its selection.json), and "equation (1)", which is
eq. (18) with a and b refitted on that repetition's training families.
The published formulations fit nothing, so for them the fold only
decides which rows are scored.

Writes the P1-*.csv files to results/revision_2026-10-27<TAG>/.

    python src/revision/p1_heldout.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
# P1_TAG isolates a rerun: tagged inputs and outputs, so the main run
# is never overwritten
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
import p1_hs as H                                        # noqa: E402
import p1_law
import p1_models as M                                    # noqa: E402
import p1_structures as ST                               # noqa: E402

HS = os.path.join(P, 'results', 'p1_hs' + _TAG)
TB = os.path.join(HS, 'paper_tables')
OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)

PUB = ['H-S', 'M-W', 'H-W', 'C-C', 'B-B', 'K-P', 'C-G']
PROC, EQ15 = 'SR-3D, search procedure', 'SR-3D, equation (1)'
# fibre-specific and fits nothing, so scored like the published laws;
# the prediction is p1_fibres.tatsii. Only its fibre column is reported.
TATSII = 'Tatsii et al. (2024)'
STEADY = ('Stable', 'Stable-turn', 'Near stable')


def head(k, t):
    print(f'\n{"="*72}\n{k}  {t}\n{"="*72}')


def eq15(p, d):
    return p1_law.eval_params(p, d)


def predict(fn, p, d, kappa=1.0):
    """(Cd, v) on every row of d, the same algebra as p1_structures."""
    cs_hs, ct, newt, w, sl = H.parts(d)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    with np.errstate(all='ignore'):
        g = np.clip(fn(p, d), -3, 3)
        NG = newt*10.0**g
        cd = cs/d.Re.values + ct/np.sqrt(d.Re.values) + NG
    X = d.X.values
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(80):
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return cd, np.sqrt(lo*hi)*d.nu.values/d.D.values


def subsets(d):
    """Named row masks: campaigns, with Tatsii split fiber/sphere."""
    sph = d.family.str.endswith(':sphere').values
    tat = (d.campaign == 'Tatsii').values
    return {
        'TRAIL': (d.campaign == 'TRAIL').values,
        'Kobschall': (d.campaign == 'Kobschall').values,
        'Tatsii fibers': tat & ~sph,
        'Tatsii spheres': tat & sph,
        'all': np.ones(len(d), bool),
    }


def build(d, folds):
    """Per-repetition held-out predictions for every formulation."""
    # Only repetitions with an admissible expression have a
    # selection.json, so the search-procedure row is reported as k of
    # 20. Every other row either refits under the sphere condition
    # (p1_structures.fit applies the barrier; unconstrained per-split
    # refits often violate condition (iii)) or fits nothing, so it is
    # scored on all 20 folds.
    all_reps = sorted(folds.rep.unique())
    reps = [r for r in all_reps
            if os.path.exists(os.path.join(HS, f'rep{r}',
                                           'selection.json'))]
    print(f'  admissible repetitions: {len(reps)} of {len(all_reps)}'
          + ('' if len(reps) == len(all_reps)
             else '   (no admissible expression in '
                  + ', '.join(f'rep{r}' for r in all_reps
                              if r not in reps) + ')'))
    print(f'  the search-procedure row is averaged over those '
          f'{len(reps)}; every other row over all {len(all_reps)}')
    pub = {M.LONG.get(n, n): v for n, v in M.predictions(d, PUB).items()}
    from p1_fibres import tatsii                          # noqa: E402
    pub[TATSII] = tatsii(d)
    out = []
    for r in all_reps:
        te = set(folds[(folds.rep == r) & (folds.split == 'test')].group)
        tr = set(folds[(folds.rep == r) & (folds.split == 'train')].group)
        m = d.group.isin(te).values
        train = d[d.group.isin(tr)]
        preds = {}
        if r in reps:
            sj = json.load(open(os.path.join(HS, f'rep{r}',
                                             'selection.json')))
            preds[PROC] = (H.cd_of(d, sj['g'], sj['kappa'], H.FULL),
                           H.speed(d, sj['g'], sj['kappa'], H.FULL))
        # start from p1_law's own constants: its template
        # ((@0#)^CSF) + (-@1#) negates the second parameter, and a
        # start with the wrong sign puts delta far outside the sphere
        # window, where the constrained fit stalls
        p = ST.fit(eq15, list(p1_law.fn3()[1]), train)
        preds[EQ15] = predict(eq15, p, d)
        preds.update(pub)
        out.append((r, m, preds))
    return out, [PROC, EQ15] + list(pub.keys())


def have(per_rep, n):
    """The repetitions in which formulation n is defined.

    Only the search-procedure row can be missing, in the folds whose
    search returned no admissible expression."""
    return [(r, m, p) for r, m, p in per_rep if p.get(n) is not None]


def mape_tab(d, per_rep, names, masks, label, fname):
    """mean +- std over repetitions of the held-out MAPE, per subset."""
    rows = []
    for n in names:
        rec = dict(formulation=n)
        for sub, sm in masks.items():
            dr, sp = [], []
            for r, m, preds in have(per_rep, n):
                k = m & sm
                if k.sum() < 5:
                    continue
                cd, v = preds[n]
                dr.append(H.mape(cd[k], d.Cd.values[k]))
                sp.append(H.mape(v[k], d.v.values[k]))
            if dr:
                rec[f'{sub} drag'] = np.mean(dr)
                rec[f'{sub} drag sd'] = np.std(dr, ddof=1)
                rec[f'{sub} speed'] = np.mean(sp)
                rec[f'{sub} speed sd'] = np.std(sp, ddof=1)
                rec[f'{sub} n_reps'] = len(dr)
        rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, fname), index=False)
    cols = ['formulation'] + [c for c in t.columns
                              if c.endswith(('drag', 'speed'))]
    print(f'\n{label}  (mean over repetitions; sd and n_reps in the CSV)')
    print(t[cols].to_string(index=False,
                            float_format=lambda x: f'{x:7.2f}'))
    return t


def p1_9(d, per_rep, names):
    head('P1-9', 'Held-out MAPE per campaign')
    t = mape_tab(d, per_rep, names, subsets(d),
                 'held-out, by campaign', 'P1-9_per_campaign_heldout.csv')
    mw = [n for n in names if n.startswith('McCorq')][0]
    r = t[t.formulation == mw].iloc[0]
    print(f'\nM-W held out on TRAIL           : {r["TRAIL drag"]:.2f} / '
          f'{r["TRAIL speed"]:.2f}   (manuscript 14.4 / 8.3)')
    oth = []
    for r_, m, preds in per_rep:
        k = m & (d.campaign != 'TRAIL').values
        cd, v = preds[mw]
        oth.append((H.mape(cd[k], d.Cd.values[k]),
                    H.mape(v[k], d.v.values[k])))
    oth = np.array(oth)
    print(f'M-W held out on the other two   : {oth[:,0].mean():.2f} / '
          f'{oth[:,1].mean():.2f}   (manuscript 35.6 / 22.1)')
    return t


def p1_9_window(d, per_rep, names):
    """M-W inside and outside its stated validity window."""
    head('P1-9b', 'M-W inside and outside its stated validity')
    # McCorquodale and Westbrook state their window on the flow and
    # the silhouette, not on the convex hull: 1 < Re_d < 1e3 and
    # 0.2 <= A_r <= 0.83, Re_d on the volume-equivalent diameter
    # (see drag_correlations.py). The frame's Re is on D_max.
    Re_d = d.Re.values*d.d_eq.values/d.D.values
    ar = d.area_ratio.values
    hr = (Re_d > 1) & (Re_d < 1e3) & (ar >= 0.2) & (ar <= 0.83)
    print('window: 1 < Re_d < 1e3 and 0.2 <= A_r <= 0.83 '
          '(McCorquodale and Westbrook 2021, via '
          'src/drag_correlations.py:312)')
    print(f'Re_d over the frame: {Re_d.min():.2f} .. {Re_d.max():.0f};  '
          f'A_r {ar.min():.3f} .. {ar.max():.3f}')
    for camp in ('TRAIL', 'Kobschall', 'Tatsii'):
        c = (d.campaign == camp).values
        print(f'  inside the window, {camp:10s}: '
              f'{100*hr[c].mean():5.1f} % of {int(c.sum())} runs')
    mw = [n for n in names if n.startswith('McCorq')][0]
    sr = [n for n in names if n.startswith('SR-3D, equation')][0]
    rows = []
    for lab, sm in (('inside the stated validity', hr),
                    ('outside it', ~hr)):
        rec = dict(subset=lab, n_runs=int(sm.sum()),
                   n_particles=d.loc[sm, 'group'].nunique())
        for n in (mw, sr):
            dr = [H.mape(preds[n][0][m & sm], d.Cd.values[m & sm])
                  for _, m, preds in have(per_rep, n)
                  if (m & sm).sum() >= 5]
            sp = [H.mape(preds[n][1][m & sm], d.v.values[m & sm])
                  for _, m, preds in have(per_rep, n)
                  if (m & sm).sum() >= 5]
            rec[f'{n} drag'] = np.mean(dr)
            rec[f'{n} speed'] = np.mean(sp)
            cd0, v0 = per_rep[0][2][n]
            rec[f'{n} drag in-sample'] = H.mape(cd0[sm], d.Cd.values[sm])
        rows.append(rec)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda x: f'{x:8.2f}'))
    print('manuscript: 16.5 (M-W) vs 15.5 (SR-3D) inside, 46.9 outside')
    t.to_csv(os.path.join(OUT, 'P1-9b_mw_window.csv'), index=False)
    return t


def p1_15(d, per_rep, names):
    head('P1-15', 'Bias: median of Cd_pred/Cd_meas and v_pred/v_meas')
    print('per repetition on its held-out families, then mean +- std '
          '(the convention P2-2 uses)')
    rows = []
    for n in names:
        rd, rv = [], []
        for _, m, preds in have(per_rep, n):
            cd, v = preds[n]
            rd.append(np.median(cd[m]/d.Cd.values[m]))
            rv.append(np.median(v[m]/d.v.values[m]))
        rows.append(dict(formulation=n, bias_drag=np.mean(rd),
                         bias_drag_sd=np.std(rd, ddof=1),
                         bias_speed=np.mean(rv),
                         bias_speed_sd=np.std(rv, ddof=1)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda x: f'{x:7.4f}'))
    t.to_csv(os.path.join(OUT, 'P1-15_bias.csv'), index=False)
    return t


def p1_12(d, per_rep, names):
    head('P1-12', 'Fall regime (TRAIL labels)')
    # join the labels by position, as p1_motion.py does: the TRAIL
    # block of the pooled frame is row-aligned with the enriched TRAIL
    # table (asserted on Re). Mapping by family code mislabels most runs.
    import template_search as ts
    tr, _, _ = ts.load_frames()
    is_tr = (d.campaign == 'TRAIL').values
    t = d[is_tr].reset_index(drop=True)
    assert len(t) == len(tr), (len(t), len(tr))
    assert np.allclose(t.Re.values, tr['Re'].values, rtol=1e-6), \
        'TRAIL rows are not aligned with the enriched table'
    lab = np.array(['unlabelled']*len(d), dtype=object)
    lab[is_tr] = tr['Motiontype_verified_by_JS'].fillna(
        'unlabelled').values
    grp = np.where(np.isin(lab, STEADY), 'steady',
                   np.where(lab == 'unlabelled', 'unlabelled', 'unsteady'))
    print('per label: ' + ', '.join(
        f'{k} {int((lab == k).sum())}'
        for k in pd.Series(lab).value_counts().index if k != 'unlabelled'))
    fin = json.load(open(os.path.join(HS, 'final.json')))
    INS = {n: per_rep[0][2].get(n) for n in names}
    INS[EQ15] = predict(eq15, [float(fin['a']), float(fin['b'])], d)
    INS[PROC] = INS[EQ15]          # no single published expression
    rows = []
    for g in ('steady', 'unsteady'):
        sm = (grp == g)
        rec = dict(group=g, n_runs=int(sm.sum()),
                   n_particles=d.loc[sm, 'group'].nunique(),
                   Re_mean=d.Re.values[sm].mean(),
                   Re_median=np.median(d.Re.values[sm]),
                   CSF_mean=d.CSF.values[sm].mean())
        for n in names:
            # in-sample = the reported constants on all 33 families,
            # as in motion_regime.csv
            cd, v = INS[n]
            rec[f'{n} drag in-sample'] = H.mape(cd[sm], d.Cd.values[sm])
            rec[f'{n} speed in-sample'] = H.mape(v[sm], d.v.values[sm])
            dr = [H.mape(preds[n][0][m & sm], d.Cd.values[m & sm])
                  for _, m, preds in have(per_rep, n)
                  if (m & sm).sum() >= 5]
            sp = [H.mape(preds[n][1][m & sm], d.v.values[m & sm])
                  for _, m, preds in have(per_rep, n)
                  if (m & sm).sum() >= 5]
            rec[f'{n} drag held-out'] = np.mean(dr)
            rec[f'{n} speed held-out'] = np.mean(sp)
        rows.append(rec)
    t = pd.DataFrame(rows)
    show = ['group', 'n_runs', 'n_particles', 'Re_mean', 'Re_median',
            'CSF_mean'] + [c for c in t.columns if 'held-out' in c]
    print(t[show].to_string(index=False,
                            float_format=lambda x: f'{x:8.2f}'))
    t.to_csv(os.path.join(OUT, 'P1-12_fall_regime.csv'), index=False)
    return t


def p1_11(d):
    head('P1-11', 'Slender-body term on the gated fibers (in-sample)')
    fin = json.load(open(os.path.join(HS, 'final.json')))
    p = [float(fin['a']), float(fin['b'])]
    w = H.gate(d)
    gated = (w > 0.5).values if hasattr(w, 'values') else (w > 0.5)
    rows = []
    for lab, sm in ([('all gated', gated)]
                    + [(f, (d.family == f).values & gated)
                       for f in sorted(d.family[gated].unique())]):
        rec = dict(subset=lab, n_runs=int(sm.sum()))
        for k, kn in ((0.0, 'H-S viscous only'), (1.0, 'slender-body')):
            cd, v = predict(eq15, p, d, kappa=k)
            rec[f'{kn} drag'] = H.mape(cd[sm], d.Cd.values[sm])
            rec[f'{kn} speed'] = H.mape(v[sm], d.v.values[sm])
        rows.append(rec)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda x: f'{x:7.2f}'))
    print('manuscript: 29.0 -> 12.0 % in drag for the gated set')
    t.to_csv(os.path.join(OUT, 'P1-11_slender.csv'), index=False)
    return t


def p1_10(d, per_rep, names):
    head('P1-10', 'Per family: recount from per_family.csv')
    t = pd.read_csv(os.path.join(TB, 'per_family.csv'))
    print(f'columns: {", ".join(t.columns)}')
    print(f'\nfamilies never held out in the 20 repetitions: '
          f'{int((t.n_reps_held_out == 0).sum())}')
    pairs = [('SR-HS', 'SR-HS drag', 'SR-HS speed'),
             ('SR-HS LOFO', 'SR-HS drag LOFO', 'SR-HS speed LOFO')]
    pairs += [(m, f'{m} drag', f'{m} speed')
              for m in ('H-S', 'C-C', 'H-W', 'M-W', 'B-B', 'K-P',
                        'C-G')]
    rows = []
    for lab, cd, cv in pairs:
        if cd not in t.columns:
            continue
        rows.append(dict(
            model=lab,
            drag_under20=int((t[cd] < 20).sum()),
            drag_median=t[cd].median(), drag_worst=t[cd].max(),
            drag_worst_family=t.loc[t[cd].idxmax(), 'family'],
            drag_worst_over_median=t[cd].max()/t[cd].median(),
            speed_under20=int((t[cv] < 20).sum()),
            speed_median=t[cv].median(), speed_worst=t[cv].max(),
            speed_worst_family=t.loc[t[cv].idxmax(), 'family'],
            speed_worst_over_median=t[cv].max()/t[cv].median()))
    r = pd.DataFrame(rows)
    print(r.to_string(index=False, float_format=lambda x: f'{x:7.2f}'))
    sph = t[t.family.str.endswith(':sphere')]
    if len(sph):
        print(f'\nM-W on the sphere family: '
              f'{sph["M-W drag"].iloc[0]:.1f} % drag '
              f'(manuscript 51 %)')
    r.to_csv(os.path.join(OUT, 'P1-10_per_family_recount.csv'), index=False)
    return r


def p1_12b(d):
    """The a-priori regime gate against the eye-verified labels."""
    head('P1-12b', 'W threshold against the eye-verified TRAIL labels')
    import template_search as ts
    tr, _, _ = ts.load_frames()
    t = d[d.campaign == 'TRAIL'].reset_index(drop=True)
    assert np.allclose(t.Re.values, tr['Re'].values, rtol=1e-6)
    lab = tr['Motiontype_verified_by_JS'].fillna('unlabelled').values
    ok = lab != 'unlabelled'
    truth = ~np.isin(lab, STEADY) & ok
    # u = sigmoid(2(ln W - ln 10^0.98)), so u > 0.5 iff W > 10^0.98
    pred = t.W.values > 10**0.98
    agree = (pred[ok] == truth[ok])
    print(f'threshold W > 10^0.98 = {10**0.98:.4f}')
    print(f'labelled TRAIL runs           : {int(ok.sum())}')
    print(f'agreement with the eye labels : {100*agree.mean():.4f} % '
          f'-> {100*agree.mean():.1f} %')
    rows = [dict(label=nm, n=int((ok & (lab == nm)).sum()),
                 gated_pct=100*pred[ok & (lab == nm)].mean())
            for nm in pd.Series(lab[ok]).value_counts().index]
    r = pd.DataFrame(rows)
    print(r.to_string(index=False, float_format=lambda x: f'{x:6.1f}'))
    r.to_csv(os.path.join(OUT, 'P1-12b_W_threshold.csv'), index=False)
    return agree.mean()


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    d = H.load().reset_index(drop=True)
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                     'folds.csv'))
    per_rep, names = build(d, folds)
    print(f'formulations: {names}')
    p1_9(d, per_rep, names)
    p1_9_window(d, per_rep, names)
    p1_15(d, per_rep, names)
    p1_12(d, per_rep, names)
    p1_12b(d)
    p1_11(d)
    p1_10(d, per_rep, names)
    print(f'\n-> {OUT}')
