#!/usr/bin/env python3
"""Part 2 laboratory numbers: held-out drag and speed errors (Table 4),
bias and spread (Table S6), paired comparisons against SR-2D, the
drag-speed consistency identity, the retrieved-mass ratio, a refit of
a and b per fold, run counts and bias by Re. Other Part 2 scripts
import load, preds and the formulation names from here.

Three formulations, all on Re_obs > 10 and the same 20 held-out family
sets:
  SR-2D          eq. (18) with silhouette inputs (eq. 3) and the Part 1
                 constants, delta = a^csf2 + b, kappa = 1;
  scaffold       the same scaffold with delta = 0;
  H-W            Heymsfield-Westbrook as published, solved from the
                 Best number.
M-W with silhouette inputs is also computed, for the callers.

Notation, per run:
  r_D = Cd_pred(Re_meas)/Cd_meas      (also the retrieved-mass ratio)
  r_v = v_pred/v_meas, v_pred solving Cd_pred(Re) Re^2 = X

Writes P2-*.csv to results/revision_2026-10-27<TAG>/.

    python src_2D/revision/p2_lab.py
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
sys.path.insert(0, os.path.join(P, 'src_2D'))
import p1_hs as H                                        # noqa: E402
import p1_law
import p3_slots as S                                     # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
ARM = os.path.join(P, 'results_2D_armB' + _TAG)
SR2D, SCAF, HW = 'SR-2D', 'scaffold, delta = 0', 'H-W'
MW = 'M-W, silhouette inputs'
ORDER = [SR2D, SCAF, HW]


def head(k, t):
    print(f'\n{"="*72}\n{k}  {t}\n{"="*72}')


def hw_pred(d):
    """Heymsfield-Westbrook as published, via the Best number."""
    AR = np.clip(d.Ar2.values, 1e-6, 1.0)
    d0, C0 = 8.0, 0.35
    Re = (d0**2/4)*(np.sqrt(1 + 4*np.sqrt(d.X_obs.values*np.sqrt(AR))
                            / (d0**2*np.sqrt(C0))) - 1)**2
    return d.X_obs.values/Re**2, Re*d.nu.values/d.D_obs.values


def mw_pred(d):
    """McCorquodale & Westbrook (2021) driven by silhouette inputs.

    Their Reynolds and Best numbers use the volume-equivalent diameter;
    a silhouette gives only d_A, which takes its place as it does in
    SR-2D. The area ratio is the silhouette one and the habit flag is
    that of Part 1; the rest is as published.
    """
    import drag_correlations as DC
    dq = d.d_A.values/d.D_obs.values          # d_A in place of d_eq
    AR = np.clip(d.Ar2.values, 1e-6, 1.0)
    plate = d.plate.values.astype(bool)
    cd = DC.cd_mccorquodale_westbrook(d.Re_obs.values*dq, AR, plate)
    Re_d = DC.re_mccorquodale_westbrook(d.X_obs.values*dq**2, AR, plate)
    return cd, Re_d*d.nu.values/d.d_A.values


def with_habit(d_all):
    """Attach the plate-like flag to a Part 2 frame.

    The flag comes from the Part 1 pooled frame; M-W needs it to pick
    Re_T and C_1. Callers that read another frame (p2_tilt_habit.py,
    tilted renderings) must pass it through here, or M-W fails on a
    missing column.
    """
    _pf = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                   'pooled_frame.csv'))
    _plate = _pf.groupby('group').plate.first()
    d_all = d_all.assign(plate=d_all.group.map(_plate))
    assert d_all.plate.notna().all(), 'a Part 2 group has no habit flag'
    return d_all


def load():
    d_all = with_habit(pd.read_csv(os.path.join(ARM, 'p3_frame.csv')))
    d = d_all[d_all.Re_obs > 10].reset_index(drop=True)
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG, 'folds.csv'))
    fin = json.load(open(os.path.join(P, 'results', 'p1_hs' + _TAG,
                                      'final.json')))
    return d_all, d, folds, float(fin['a']), float(fin['b'])


def p2_0(d_all, d):
    head('P2-0', 'Conventions')
    print('measured C_D re-referenced to the silhouette area at '
          'src_2D/p3_frame.py:189:')
    print('    A_p      = area_ratio * (pi/4) D_max^2   '
          '(the measured projected area)')
    print('    Cd_obs   = Cd_meas * A_p / A_cam')
    print('with A_cam the silhouette area averaged over the three '
          'cameras (p3_frame.py:149, g.f_area.mean()).')
    print('\nd_A = 2 sqrt(A_cam/pi), built from that SAME mean area, '
          'not from a mean radius.')
    c = d_all.conv2.values
    print(f'so conv2 = (pi/4 d_A^2)/A_cam = f_c: min {c.min():.12f} '
          f'max {c.max():.12f}  -> exactly 1: '
          f'{np.allclose(c, 1.0, rtol=0, atol=1e-12)}')


def preds(d, a, b, folds):
    """List of (rep, held-out mask, {name: (C_D, v)}). The predictions
    are the same in every repetition, since no formulation is refitted;
    only the held-out mask changes. Repetitions with fewer than 5
    held-out runs are skipped."""
    g1 = p1_law.expr2()[0]
    base = {SR2D: (S.cd_of(d, g1, 1.0, S.VOCAB),
                   S.speed(d, g1, 1.0, S.VOCAB)),
            SCAF: (S.cd_of(d, '0.0', 1.0, S.VOCAB),
                   S.speed(d, '0.0', 1.0, S.VOCAB)),
            HW: hw_pred(d),
            MW: mw_pred(d)}
    out = []
    for r in sorted(folds.rep.unique()):
        te = set(folds[(folds.rep == r) & (folds.split == 'test')].group)
        m = d.group.isin(te).values
        if m.sum() < 5:
            continue
        out.append((r, m, dict(base)))
    return out


def ratios(d, per_rep, n):
    """r_D and r_v pooled over every held-out prediction."""
    rd, rv = [], []
    for _, m, p in per_rep:
        if n not in p:
            continue
        cd, v = p[n]
        rd.append(cd[m]/d.Cd_obs.values[m])
        rv.append(v[m]/d.v.values[m])
    return np.concatenate(rd), np.concatenate(rv)


def p2_1(d, per_rep):
    head('P2-1', 'Held-out MAPE (and the training-family values)')
    rows = []
    for n in ORDER:
        dr = [H.mape(p[n][0][m], d.Cd_obs.values[m])
              for _, m, p in per_rep if n in p]
        sp = [H.mape(p[n][1][m], d.v.values[m])
              for _, m, p in per_rep if n in p]
        tr_d = [H.mape(p[n][0][~m], d.Cd_obs.values[~m])
                for _, m, p in per_rep if n in p]
        tr_s = [H.mape(p[n][1][~m], d.v.values[~m])
                for _, m, p in per_rep if n in p]
        rows.append(dict(formulation=n, n_reps=len(dr),
                         drag=np.mean(dr), drag_sd=np.std(dr, ddof=1),
                         speed=np.mean(sp), speed_sd=np.std(sp, ddof=1),
                         train_drag=np.mean(tr_d),
                         train_drag_sd=np.std(tr_d, ddof=1),
                         train_speed=np.mean(tr_s),
                         train_speed_sd=np.std(tr_s, ddof=1)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda x: f'{x:8.3f}'))
    return t


def p2_2_3_4(d, per_rep):
    head('P2-2/3/4', 'Bias, symmetric error and the direction of the error')
    rows = []
    for n in ORDER:
        rd, rv = ratios(d, per_rep, n)
        per_med_d, per_med_v, per_gm = [], [], []
        for _, m, p in per_rep:
            if n not in p:
                continue
            a_ = p[n][0][m]/d.Cd_obs.values[m]
            b_ = p[n][1][m]/d.v.values[m]
            per_med_d.append(np.median(a_))
            per_med_v.append(np.median(b_))
            per_gm.append(np.exp(np.mean(np.log(np.clip(a_, 1e-9, None)))))
        rec = dict(
            formulation=n,
            median_rD=np.mean(per_med_d), median_rD_sd=np.std(per_med_d, ddof=1),
            median_rv=np.mean(per_med_v), median_rv_sd=np.std(per_med_v, ddof=1),
            geomean_rD=np.mean(per_gm),
            mean_abs_log_rD=np.mean(np.abs(np.log10(rd))),
            median_abs_log_rD=np.median(np.abs(np.log10(rd))),
            factor_rD=10**np.median(np.abs(np.log10(rd))),
            mean_abs_log_rv=np.mean(np.abs(np.log10(rv))),
            median_abs_log_rv=np.median(np.abs(np.log10(rv))),
            factor_rv=10**np.median(np.abs(np.log10(rv))),
            frac_rD_gt1=float((rd > 1).mean()))
        for q in (5, 25, 50, 75, 95):
            rec[f'rD_p{q}'] = np.percentile(rd, q)
            rec[f'rv_p{q}'] = np.percentile(rv, q)
        rows.append(rec)
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(t[['formulation', 'median_rD', 'median_rv', 'geomean_rD',
             'median_abs_log_rD', 'factor_rD', 'frac_rD_gt1']].to_string(
                 index=False, float_format=lambda x: f'{x:8.4f}'))
    print('\npercentiles of r_D and r_v (pooled over held-out runs)')
    print(t[['formulation'] + [f'rD_p{q}' for q in (5, 25, 50, 75, 95)]
            + [f'rv_p{q}' for q in (5, 25, 50, 75, 95)]].to_string(
                index=False, float_format=lambda x: f'{x:7.3f}'))
    return t


def p2_5(d, per_rep):
    head('P2-5', 'Paired comparisons against SR-2D')
    rows = []
    for n in ORDER[1:]:
        dd, ds, db = [], [], []
        for _, m, p in per_rep:
            if n not in p:
                continue
            for acc, q in ((dd, 0), (ds, 1)):
                acc.append(H.mape(p[n][q][m],
                                  (d.Cd_obs if q == 0 else d.v).values[m])
                           - H.mape(p[SR2D][q][m],
                                    (d.Cd_obs if q == 0 else d.v).values[m]))
            db.append(abs(np.median(p[n][0][m]/d.Cd_obs.values[m]) - 1)
                      - abs(np.median(p[SR2D][0][m]/d.Cd_obs.values[m]) - 1))
        rows.append(dict(against=n, n_reps=len(dd),
                         SR2D_better_drag=int(np.sum(np.array(dd) > 0)),
                         drag_diff=np.mean(dd), drag_diff_sd=np.std(dd, ddof=1),
                         SR2D_better_speed=int(np.sum(np.array(ds) > 0)),
                         speed_diff=np.mean(ds), speed_diff_sd=np.std(ds, ddof=1),
                         SR2D_closer_to_1=int(np.sum(np.array(db) > 0))))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda x: f'{x:8.3f}'))
    return t


def p2_6(d, per_rep, a, b):
    head('P2-6', 'Drag-speed consistency:  ln r_v = -ln r_D / (2 - s)')
    g1 = p1_law.expr2()[0]
    Re = d.Re_obs.values
    h = 1e-3
    cu = S.cd_of(d, g1, 1.0, S.VOCAB, Re=Re*(1+h))
    cl = S.cd_of(d, g1, 1.0, S.VOCAB, Re=Re*(1-h))
    s = -(np.log(cu) - np.log(cl))/(np.log(Re*(1+h)) - np.log(Re*(1-h)))
    rd, rv = ratios(d, per_rep, SR2D)
    # s is per row; repeat it the way the ratios were stacked
    ss = np.concatenate([s[m] for _, m, p in per_rep if SR2D in p])
    pred = -np.log(rd)/(2 - ss)
    act = np.log(rv)
    ok = np.isfinite(pred) & np.isfinite(act) & (np.abs(act) > 1e-9)
    rel = (pred[ok] - act[ok])/act[ok]
    print(f'local slope s: median {np.median(s):.4f}, '
          f'5-95 % {np.percentile(s,5):.3f} to {np.percentile(s,95):.3f}')
    print(f'median relative deviation of the identity: '
          f'{np.median(np.abs(rel))*100:.3f} %')
    print(f'correlation of predicted and actual ln r_v: '
          f'{np.corrcoef(pred[ok], act[ok])[0,1]:.6f}')
    return float(np.median(s))


def p2_7(d, per_rep):
    head('P2-7', 'Retrieved-mass ratio implied by the laboratory test')
    print('the retrieved mass is proportional to Cd_pred at the '
          'measured speed, so the mass ratio IS r_D')
    rows = []
    for n in (SR2D, HW):
        rd, _ = ratios(d, per_rep, n)
        rows.append(dict(formulation=n, median=np.median(rd),
                         p5=np.percentile(rd, 5),
                         p95=np.percentile(rd, 95),
                         span_factor=np.percentile(rd, 95)
                         / np.percentile(rd, 5)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda x: f'{x:8.4f}'))
    return t


def p2_8(d, per_rep, folds, a, b):
    head('P2-8', 'Leakage: SR-2D with a and b refitted per fold (in 3D)')
    import p1_structures as ST
    d3 = H.load()

    # fit and evaluate the same form: the reported eq. (18) template
    eq15, p0_eq = p1_law.fn3()
    rows = []
    for r, m, p in per_rep:
        tr = set(folds[(folds.rep == r) & (folds.split == 'train')].group)
        pr = ST.fit(eq15, list(p0_eq), d3[d3.group.isin(tr)])
        g = p1_law.fill(p1_law.template2()[0], pr)
        cd = S.cd_of(d, g, 1.0, S.VOCAB)
        v = S.speed(d, g, 1.0, S.VOCAB)
        rows.append(dict(rep=r, a=abs(float(pr[0])), b=float(pr[1]),
                         drag=H.mape(cd[m], d.Cd_obs.values[m]),
                         speed=H.mape(v[m], d.v.values[m]),
                         median_rD=np.median(cd[m]/d.Cd_obs.values[m])))
    t = pd.DataFrame(rows)
    base_d = [H.mape(p[SR2D][0][m], d.Cd_obs.values[m])
              for _, m, p in per_rep]
    base_s = [H.mape(p[SR2D][1][m], d.v.values[m]) for _, m, p in per_rep]
    print(f'published constants : drag {np.mean(base_d):6.3f} +- '
          f'{np.std(base_d, ddof=1):.3f}   speed {np.mean(base_s):6.3f} '
          f'+- {np.std(base_s, ddof=1):.3f}')
    print(f'refitted per fold   : drag {t.drag.mean():6.3f} +- '
          f'{t.drag.std(ddof=1):.3f}   speed {t.speed.mean():6.3f} +- '
          f'{t.speed.std(ddof=1):.3f}')
    print(f'difference          : drag {t.drag.mean()-np.mean(base_d):+.3f}'
          f'   speed {t.speed.mean()-np.mean(base_s):+.3f}')
    print(f'a over the folds: {t.a.min():.4f} to {t.a.max():.4f};  '
          f'b: {t.b.min():.4f} to {t.b.max():.4f}')
    t.to_csv(os.path.join(OUT, 'P2-8_leakage.csv'), index=False)
    return t


def p2_9(d_all, d):
    head('P2-9', 'Counts')
    print(f'runs in the Part 2 frame        : {len(d_all)}')
    print(f'runs with Re_obs > 10           : {len(d)}')
    print(f'excluded by Re_obs > 10         : {len(d_all)-len(d)}'
          f'   (text: 56)')
    print(f'families with Re_obs > 10       : {d.family.nunique()} '
          f'of {d_all.family.nunique()}')
    print(f'particles with Re_obs > 10      : {d.group.nunique()} '
          f'of {d_all.group.nunique()}')


def p2_18(d, per_rep):
    head('P2-18', 'Bias by Reynolds number')
    BINS = [(10, 30), (30, 100), (100, 300), (300, 1000), (1000, 1e9)]
    rows = []
    for lo, hi in BINS:
        sm = (d.Re_obs.values >= lo) & (d.Re_obs.values < hi)
        rec = dict(bin=f'{lo:g}-{hi:g}' if hi < 1e9 else '>1000',
                   n_runs=int(sm.sum()))
        for n in (SR2D, HW):
            rr = []
            for _, m, p in per_rep:
                k = m & sm
                if k.sum():
                    rr.append(p[n][0][k]/d.Cd_obs.values[k])
            if rr:
                rr = np.concatenate(rr)
                rec[f'{n} median rD'] = np.median(rr)
                rec[f'{n} IQR'] = (np.percentile(rr, 75)
                                   - np.percentile(rr, 25))
        rows.append(rec)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda x: f'{x:8.4f}'))
    t.to_csv(os.path.join(OUT, 'P2-18_bias_by_Re.csv'), index=False)
    return t


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    d_all, d, folds, a, b = load()
    print(f'Part 1 constants: a = {a:.6f}, b = {b:.6f}')
    p2_0(d_all, d)
    per_rep = preds(d, a, b, folds)
    print(f'\nrepetitions with a usable held-out set: {len(per_rep)}')
    t1 = p2_1(d, per_rep)
    t2 = p2_2_3_4(d, per_rep)
    t5 = p2_5(d, per_rep)
    p2_6(d, per_rep, a, b)
    p2_7(d, per_rep)
    p2_8(d, per_rep, folds, a, b)
    p2_9(d_all, d)
    p2_18(d, per_rep)
    t1.merge(t2, on='formulation').to_csv(
        os.path.join(OUT, 'P2-1to5_lab.csv'), index=False)
    t5.to_csv(os.path.join(OUT, 'P2-5_paired.csv'), index=False)
    print(f'\n-> {OUT}')
