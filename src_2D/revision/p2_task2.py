#!/usr/bin/env python3
"""What the laboratory size trend of the drag error says about the field
mass-size exponent, and how much of the SR-2D minus H-W gap it explains.

  2.1  Re in the field against the laboratory definition, and how Re
       covaries with d_max in the deployment (nu is not constant).
  2.2  Laboratory slopes within families, ln(Cd_hat/Cd) = beta ln Re
       + c_family, so differences between families do not pass for a
       trend.
  2.3  Reynolds overlap of each laboratory campaign and MASCDB class.
  2.4  Field exponent per MASCDB class and law, OLS with a bootstrap
       over flakes (feeds Table S11 through p2_deploy_final).
  2.5  Field exponents corrected by the laboratory slope.
  2.6  The remaining gap, and a joint residual model in ln Re and
       ln A_r,2.

Laboratory intervals resample particles, not runs, since the runs of one
particle are not independent. Each run carries its log residual averaged
over the repetitions that held its family out, so no in-sample
prediction enters a slope.

    P1_TAG=<tag> python src_2D/revision/p2_task2.py

Writes results/revision_2026-10-27<TAG>/P2_T2_*.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))

# P1_TAG selects the Part 1 results read and suffixes the outputs
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
sys.path.insert(0, HERE)
import p3_mascdb as MD                                   # noqa: E402
from p2_lab import SR2D, SCAF, HW, load, preds           # noqa: E402
from p2_deploy_compare import REES, drag, to_dmax        # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
RNG = np.random.default_rng(20261031)
NB = 400
LAWS = [SR2D, SCAF, HW]
SHORT = {SR2D: 'SR-2D', SCAF: 'scaffold', HW: 'H-W'}
DLAW = {'SR-2D': SR2D, 'scaffold': SCAF, 'H-W': HW}


def head(t):
    print(f'\n{"="*72}\n{t}\n{"="*72}')


def fe_slope(x, y, fam, w=None):
    """beta in y = beta x + c_fam, by within-family centring."""
    d = pd.DataFrame(dict(x=x, y=y, f=fam))
    g = d.groupby('f')
    xc = d.x - g.x.transform('mean')
    yc = d.y - g.y.transform('mean')
    den = float((xc*xc).sum())
    return float((xc*yc).sum()/den) if den > 0 else np.nan


def boot_particles(df, fn, n=NB):
    """Resample PARTICLES with replacement."""
    gs = df.group.unique()
    idx = {g: np.flatnonzero(df.group.values == g) for g in gs}
    out = []
    for _ in range(n):
        pick = RNG.choice(gs, len(gs), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        v = fn(df.iloc[rows])
        if np.isfinite(v):
            out.append(v)
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)


def ols(x, y):
    return np.polyfit(x, y, 1)[0]


def boot_flakes(x, y, n=NB):
    out = []
    for _ in range(n):
        j = RNG.integers(0, len(x), len(x))
        out.append(ols(x[j], y[j]))
    return np.percentile(out, [2.5, 97.5])


def main():
    os.makedirs(OUT, exist_ok=True)

    # 2.1
    head('2.1  Re in the laboratory and in the field')
    f = MD.load(require_mass=False)
    q = MD.law(f)
    ok = ((q.Re > MD.RE_MIN) & (q.phi2 < 1 - 1e-9)
          & (f.D_ref.values >= MD.DMAX_MIN_PX*MD.PX)).values
    fl = pd.DataFrame(dict(
        D=f.D_ref.values[ok], v=f.fallspeed.values[ok],
        nu=q.nu.values[ok], Re=q.Re.values[ok],
        cls=f.snowflake_class_name.values[ok],
        rim=f.riming_deg_level.values[ok],
        site=f.campaign.values[ok]))
    lD = np.log(fl.D.values)
    sv = ols(lD, np.log(fl.v.values))
    sn = ols(lD, np.log(fl.nu.values))
    sR = ols(lD, np.log(fl.Re.values))
    print(f'  n = {len(fl)} deployable flakes; Re = v d_max / nu, the')
    print('  same definition the laboratory uses (Re_obs = v D_ref/nu)')
    print(f'    d ln v  / d ln d_max = {sv:+.4f}')
    print(f'    d ln nu / d ln d_max = {sn:+.4f}')
    print(f'    d ln Re / d ln d_max = {sR:+.4f}')
    print(f'    identity 1 + {sv:.4f} - ({sn:.4f}) = {1+sv-sn:.4f}'
          f'   residual {abs(1+sv-sn-sR):.2e}')
    print(f'\n  The checklist\'s 1.138 assumes nu constant. It is not:')
    print(f'  larger flakes fall in slightly colder, denser air, so nu')
    print(f'  carries {-sn:+.4f} of the slope. The empirical')
    print(f'  d ln Re / d ln d_max = {sR:.4f} is the factor to use,')
    print('  because it is the actual covariation in the deployment.')
    K = sR
    pd.DataFrame([dict(d_ln_v=sv, d_ln_nu=sn, d_ln_Re=sR, n=len(fl))]
                 ).to_csv(os.path.join(OUT, 'P2_T2_Re_def.csv'),
                          index=False)

    # 2.2
    head('2.2  Laboratory slopes with a family fixed effect')
    d_all, d, folds, a, b = load()
    per = preds(d, a, b, folds)
    co = d.Cd_obs.values
    res = {n: np.full(len(d), np.nan) for n in LAWS}
    cnt = np.zeros(len(d))
    for n in LAWS:
        acc = np.zeros(len(d))
        c2 = np.zeros(len(d))
        for _, m, p in per:
            r = np.log(np.clip(p[n][0]/co, 1e-12, None))
            acc[m] += r[m]
            c2[m] += 1
        res[n] = np.where(c2 > 0, acc/np.maximum(c2, 1), np.nan)
        cnt = c2
    base = pd.DataFrame(dict(group=d.group.values,
                             family=d.family.values,
                             campaign=d.campaign.values,
                             lnRe=np.log(d.Re_obs.values), keep=cnt > 0))
    for n in LAWS:
        base[SHORT[n]] = res[n]
    base = base[base.keep].reset_index(drop=True)
    SUB = [('Kobschall, aggregates', base.campaign == 'Kobschall'),
           ('TRAIL, pristine', base.campaign == 'TRAIL'),
           ('Tatsii, fibres', base.campaign == 'Tatsii'),
           ('snow (TRAIL + Kobschall)', base.campaign != 'Tatsii'),
           ('all', pd.Series(True, index=base.index))]
    rows = []
    for lab, msk in SUB:
        s = base[msk.values]
        for n in LAWS:
            col = SHORT[n]
            pooled = ols(s.lnRe.values, s[col].values)
            fe = fe_slope(s.lnRe.values, s[col].values, s.family.values)
            lo, hi = boot_particles(
                s, lambda z, c=col: fe_slope(z.lnRe.values, z[c].values,
                                             z.family.values))
            rows.append(dict(subset=lab, law=col, n_particles=s.group.nunique(),
                             beta_pooled=pooled, beta_fe=fe,
                             lo=lo, hi=hi))
    t22 = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(t22.to_string(index=False, float_format=lambda x: f'{x:8.3f}'))
    t22.to_csv(os.path.join(OUT, 'P2_T2_slopes_fe.csv'), index=False)
    print('\n  beta_pooled mixes between-family differences with the')
    print('  within-family trend; beta_fe is the within-family trend.')
    print('  Intervals: 400 bootstrap draws over PARTICLES.')

    # 2.3
    head('2.3  Reynolds overlap, 5th to 95th percentile')
    rows = []
    for c in ('Kobschall', 'TRAIL', 'Tatsii'):
        s = d[d.campaign == c].Re_obs.values
        rows.append(dict(set=f'lab: {c}', n=len(s),
                         p5=np.percentile(s, 5),
                         p50=np.median(s), p95=np.percentile(s, 95)))
    for c, s in fl.groupby('cls'):
        rows.append(dict(set=f'field: {c}', n=len(s),
                         p5=np.percentile(s.Re, 5),
                         p50=np.median(s.Re),
                         p95=np.percentile(s.Re, 95)))
    t23 = pd.DataFrame(rows)
    print(t23.to_string(index=False, float_format=lambda x: f'{x:10.1f}'))
    t23.to_csv(os.path.join(OUT, 'P2_T2_Re_overlap.csv'), index=False)
    kob = d[d.campaign == 'Kobschall'].Re_obs.values
    RLO, RHI = np.percentile(kob, 5), np.percentile(kob, 95)
    agg = fl[fl.cls == 'aggregate']
    inside = ((agg.Re >= RLO) & (agg.Re <= RHI)).mean()
    print(f'\n  Kobschall 5-95 % Re = {RLO:.0f} to {RHI:.0f}')
    print(f'  share of field aggregates inside it: {100*inside:.1f} %')

    # 2.4
    head('2.4  Field exponent per MASCDB class, OLS, flake bootstrap')
    dd = MD.load(require_mass=False)
    msk = None
    mass = {}
    for law in ('SR-2D', 'scaffold', 'H-W'):
        cd, m, Re, Ph = drag(dd, law)
        if msk is None:
            msk = ((Re > MD.RE_MIN) & (Ph < 1 - 1e-9)
                   & (dd.D_ref.values >= MD.DMAX_MIN_PX*MD.PX))
        mass[law] = m[msk]*1e6
    Dmm = dd.D_ref.values[msk]*1e3
    cls = dd.snowflake_class_name.values[msk]
    Ref = (dd.fallspeed.values[msk]*dd.D_ref.values[msk]
           / MD.law(dd).nu.values[msk])
    rows = []
    for c in list(pd.Series(cls).value_counts().index) + ['ALL']:
        sel = np.ones(len(Dmm), bool) if c == 'ALL' else (cls == c)
        if sel.sum() < 200:
            continue
        for law in ('SR-2D', 'scaffold', 'H-W'):
            x, y = np.log10(Dmm[sel]), np.log10(mass[law][sel])
            g = np.isfinite(x) & np.isfinite(y)
            bb = ols(x[g], y[g])
            lo, hi = boot_flakes(x[g], y[g])
            rows.append(dict(cls=c, law=law, n=int(g.sum()), b=bb,
                             lo=lo, hi=hi))
    t24 = pd.DataFrame(rows)
    pv = t24.pivot_table(index='cls', columns='law', values='b')
    print(pv.to_string(float_format=lambda x: f'{x:8.3f}'))
    print('\n  SR-2D minus H-W gap per class, with flake bootstrap:')
    gaps = []
    for c in t24.cls.unique():
        s = t24[t24.cls == c].set_index('law')
        sel = np.ones(len(Dmm), bool) if c == 'ALL' else (cls == c)
        x = np.log10(Dmm[sel])
        bs = []
        for _ in range(NB):
            j = RNG.integers(0, sel.sum(), sel.sum())
            y1 = np.log10(mass['SR-2D'][sel])[j]
            y2 = np.log10(mass['H-W'][sel])[j]
            xj = x[j]
            g = np.isfinite(y1) & np.isfinite(y2) & np.isfinite(xj)
            bs.append(ols(xj[g], y1[g]) - ols(xj[g], y2[g]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        gp = s.loc['SR-2D'].b - s.loc['H-W'].b
        gaps.append(dict(cls=c, n=int(s.loc['SR-2D'].n), gap=gp,
                         lo=lo, hi=hi, excl0=not (lo <= 0 <= hi)))
        print(f'    {c:30s} n={int(s.loc["SR-2D"].n):6d}  '
              f'gap {gp:+.3f} [{lo:+.3f}, {hi:+.3f}]  '
              f'excludes 0: {not (lo <= 0 <= hi)}')
    t24.to_csv(os.path.join(OUT, 'P2_T2_field_by_class.csv'),
               index=False)
    pd.DataFrame(gaps).to_csv(
        os.path.join(OUT, 'P2_T2_field_gap_by_class.csv'), index=False)

    # 2.5: on the full aggregate class, not an Re-restricted subset,
    # which would truncate the size range and bias the exponent
    head('2.5  Field exponents corrected by the laboratory slope')
    print('  m_true = m_retrieved / exp(beta ln Re), so the corrected')
    print(f'  exponent is b - beta x (d ln Re/d ln d_max).')
    print('\n  WHY NOT ON AN Re-RESTRICTED SUBSET. Conditioning on Re')
    print('  truncates the size range too, because Re ~ d^1.15, and it')
    print('  attenuates both the exponent and the covariation the')
    print('  correction propagates through. On the aggregates inside')
    print('  the Kobschall 5-95 % Re band the raw exponent falls from')
    print('  2.107 to 1.123, which is a selection effect and not a')
    print('  property of the retrieval. The correction is therefore')
    print('  applied to the FULL aggregate class, with the overlap')
    print('  share quoted as the caveat.\n')
    kb = t22[t22.subset == 'Kobschall, aggregates'].set_index('law')
    sel = (cls == 'aggregate')
    rows = []
    for law in ('SR-2D', 'scaffold', 'H-W'):
        x, y = np.log10(Dmm[sel]), np.log10(mass[law][sel])
        g = np.isfinite(x) & np.isfinite(y)
        braw = ols(x[g], y[g])
        beta = float(kb.loc[law].beta_fe)
        blo, bhi = float(kb.loc[law].lo), float(kb.loc[law].hi)
        rows.append(dict(law=law, n=int(g.sum()), b_raw=braw,
                         beta_fe=beta, beta_lo=blo, beta_hi=bhi,
                         b_corr=braw - beta*K,
                         b_corr_lo=braw - bhi*K,
                         b_corr_hi=braw - blo*K,
                         shift=-beta*K))
    t25 = pd.DataFrame(rows)
    print(t25[['law', 'n', 'b_raw', 'beta_fe', 'shift', 'b_corr',
               'b_corr_lo', 'b_corr_hi']].to_string(
                   index=False, float_format=lambda x: f'{x:9.4f}'))
    t25.to_csv(os.path.join(OUT, 'P2_T2_corrected.csv'), index=False)
    frac = ((fl[fl.cls == 'aggregate'].Re >= RLO)
            & (fl[fl.cls == 'aggregate'].Re <= RHI)).mean()
    print(f'\n  {100*frac:.1f} % of these flakes lie inside the')
    print('  Kobschall 5-95 % Reynolds band.')

    head('2.6  The gap, before and after correction')
    s25 = t25.set_index('law')
    graw = s25.loc['SR-2D'].b_raw - s25.loc['H-W'].b_raw
    gcor = s25.loc['SR-2D'].b_corr - s25.loc['H-W'].b_corr
    lab_pred = (float(kb.loc['SR-2D'].beta_fe)
                - float(kb.loc['H-W'].beta_fe))*K
    print(f'  aggregate class, SR-2D minus H-W')
    print(f'    raw        {graw:+.4f}')
    print(f'    corrected  {gcor:+.4f}')
    print(f'    laboratory prediction for this gap '
          f'(beta_SR - beta_HW) x {K:.4f} = {lab_pred:+.4f}')
    print(f'    share of the raw gap the laboratory explains: '
          f'{100*lab_pred/graw:.1f} %')
    aR, bR = to_dmax(*REES['aggregates'])
    print(f'\n  against Rees aggregates on d_max, b = {bR:.4f}:')
    for law in ('SR-2D', 'H-W'):
        print(f'    {law:9s} raw {s25.loc[law].b_raw:+.4f} '
              f'(diff {s25.loc[law].b_raw-bR:+.4f}), corrected '
              f'{s25.loc[law].b_corr:+.4f} '
              f'(diff {s25.loc[law].b_corr-bR:+.4f})')

    head('2.6b  Joint residual model, run because 2.6 leaves a gap')
    print('  ln(Cd_hat/Cd) = b1 ln Re + b2 ln A_r,2 + c_family,')
    print('  fitted on the SNOW families, applied to every aggregate')
    print('  field flake, masses corrected, exponent refitted.\n')
    base['lnAr'] = np.log(np.clip(d.Ar2.values[base.index], 1e-6, None))
    sn = base[base.campaign != 'Tatsii']
    Arf = np.log(np.clip(
        (dd.A_cam.values/(np.pi/4*dd.D_ref.values**2))[msk], 1e-6, None))
    rows = []
    for law in ('SR-2D', 'scaffold', 'H-W'):
        y = sn[law].values
        X = np.column_stack([sn.lnRe.values, sn.lnAr.values,
                             pd.get_dummies(sn.family).values.astype(float)])
        b1b2 = np.linalg.lstsq(X, y, rcond=None)[0][:2]
        corr = b1b2[0]*np.log(Ref[sel]) + b1b2[1]*Arf[sel]
        x = np.log10(Dmm[sel])
        yv = np.log10(mass[law][sel]) - corr/np.log(10)
        g = np.isfinite(x) & np.isfinite(yv)
        rows.append(dict(law=law, b1_lnRe=b1b2[0], b2_lnAr=b1b2[1],
                         b_raw=float(s25.loc[law].b_raw),
                         b_joint=ols(x[g], yv[g])))
    t26 = pd.DataFrame(rows)
    print(t26.to_string(index=False, float_format=lambda x: f'{x:9.4f}'))
    t26.to_csv(os.path.join(OUT, 'P2_T2_joint.csv'), index=False)
    sj = t26.set_index('law')
    gj = sj.loc['SR-2D'].b_joint - sj.loc['H-W'].b_joint
    print(f'\n  gap after the joint correction: {gj:+.4f}, against '
          f'{graw:+.4f} raw')
    print(f'  the joint model explains '
          f'{100*(graw-gj)/graw:.1f} % of the aggregate-class gap')


if __name__ == '__main__':
    main()
