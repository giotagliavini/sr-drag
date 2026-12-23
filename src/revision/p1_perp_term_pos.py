#!/usr/bin/env python3
"""Alternative to eq. (18) with a Phi_perp term constrained to c >= 0
(Table S3):

    delta = a^CSF - b + c (1 - Phi_perp),   c = s^2 >= 0

With c free the fit returns c < 0 in 18 of 20 repetitions, against the
sign the residual implies. The template carries (s)**2, so p1_final.fit
(objective, sphere barrier and optimiser unchanged) fits s and c cannot go
negative. Start at s0 = sqrt(0.05): at s = 0 the gradient in s vanishes
and the optimiser would never leave c = 0. c < 1e-4 counts as zero.
Everything else as p1_perp_term.

    P1_TAG=<tag> python src/revision/p1_perp_term_pos.py

Writes results/p1_hs<TAG>/perp_term_pos/: per_rep.csv, summary.csv,
by_dataset.csv, offset.csv, bic.csv and the table row row.tex.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p1_perp_term as M                                    # noqa: E402
from p1_perp_term import F, H, sel, use, delta, target, subsets  # noqa

P = M.P
_TAG = M._TAG
OUT = os.path.join(P, 'results', 'p1_hs' + _TAG, 'perp_term_pos')
T18 = M.T18
TPOS = (M.T18[0] + ' + ((@2#)**2)*(1 - crosswise_sph)', M.TNEW[1],
        tuple(M.T18[2]) + (np.sqrt(0.05),))
K18, KPOS = M.K18, M.KNEW         # same node count as the free form
C_ZERO = 1e-4


def c_of(p):
    return float(p[2])**2


def main():
    print('run settings: ' + ' '.join(f'{k}={v}' for k, v in
                                      H.effective_env().items()))
    os.makedirs(OUT, exist_ok=True)
    d_all = H.load()
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                     'folds.csv'))
    lo, hi = F.SPHERE_WINDOW
    row = F._sphere_row(d_all)
    rows, drows = [], []
    for rep in sorted(folds.rep.unique()):
        d = H.load(rep)
        tr, te = d[d.split == 'train'], d[d.split == 'test']
        r = dict(rep=rep)
        for lab, form in (('eq1', T18), ('pos', TPOS)):
            p = F.fit(tr, use(form))
            cd, v = F.drag(te, p), F.speed(te, p)
            r[f'{lab}_drag'] = H.mape(cd, te.Cd.values)
            r[f'{lab}_speed'] = H.mape(v, te.v.values)
            r[f'{lab}_a'], r[f'{lab}_b'] = float(p[0]), float(p[1])
            if lab == 'pos':
                r['pos_c'] = c_of(p)
            r[f'{lab}_dsph'] = float(delta(p, row, form)[0])
            for s, m in subsets(te).items():
                if m.sum() >= 5:
                    drows.append(dict(
                        rep=rep, form=lab, dataset=s, n=int(m.sum()),
                        drag=H.mape(cd[m], te.Cd.values[m]),
                        speed=H.mape(v[m], te.v.values[m])))
        rows.append(r)
        print(f'rep {rep:2d}  Eq1 {r["eq1_drag"]:6.2f} '
              f'{r["eq1_speed"]:6.2f}   c>=0 {r["pos_drag"]:6.2f} '
              f'{r["pos_speed"]:6.2f}  a {r["pos_a"]:.4f} '
              f'b {r["pos_b"]:.4f} c {r["pos_c"]:.2e}  '
              f'dsph {r["pos_dsph"]:+.4f}')
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'per_rep.csv'), index=False)
    diff = t.eq1_drag - t.pos_drag                 # > 0: c >= 0 form better
    s = dict(pos_drag=t.pos_drag.mean(), pos_drag_sd=t.pos_drag.std(),
             pos_speed=t.pos_speed.mean(), pos_speed_sd=t.pos_speed.std(),
             eq1_drag=t.eq1_drag.mean(), eq1_speed=t.eq1_speed.mean(),
             dCD=diff.mean(), dCD_sd=diff.std(),
             better=int((diff > 0.005).sum()),          # margin 0.005 pp: below it is optimiser noise
             equal=int((diff.abs() <= 0.005).sum()),
             better_vt=int((t.eq1_speed - t.pos_speed > 0.005).sum()),
             c_at_zero=int((t.pos_c < C_ZERO).sum()),
             at_lower_edge=int((t.pos_dsph <= lo + 1e-3).sum()),
             at_upper_edge=int((t.pos_dsph >= hi - 1e-3).sum()))
    for k in ('a', 'b', 'c'):
        x = t[f'pos_{k}']
        s.update({f'{k}_mean': x.mean(), f'{k}_min': x.min(),
                  f'{k}_max': x.max()})
    pd.DataFrame([s]).to_csv(os.path.join(OUT, 'summary.csv'),
                             index=False)
    print('\nsummary')
    print(pd.Series(s).to_string())

    dd = pd.DataFrame(drows)
    g = (dd.groupby(['dataset', 'form'])
         .agg(reps=('rep', 'nunique'), drag=('drag', 'mean'),
              drag_sd=('drag', 'std'), speed=('speed', 'mean'),
              speed_sd=('speed', 'std')).reset_index())
    g.to_csv(os.path.join(OUT, 'by_dataset.csv'), index=False)
    print('\nby dataset')
    print(g.round(2).to_string(index=False))

    fits = {lab: F.fit(d_all, use(form))
            for lab, form in (('eq1', T18), ('pos', TPOS))}
    print(f'\nall 33 families: Eq1 {np.round(fits["eq1"], 4)}; c>=0 '
          f'a {fits["pos"][0]:.4f} b {fits["pos"][1]:.4f} '
          f'c {c_of(fits["pos"]):.3e}')

    t_, ok = target(d_all)
    q = d_all[ok].copy()
    q['t'] = t_[ok]
    orows = []
    for lab, form in (('eq1', T18), ('pos', TPOS)):
        q['r'] = np.log10(q.t.values) - delta(fits[lab], q, form)
        pp = q.groupby('group').agg(campaign=('campaign', 'first'),
                                    CSF=('CSF', 'first'), r=('r', 'mean'))
        m = (pp.CSF >= 0.45) & (pp.CSF <= 0.75)
        k_ = pp[m & (pp.campaign == 'Kobschall')].r.mean()
        t__ = pp[m & (pp.campaign == 'TRAIL')].r.mean()
        orows.append(dict(form=lab, kob=k_, trail=t__, gap=k_ - t__))
    to = pd.DataFrame(orows)
    to.to_csv(os.path.join(OUT, 'offset.csv'), index=False)
    print('\noffset at matched CSF')
    print(to.round(4).to_string(index=False))

    brow = []
    for lab, form, k in (('eq1', T18, K18), ('pos', TPOS, KPOS)):
        use(form)
        cd = F.drag(d_all, fits[lab])
        res = (np.log10(cd) - np.log10(d_all.Cd.values))**2
        gv = d_all.group.values
        mse = float(np.mean([res[gv == g_].mean()
                             for g_ in d_all.group.unique()]))
        n = int(d_all.group.nunique())
        brow.append(dict(form=lab, complexity=k, n=n, mse=mse,
                         BIC=float(sel.bic(mse, k, n))))
    tb = pd.DataFrame(brow)
    tb['dBIC_vs_eq1'] = tb.BIC - tb.BIC.iloc[0]
    tb.to_csv(os.path.join(OUT, 'bic.csv'), index=False)
    print('\nBIC')
    print(tb.to_string(index=False))
    use(T18)

    dc = (f'+{s["dCD"]:.2f}' if s['dCD'] >= 0
          else f'$-${abs(s["dCD"]):.2f}')
    tex = (f'\\quad $a^{{\\mathrm{{CSF}}}}-b+c\\,(1-\\Phi_\\perp)$, '
           f'$c\\ge0$ & 3 & {s["pos_drag"]:.2f} $\\pm$ '
           f'{s["pos_drag_sd"]:.2f} & {s["pos_speed"]:.2f} $\\pm$ '
           f'{s["pos_speed_sd"]:.2f} & {s["better"]}/20 & {dc} $\\pm$ '
           f'{s["dCD_sd"]:.2f} \\\\')
    open(os.path.join(OUT, 'row.tex'), 'w').write(tex + '\n')
    print('\n' + tex)
    print(f'\n-> {OUT}')


if __name__ == '__main__':
    main()
