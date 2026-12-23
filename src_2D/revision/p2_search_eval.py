#!/usr/bin/env python3
"""Score the fronts of the search on silhouettes (Table S3) against the
correction inherited from Part 1, on the whole dataset and per
repetition, through one evaluation path.

Whole dataset: every candidate is refitted on all Re > 10 runs with
the circle barrier (p1_refit.refit, target Cd_obs, window from
selection.sphere_window on the 40-point grid), checked against
condition (iii) at tol 0.10 (with the Newton-regime maximum, on by
default), and scored by MAPE and BIC (eq. 15; per-particle residual,
n = particles).

Per repetition: the same refit and admissibility check on the training
runs, minimum BIC among the admissible, then held-out MAPE in v_t and
C_D (on the silhouette area) of that expression and of SR-2D (the
inherited correction, no refit) on the held-out runs, Re > 10.

Fronts: results_2D_armB<TAG>/search_it1800/<all|repK>/front.csv,
1800 iterations.

Writes A6_search_<budget>_whole_<front>.csv, _reps.csv and
_summary.csv to results/revision_2026-10-27<TAG>/.

    python src_2D/revision/p2_search_eval.py 1800
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
import p1_hs as H                                        # noqa: E402
import p1_refit as RF                                    # noqa: E402
import p3_slots as S                                     # noqa: E402
import selection as sel                                  # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
ARM = os.path.join(P, 'results_2D_armB' + _TAG)
GRID = np.logspace(-1, 4, 40)
V = S.VOCAB


def fronts(budget):
    assert budget == '1800', budget
    b = os.path.join(ARM, 'search_it1800')
    w = {'all': os.path.join(b, 'all', 'front.csv')}
    r = {k: os.path.join(b, f'rep{k}', 'front.csv') for k in range(20)}
    return w, r


def main():
    budgets = sys.argv[1:] or ['1800']
    d_all = pd.read_csv(os.path.join(ARM, 'p3_frame.csv'))
    d = d_all[d_all.Re_obs > 10].reset_index(drop=True)
    row = sel.sphere_row(d_all[d_all.family.str.endswith(':sphere')],
                         two_d=True)
    lo, hi = sel.sphere_window(GRID)
    fin = json.load(open(os.path.join(P, 'results', 'p1_hs' + _TAG,
                                      'final.json')))
    inherited = fin['g'].replace('CSF', 'csf2')
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                     'folds.csv'))

    def dev(e):
        ok, v = sel.sphere_admissible(
            lambda R: S.cd_of(row, e, 1.0, V, Re=R), GRID, tol=0.10)
        return bool(ok), float(v)

    def fit_score(e, k, dd):
        with np.errstate(all='ignore'):
            cd = S.cd_of(dd, e, 1.0, V)
            r = (np.log10(np.clip(cd, 1e-12, None))
                 - np.log10(dd.Cd_obs.values))**2
            mape = float(H.mape(cd, dd.Cd_obs.values))
        gv, units = dd.group.values, dd.group.unique()
        mse = float(np.mean([r[gv == u].mean() for u in units]))
        return mape, float(sel.bic(mse, k, len(units)))

    def screen(front, dd):
        rows = []
        for _, r in front.iterrows():
            e0, k = str(r['equation']), int(r['complexity'])
            try:
                ok0, v0 = dev(e0)
            except Exception:                            # noqa: BLE001
                ok0, v0 = False, np.nan
            e1 = RF.refit(e0, dd, (lo, hi),
                          cd_of=lambda q: S.cd_of(dd, q, 1.0, V),
                          g_at_sphere=lambda q: H.on(q, row, V),
                          target='Cd_obs')
            try:
                ok1, v1 = dev(e1)
            except Exception:                            # noqa: BLE001
                ok1, v1 = False, np.nan
            m1, b1 = fit_score(e1, k, dd)
            rows.append(dict(k=k, expr=e0, adm_searched=ok0,
                             dev_searched=v0, expr_refit=e1,
                             adm_refit=ok1, dev_refit=v1, drag_refit=m1,
                             bic_refit=b1,
                             feats=' '.join(sorted(set(
                                 re.findall(r'[A-Za-z_]\w*', e0))
                                 & set(V)))))
        return pd.DataFrame(rows)

    def ho(e, te):
        cd = S.cd_of(te, e, 1.0, V)
        v = S.speed(te, e, 1.0, V)
        out = dict(drag=H.mape(cd, te.Cd_obs.values),
                   speed=H.mape(v, te.v.values))
        for c, lab in (('TRAIL', 'TRAIL'), ('Kobschall', 'Kob'),
                       ('Tatsii', 'fib')):
            m = (te.campaign == c).values
            if m.sum() >= 5:
                out[f'speed_{lab}'] = H.mape(v[m], te.v.values[m])
                out[f'drag_{lab}'] = H.mape(cd[m], te.Cd_obs.values[m])
        return out

    for budget in budgets:
        w, r = fronts(budget)
        summ = []
        # whole dataset
        m_i, b_i = fit_score(inherited, 5, d)
        for lab, f in w.items():
            if not os.path.exists(f):
                print(f'[{budget}] {lab}: no front yet')
                continue
            t = screen(pd.read_csv(f), d)
            t.insert(0, 'front', lab)
            t.to_csv(os.path.join(OUT, f'A6_search_{budget}_whole_'
                                  f'{lab.split()[0]}.csv'), index=False)
            adm = t[t.adm_refit]
            best = adm.sort_values('bic_refit').iloc[0] if len(adm) else None
            s = dict(budget=budget, front=lab, n=len(t),
                     admissible=len(adm),
                     violating=int((~t.adm_refit).sum()),
                     inherited_drag=m_i, inherited_bic=b_i)
            if best is not None:
                s.update(best_k=best.k, best_expr=best.expr,
                         best_feats=best.feats, best_drag=best.drag_refit,
                         dBIC=best.bic_refit - b_i,
                         kept='inherited' if best.bic_refit > b_i
                         else 'searched')
            summ.append(s)
            print(f'[{budget}] {lab}: {len(t)} candidates, {len(adm)} '
                  f'admissible after refit; best dBIC '
                  f'{s.get("dBIC", np.nan):+.1f}, C_D '
                  f'{s.get("best_drag", np.nan):.1f} % (inherited '
                  f'{m_i:.1f} %)')
        # per repetition
        rows = []
        for k, f in r.items():
            if not os.path.exists(f):
                continue
            fr = folds[folds.rep == k]
            tr = d[d.group.isin(set(fr[fr.split == 'train'].group))
                   ].reset_index(drop=True)
            te = d[d.group.isin(set(fr[fr.split == 'test'].group))
                   ].reset_index(drop=True)
            t = screen(pd.read_csv(f), tr)
            adm = t[t.adm_refit]
            _, bi = fit_score(inherited, 5, tr)
            rr = dict(budget=budget, rep=k, n_front=len(t),
                      violating=int((~t.adm_refit).sum()),
                      admissible=len(adm), inherited_bic_train=bi)
            hi_ = ho(inherited, te)
            rr.update({f'sr2d_{a}': b for a, b in hi_.items()})
            if len(adm):
                b = adm.sort_values('bic_refit').iloc[0]
                rr.update(best_k=b.k, best_expr=b.expr_refit,
                          best_expr_searched=b.expr, best_feats=b.feats,
                          uses_csf2='csf2' in b.feats,
                          dBIC_train=b.bic_refit - bi)
                hb = ho(b.expr_refit, te)
                rr.update({f'best_{a}': v for a, v in hb.items()})
                rr['best_minus_sr2d_speed'] = hb['speed'] - hi_['speed']
                rr['best_minus_sr2d_drag'] = hb['drag'] - hi_['drag']
            rows.append(rr)
            print(f'[{budget}] rep {k:2d}: front {len(t):2d}, admissible '
                  f'{len(adm):2d}; best '
                  f'{str(rr.get("best_expr_searched", "-"))[:40]:40s} '
                  f'v_t {rr.get("best_speed", np.nan):6.2f} vs SR-2D '
                  f'{hi_["speed"]:6.2f}', flush=True)
        tr_ = pd.DataFrame(rows)
        if len(tr_):
            tr_.to_csv(os.path.join(OUT, f'A6_search_{budget}_reps.csv'),
                       index=False)
            x = tr_.dropna(subset=['best_speed'])
            summ.append(dict(
                budget=budget, front='20 repetitions', reps=len(tr_),
                front_med=tr_.n_front.median(), front_min=tr_.n_front.min(),
                front_max=tr_.n_front.max(),
                violating_med=tr_.violating.median(),
                violating_min=tr_.violating.min(),
                violating_max=tr_.violating.max(),
                reps_with_admissible=len(x),
                uses_csf2=int(x.uses_csf2.sum()),
                best_speed=x.best_speed.mean(),
                best_speed_sd=x.best_speed.std(),
                best_drag=x.best_drag.mean(), best_drag_sd=x.best_drag.std(),
                sr2d_speed=x.sr2d_speed.mean(),
                sr2d_speed_sd=x.sr2d_speed.std(),
                sr2d_drag=x.sr2d_drag.mean(), sr2d_drag_sd=x.sr2d_drag.std(),
                beats_sr2d_speed=int((x.best_minus_sr2d_speed < 0).sum()),
                d_speed=x.best_minus_sr2d_speed.mean(),
                d_speed_sd=x.best_minus_sr2d_speed.std(),
                best_dBIC_lt0=int((x.dBIC_train < 0).sum())))
        pd.DataFrame(summ).to_csv(
            os.path.join(OUT, f'A6_search_{budget}_summary.csv'),
            index=False)
        print(pd.DataFrame(summ).T.to_string())


if __name__ == '__main__':
    main()
