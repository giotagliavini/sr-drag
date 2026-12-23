#!/usr/bin/env python3
"""An added Phi_perp term in the correction of eq. (18), a row of Table S3:

    delta = a^CSF - b + c (1 - Phi_perp)

At a sphere CSF = Phi_perp = 1, so delta at the sphere is a - b as for
eq. (18) and the sphere condition acts on a - b unchanged.

Part A fits with p1_final.fit itself, its template and feature list swapped
in memory, so objective, barrier, window and optimiser are those of eq. (18).
Reports 20 repetitions held out on the test families, the split by dataset,
the Köbschall offset at matched CSF, the range of delta on the training data
and on MASCDB, and the BIC (eq. 15).

Part B transfers the law to silhouettes through p2_closure.forward (the
3D/2D input exchange, Table S5) with the Part A all-family constants, no
refit. Rows: all inputs 2D (as SR-2D), and the 3D law with the correction
inputs from 2D (both, CSF only, Phi_perp only). The eq. (18) rows go through
the same path as a check.

    P1_TAG=_v5 python src/revision/p1_perp_term.py

Output -> results/p1_hs<TAG>/perp_term/
              A_per_rep.csv, A_summary.csv, A_by_dataset.csv,
              A_offset.csv, A_delta_range.csv, A_bic.csv,
              B_transfer.csv, rows.tex
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
sys.path.insert(0, os.path.join(P, 'src_2D', 'revision'))
import p1_final as F                                        # noqa: E402
import p1_hs as H                                           # noqa: E402
import selection as sel                                     # noqa: E402

_TAG = os.environ.get('P1_TAG', '')
OUT = os.path.join(P, 'results', 'p1_hs' + _TAG, 'perp_term')

T18 = (F.G_TEMPLATE, list(F.G_FEATS), tuple(F.P0))
TNEW = (F.G_TEMPLATE + ' + (@2#)*(1 - crosswise_sph)',
        sorted(set(F.G_FEATS) | {'CSF', 'crosswise_sph'}),
        tuple(F.P0) + (0.0,))
K18 = 5                     # PySR complexity of the eq. (18) correction
KNEW = K18 + 6              # + ( * c ( - 1 Phi_perp ) ): six more nodes


def use(form):
    F.G_TEMPLATE, F.G_FEATS = form[0], form[1]
    return form[2]


def delta(p, d, form):
    use(form)
    return F.g_of(p, d)


def target(d):
    """Newton-term target and fit mask, as in p6_main_figs.empirical_cn."""
    cs_hs, ct, newt, w, sl = H.parts(d)
    cs_t = (1.0 - w)*cs_hs + w*sl
    base = cs_t/d.Re.values + ct/np.sqrt(d.Re.values)
    t_ = (d.Cd.values - base)/newt
    share = newt/(base + newt)
    return t_, (t_ > 0.05) & (share > 0.3)


def subsets(d):
    return {'TRAIL': (d.campaign == 'TRAIL').values,
            'Kobschall': (d.campaign == 'Kobschall').values,
            'fibers': ((d.campaign == 'Tatsii')
                       & ~d.family.str.endswith(':sphere')).values}


def part_a():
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
        for lab, form in (('eq1', T18), ('new', TNEW)):
            p0 = use(form)
            p = F.fit(tr, p0)
            cd, v = F.drag(te, p), F.speed(te, p)
            r[f'{lab}_drag'] = H.mape(cd, te.Cd.values)
            r[f'{lab}_speed'] = H.mape(v, te.v.values)
            r[f'{lab}_a'], r[f'{lab}_b'] = float(p[0]), float(p[1])
            if lab == 'new':
                r['new_c'] = float(p[2])
            r[f'{lab}_dsph'] = float(delta(p, row, form)[0])
            for s, m in subsets(te).items():
                if m.sum() >= 5:
                    drows.append(dict(
                        rep=rep, form=lab, dataset=s, n=int(m.sum()),
                        drag=H.mape(cd[m], te.Cd.values[m]),
                        speed=H.mape(v[m], te.v.values[m])))
        rows.append(r)
        print(f'rep {rep:2d}  Eq1 {r["eq1_drag"]:6.2f} {r["eq1_speed"]:6.2f}'
              f'   new {r["new_drag"]:6.2f} {r["new_speed"]:6.2f}  '
              f'a {r["new_a"]:.4f} b {r["new_b"]:.4f} c {r["new_c"]:+.4f}'
              f'  dsph {r["new_dsph"]:+.4f}')
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'A_per_rep.csv'), index=False)
    diff = t.eq1_drag - t.new_drag             # positive: new form better
    s = dict(
        new_drag=t.new_drag.mean(), new_drag_sd=t.new_drag.std(),
        new_speed=t.new_speed.mean(), new_speed_sd=t.new_speed.std(),
        eq1_drag=t.eq1_drag.mean(), eq1_drag_sd=t.eq1_drag.std(),
        eq1_speed=t.eq1_speed.mean(), eq1_speed_sd=t.eq1_speed.std(),
        dCD=diff.mean(), dCD_sd=diff.std(),
        new_better=int((diff > 0).sum()),
        dvt=(t.eq1_speed - t.new_speed).mean(),
        dvt_sd=(t.eq1_speed - t.new_speed).std(),
        new_better_vt=int((t.new_speed < t.eq1_speed).sum()),
        window_lo=lo, window_hi=hi)
    for k in ('a', 'b', 'c'):
        x = t[f'new_{k}']
        s.update({f'{k}_mean': x.mean(), f'{k}_min': x.min(),
                  f'{k}_max': x.max()})
    s['dsph_min'], s['dsph_max'] = t.new_dsph.min(), t.new_dsph.max()
    s['at_lower_edge'] = int((t.new_dsph <= lo + 1e-3).sum())
    s['at_upper_edge'] = int((t.new_dsph >= hi - 1e-3).sum())
    pd.DataFrame([s]).to_csv(os.path.join(OUT, 'A_summary.csv'),
                             index=False)
    print('\nA1/A2 summary')
    print(pd.Series(s).round(4).to_string())

    dd = pd.DataFrame(drows)
    g = (dd.groupby(['dataset', 'form'])
         .agg(reps=('rep', 'nunique'), drag=('drag', 'mean'),
              drag_sd=('drag', 'std'), speed=('speed', 'mean'),
              speed_sd=('speed', 'std')).reset_index())
    g.to_csv(os.path.join(OUT, 'A_by_dataset.csv'), index=False)
    print('\nA3 by dataset (held out, reps with >= 5 runs)')
    print(g.round(2).to_string(index=False))

    # all-family fits, for the offset, delta range, BIC and Part B
    fits = {}
    for lab, form in (('eq1', T18), ('new', TNEW)):
        fits[lab] = F.fit(d_all, use(form))
    print(f'\nall 33 families: Eq1 {np.round(fits["eq1"], 4)}, '
          f'new {np.round(fits["new"], 4)}')

    # Köbschall minus TRAIL residual at matched CSF (per-particle mean)
    t_, ok = target(d_all)
    q = d_all[ok].copy()
    q['t'] = t_[ok]
    orows = []
    for lab, form in (('eq1 published', T18), ('eq1 refit', T18),
                      ('new', TNEW)):
        p = ([0.7346, 0.8502] if lab == 'eq1 published'
             else fits['eq1' if 'eq1' in lab else 'new'])
        q['r'] = np.log10(q.t.values) - delta(p, q, form)
        pp = q.groupby('group').agg(campaign=('campaign', 'first'),
                                    CSF=('CSF', 'first'), r=('r', 'mean'))
        m = (pp.CSF >= 0.45) & (pp.CSF <= 0.75)
        k_ = pp[m & (pp.campaign == 'Kobschall')].r.mean()
        t__ = pp[m & (pp.campaign == 'TRAIL')].r.mean()
        orows.append(dict(form=lab, kob=k_, trail=t__, gap=k_ - t__))
    to = pd.DataFrame(orows)
    to.to_csv(os.path.join(OUT, 'A_offset.csv'), index=False)
    print('\nA4 matched-CSF offset (per particle, dex)')
    print(to.round(4).to_string(index=False))

    # delta range on the training data and on MASCDB
    rr = []
    for lab, form in (('eq1', T18), ('new', TNEW)):
        dl = delta(fits[lab], d_all, form)
        rr.append(dict(form=lab, data='training (1186 runs)',
                       min=dl.min(), max=dl.max()))
    mas = mascdb_inputs()
    for lab, form in (('eq1', T18), ('new', TNEW)):
        env = pd.DataFrame({'CSF': mas.csf2.values,
                            'crosswise_sph': mas.perp2.values})
        for c in form[1]:
            if c not in env:
                env[c] = np.nan
        dl = delta(fits[lab], env, form)
        rr.append(dict(form=lab, data=f'MASCDB ({len(mas)} flakes)',
                       min=np.nanmin(dl), max=np.nanmax(dl)))
    tr_ = pd.DataFrame(rr)
    tr_.to_csv(os.path.join(OUT, 'A_delta_range.csv'), index=False)
    print('\nA5 range of delta')
    print(tr_.round(4).to_string(index=False))

    # BIC as in p1_hs: residual per particle, n = particles,
    # k = PySR complexity
    brow = []
    for lab, form, k in (('eq1', T18, K18), ('new', TNEW, KNEW)):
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
    # complexity at which the new form would break even
    m0, m1 = tb.mse.iloc[0], tb.mse.iloc[1]
    n = tb.n.iloc[0]
    tb['k_break_even'] = K18 + n*np.log(m0/m1)/np.log(n)
    tb.to_csv(os.path.join(OUT, 'A_bic.csv'), index=False)
    print('\nA6 BIC (all 33 families)')
    print(tb.round(4).to_string(index=False))
    use(T18)
    return t, s, g, to, tr_, tb, fits


def mascdb_inputs():
    """csf2 and Phi_perp,2 of the deployed flakes, as p3_mascdb.main
    selects them (quality, Re > 10, perimeter-validity domain)."""
    import p3_mascdb as M
    dep = M.load(require_mass=False)
    dep = pd.concat([dep.reset_index(drop=True), M.law(dep)], axis=1)
    dep = dep[dep.Re > M.RE_MIN]
    ok = (dep.phi2 < 1.0 - 1e-9) & (dep.D_ref >= M.DMAX_MIN_PX*M.PX)
    return dep[ok]


def part_b(fits):
    import p2_closure as C
    d = pd.read_csv(os.path.join(P, 'results',
                                 'revision_2026-10-27' + _TAG,
                                 'P2_merged_frame.csv'))
    folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                     'folds.csv'))
    ALL = {'area', 'sph', 'csf', 'gate'}
    orig_delta = C.delta_of

    def make_delta(g, feats, two_d):
        """delta with the inputs in `two_d` taken from silhouettes."""
        def f(dd, g3):
            sub = dd.copy()
            for k, c in (('CSF', 'csf2'), ('crosswise_sph', 'perp2')):
                if k in two_d:
                    sub[k] = dd[c].values
            return np.asarray(H.on(g, sub, feats), float)
        return f

    def expr(form, p):
        use(form)
        return F.g_expr(p), form[1]

    def heldout(cd, v, obs, m):
        dr, sp = [], []
        for r_ in sorted(folds.rep.unique()):
            te = set(folds[(folds.rep == r_)
                           & (folds.split == 'test')].group)
            k = d.group.isin(te).values & m
            if k.sum() < 5:
                continue
            dr.append(H.mape(cd[k], obs[k]))
            sp.append(H.mape(v[k], d.v.values[k]))
        return np.mean(dr), np.std(dr, ddof=1), np.mean(sp), \
            np.std(sp, ddof=1), len(dr)

    cases = []
    for lab, form in (('equation (1)', T18), ('new form', TNEW)):
        g, feats = expr(form, fits['eq1' if form is T18 else 'new'])
        cases += [
            (lab, 'all inputs 3D (SR-3D)', ALL, set(), g, feats),
            (lab, 'all inputs 2D (SR-2D)', set(),
             {'CSF', 'crosswise_sph'}, g, feats),
            (lab, 'correction inputs from 2D', ALL,
             {'CSF', 'crosswise_sph'}, g, feats),
            (lab, 'correction: CSF from 2D only', ALL, {'CSF'}, g, feats),
            (lab, 'correction: Phi_perp from 2D only', ALL,
             {'crosswise_sph'}, g, feats),
            (lab, 'SR-2D with Phi_perp in delta from 3D', set(),
             {'CSF'}, g, feats)]
    rows = []
    for c_ in cases:
        lab, row, g3, two_d, g, feats = c_
        C.delta_of = make_delta(g, feats, two_d)
        cd, v, obs = C.forward(d, 0, 0, g3)
        for camp, cl in (('TRAIL', 'TRAIL'), ('Kobschall', 'Kobschall'),
                         ('Tatsii', 'fibers')):
            m = (d.campaign == camp).values
            dr, drs, sp, sps, n = heldout(cd, v, obs, m)
            rows.append(dict(form=lab, row=row, dataset=cl, reps=n,
                             drag=dr, drag_sd=drs, speed=sp,
                             speed_sd=sps))
    C.delta_of = orig_delta
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'B_transfer.csv'), index=False)
    print(f'\nPART B ({len(d)} runs, Re > 10)')
    pv = t.pivot_table(index=['form', 'row'], columns='dataset',
                       values=['speed', 'drag'], sort=False)
    print(pv.round(1).to_string())
    return t


def latex(s, g, t):
    L = ['% Table S2(a.1) row', (
        f'\\quad $a^{{\\mathrm{{CSF}}}}-b+c\\,(1-\\Phi_\\perp)$ & 3 & '
        f'{s["new_drag"]:.2f} $\\pm$ {s["new_drag_sd"]:.2f} & '
        f'{s["new_speed"]:.2f} $\\pm$ {s["new_speed_sd"]:.2f} & '
        f'{s["new_better"]}/20 & '
        + (f'+{s["dCD"]:.2f}' if s['dCD'] >= 0
           else f'$-${abs(s["dCD"]):.2f}')
        + f' $\\pm$ {s["dCD_sd"]:.2f} \\\\'), '',
        '% Table S6 rows (v_t: TRAIL, Kobschall, Tatsii | C_D: same)']

    def s6(form, row, label):
        x = t[(t.form == form) & (t.row == row)].set_index('dataset')
        o = ['TRAIL', 'Kobschall', 'fibers']
        return (label + ' & ' + ' & '.join(f'{x.loc[k, "speed"]:.1f}'
                                           for k in o) + ' & '
                + ' & '.join(f'{x.loc[k, "drag"]:.1f}' for k in o)
                + ' \\\\')
    L += [s6('new form', 'all inputs 2D (SR-2D)',
             'SR-2D with $c\\,(1-\\Phi_{\\perp,2})$ (all inputs 2D)'),
          s6('new form', 'correction inputs from 2D',
             '\\quad SR-3D with $c\\,(1-\\Phi_\\perp)$, correction '
             'inputs from 2D'),
          s6('new form', 'correction: Phi_perp from 2D only',
             '\\quad SR-3D with $c\\,(1-\\Phi_\\perp)$, '
             '$\\Phi_\\perp$ in $\\delta$ from 2D only'), '',
          '% Table S7 per-run columns (C_D, v_t), mean +/- SD']
    for k, lab in (('TRAIL', 'TRAIL'), ('Kobschall', 'K\\"obschall'),
                   ('fibers', 'Tatsii fibers')):
        x = t[(t.form == 'new form') & (t.row == 'all inputs 2D (SR-2D)')
              & (t.dataset == k)].iloc[0]
        L.append(f'% {lab}: \\quad SR-2D, $\\delta$ with '
                 f'$c\\,(1-\\Phi_{{\\perp,2}})$ & {x.drag:.1f} $\\pm$ '
                 f'{x.drag_sd:.1f} & {x.speed:.1f} $\\pm$ '
                 f'{x.speed_sd:.1f} & -- & -- & -- \\\\')
    tex = '\n'.join(L)
    open(os.path.join(OUT, 'rows.tex'), 'w').write(tex + '\n')
    print('\n' + tex)


def main():
    print('run settings: ' + ' '.join(f'{k}={v}' for k, v in
                                      H.effective_env().items()))
    os.makedirs(OUT, exist_ok=True)
    _, s, g, *_, fits = part_a()
    t = part_b(fits)
    latex(s, g, t)
    print(f'\n-> {OUT}')


if __name__ == '__main__':
    main()
