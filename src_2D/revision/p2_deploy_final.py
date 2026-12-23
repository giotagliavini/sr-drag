#!/usr/bin/env python3
"""Field mass-size relations m = a d_max^b retrieved from the 95450
deployable MASCDB flakes with SR-2D, the H-S scaffold on 2D inputs, and
H-W (Table 4, Fig. 6), with the per-class exponents (Table S11).

SR-2D and H-W differ in exponent by 0.24 to 0.26 whatever the estimator
(OLS, binned medians, reduced major axis); the spread across estimators
is the uncertainty quoted, since flakes from one storm are not
independent and a bootstrap over flakes would be too narrow. No absolute
exponent is claimed.

    P1_TAG=<tag> python src_2D/revision/p2_deploy_final.py

Writes to results/revision_2026-10-27<TAG>/: P2_deploy_final.csv,
P2_deploy_table.csv, P2_deploy_byclass.csv, P2_deploy_allclass_rows.csv
and figP2_03_deploy.{png,pdf}.
"""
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
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'font.family': 'serif',
                            'font.serif': ['Times New Roman', 'Nimbus Roman',
                                           'Liberation Serif'],
                            'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
                            'font.size': 17})
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import p3_mascdb as MD                                   # noqa: E402
from p2_deploy_compare import REES, drag, to_dmax        # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
FL = os.path.join(P, 'paper', 'floats' + _TAG)
RHO_ICE = 916.7
LAWS = ['SR-2D', 'scaffold', 'H-W']
COL = {'SR-2D': '#0072B2', 'scaffold': '#E69F00', 'H-W': '#7F7F7F'}
NAME = {'SR-2D': 'SR-2D', 'scaffold': 'H-S scaffold, 2D inputs',
        'H-W': 'Heymsfield-Westbrook'}
TEX = {'SR-2D': r'\textbf{SR-2D}', 'scaffold': r'H-S scaffold, $g=0$',
       'H-W': r'\citet{Heymsfield2010}'}


def head(t):
    print(f'\n{"="*72}\n{t}\n{"="*72}')


def fits(x, y):
    """OLS, binned medians and reduced major axis of log m on log D."""
    g = np.isfinite(x) & np.isfinite(y)
    x, y = x[g], y[g]
    b_ols, a_ols = np.polyfit(x, y, 1)
    sx, sy = x.std(), y.std()
    b_rma = np.sign(np.corrcoef(x, y)[0, 1])*sy/sx
    ed = np.linspace(x.min(), x.max(), 13)
    ib = np.digitize(x, ed[1:-1])
    keep = [i for i in range(12) if (ib == i).sum() > 30]
    bx = np.array([x[ib == i].mean() for i in keep])
    by = np.array([np.median(y[ib == i]) for i in keep])
    b_bin = np.polyfit(bx, by, 1)[0]
    return dict(n=int(g.sum()), a=10**a_ols, b=b_ols,
                b_binned=b_bin, b_rma=b_rma)


def main():
    # the float folder may not exist yet
    os.makedirs(FL, exist_ok=True)
    head('Retrieving the deployable flakes three times')
    d = MD.load(require_mass=False)
    msk, mass = None, {}
    for law in LAWS:
        cd, m, Re, Ph = drag(d, law)
        if msk is None:
            msk = ((Re > MD.RE_MIN) & (Ph < 1 - 1e-9)
                   & (d.D_ref.values >= MD.DMAX_MIN_PX*MD.PX))
        mass[law] = m[msk]*1e6
    Dmm = d.D_ref.values[msk]*1e3
    cls = d.snowflake_class_name.values[msk]
    rho = {law: mass[law]*1e-6/(np.pi/6*(Dmm*1e-3)**3) for law in LAWS}
    print(f'  {msk.sum()} deployable flakes, '
          f'{(cls == "aggregate").sum()} of them aggregate class')

    rows = []
    for sub, sel in (('all flakes', np.ones(len(Dmm), bool)),
                     ('aggregate class', cls == 'aggregate')):
        for law in LAWS:
            r = fits(np.log10(Dmm[sel]), np.log10(mass[law][sel]))
            r.update(subset=sub, law=law,
                     rho_median=float(np.median(rho[law][sel])),
                     frac_above_ice=100*float((rho[law][sel]
                                               > RHO_ICE).mean()))
            rows.append(r)
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 240)
    print()
    print(t[['subset', 'law', 'n', 'a', 'b', 'b_binned', 'b_rma',
             'rho_median', 'frac_above_ice']].to_string(
                 index=False, float_format=lambda x: f'{x:9.4f}'))
    t.to_csv(os.path.join(OUT, 'P2_deploy_final.csv'), index=False)

    head('The SR-2D minus H-W gap, under each estimator')
    gaps = {}
    for sub in ('all flakes', 'aggregate class'):
        s = t[t.subset == sub].set_index('law')
        g = {k: float(s.loc['SR-2D'][k] - s.loc['H-W'][k])
             for k in ('b', 'b_binned', 'b_rma')}
        gaps[sub] = g
        print(f'  {sub:16s} OLS {g["b"]:+.3f}   binned '
              f'{g["b_binned"]:+.3f}   RMA {g["b_rma"]:+.3f}   '
              f'-> range {min(g.values()):+.2f} to {max(g.values()):+.2f}')

    aR, bR = to_dmax(*REES['aggregates'])
    # per-class exponents, same quantity on the same flakes
    bc = pd.read_csv(os.path.join(OUT, 'P2_T2_field_by_class.csv'))
    pvc = bc.pivot_table(index='cls', columns='law', values='b')
    nnc = bc[bc.law == 'SR-2D'].set_index('cls').n
    pvc['gap'] = pvc['SR-2D'] - pvc['H-W']
    pvc['n'] = nnc
    # share of each class on which the slender-body gate fires
    # (Section 3.2.3 quotes it for all flakes and columnar crystals)
    _w = MD.law(d).gate.values[msk]
    pvc['gate_pct'] = pd.Series(
        {c: 100.0*float((_w[cls == c] > 0.5).mean())
         for c in pvc.index if (cls == c).any()})
    print(f'  slender gate fires on {100*float((_w > 0.5).mean()):.3f} % '
          f'of the deployable flakes')
    # the aggregate row stays here as well as in Table 4; only the
    # pooled ALL row is dropped
    pvc = pvc.drop(index=[i for i in ('ALL',) if i in pvc.index])
    pvc = pvc.sort_values('n', ascending=False)

    body = []
    for sub in ('all flakes', 'aggregate class'):
        s_ = t[t.subset == sub].set_index('law')
        body.append(r'\multicolumn{7}{@{}l}{\textit{%s} (%d flakes)}\\'
                    % (sub, int(s_.iloc[0].n)))
        for law in LAWS:
            r = s_.loc[law]
            f = ((lambda x, n: r'\textbf{%.*f}' % (n, x))
                 if law == 'SR-2D' else (lambda x, n: '%.*f' % (n, x)))
            body.append(r'\quad %s & %s & %s & %s & %s & %s & %s \\' % (
                TEX[law], f(r.a, 4), f(r.b, 3), f(r.b_binned, 3),
                f(r.b_rma, 3), f(r.rho_median, 1), f(r.frac_above_ice, 3)))
        g = gaps[sub]
        body.append(r'\quad \emph{SR-2D $-$ \citet{Heymsfield2010}} & '
                    r'& \textbf{%+.3f} & \textbf{%+.3f} & \textbf{%+.3f} '
                    r'& & \\' % (g['b'], g['b_binned'], g['b_rma']))
        body.append(r'\addlinespace')
    body.append(r'\multicolumn{7}{@{}l}{\textit{the remaining MASCDB '
                r'classes, ordinary least squares}}\\')
    body.append(r'\quad \emph{class} & \emph{flakes} & \emph{SR-2D} '
                r'& \emph{H-S scaffold} & \emph{\citet{Heymsfield2010}} '
                r'& \emph{gap} & \\')
    for i, r in pvc.iterrows():
        body.append(r'\quad %s & %d & %.3f & %.3f & %.3f & %+.3f & \\'
                    % (i.replace('_', ' '), int(r.n), r['SR-2D'],
                       r['scaffold'], r['H-W'], r.gap))

    gA, gG = gaps['all flakes'], gaps['aggregate class']
    bagg = float(t[(t.subset == 'aggregate class')
                   & (t.law == 'SR-2D')].b.iloc[0])
    cap = (
        r'The retrieved mass-size relation $m=a\,d_\mathrm{max}^{\,b}$ '
        r'($m$ in mg, $d_\mathrm{max}$ in mm) from the same 95\,450 '
        r'MASCDB flakes, obtained three times from '
        r'$m=\rho_f C_D v_t^2 A/(2g)$ at the measured fall speed, once '
        r'with each formulation. Three estimators are given because '
        r'the absolute exponent depends on the choice: ordinary least '
        r'squares on $\log m$ against $\log d_\mathrm{max}$, medians '
        r'in twelve logarithmic size bins, and reduced major axis. '
        r'The \emph{difference} between formulations does not depend '
        r'on it, and that difference is the result: SR-2D retrieves a '
        r'mass that grows faster with size than '
        r'\citet{Heymsfield2010} does, by '
        + f'{min(gA.values()):.2f} to {max(gA.values()):.2f}'
        + r' on all flakes and '
        + f'{min(gG.values()):.2f} to {max(gG.values()):.2f}'
        + r' on the aggregate class, and the gap keeps its sign in '
        r'every class of the third block. No absolute exponent is '
        r'claimed: corrected for the size trend of its own laboratory '
        r"residual, SR-2D's aggregate-class exponent moves from "
        + f'{bagg:.3f}' + r' to 1.885, and the laboratory predicts a '
        r'gap of only $+0.02$ on aggregates. The comparison therefore '
        r'shows that the choice of drag law changes the retrieved '
        r'mass-size relation, not which law is right. The uncertainty '
        r'on the gap is the spread across estimators, not a bootstrap '
        r'over flakes: flakes recorded in one storm at one site are '
        r'not independent, so such an interval would be too narrow by '
        r'an unknown factor. Graupel, the class with no counterpart '
        r'in the laboratory set, gives the smallest gap. The last two '
        r'columns confirm that every retrieval is physically '
        r'admissible.')
    tex = (r'\begin{table}[h]\centering' '\n'
           r'\caption{' + cap + r'}' '\n'
           r'\label{tab:deploy}' '\n'
           r'\begin{tabular}{@{}lcccccc@{}}' '\n'
           r'\toprule' '\n'
           r'& & \multicolumn{3}{c}{exponent $b$ by estimator}' '\n'
           r'& \multicolumn{2}{c}{density (kg/m$^3$)} \\' '\n'
           r'\cmidrule(lr){3-5}\cmidrule(l){6-7}' '\n'
           r'formulation & $a$ & OLS & binned & RMA & median '
           r'& above ice (\%) \\' '\n'
           r'\midrule' '\n'
           + '\n'.join(body) + '\n'
           r'\bottomrule' '\n'
           r'\end{tabular}' '\n'
           r'\end{table}' '\n')
    # `tex` is not written: this script produces the numbers only
    t.to_csv(os.path.join(OUT, 'P2_deploy_table.csv'), index=False)
    # Table S11 also gives the median effective density with SR-2D and
    # H-W, and two all-class rows, the second without the flakes with
    # A_r,2 < 0.2
    _L = MD.law(d)
    _Ar = _L.Ar2.values[msk]
    _gate = _L.gate.values[msk]
    for _c in pvc.index:
        _k = cls == _c
        pvc.loc[_c, 'rho_SR'] = float(np.median(rho['SR-2D'][_k]))
        pvc.loc[_c, 'rho_HW'] = float(np.median(rho['H-W'][_k]))
    _extra = []
    for _lab, _k in (('all classes', np.ones(len(Dmm), bool)),
                     ('all classes, Ar2>=0.2', _Ar >= 0.2)):
        _r = {law: fits(np.log10(Dmm[_k]),
                        np.log10(mass[law][_k]))['b'] for law in LAWS}
        _extra.append(dict(
            cls=_lab, n=int(_k.sum()),
            **{law: _r[law] for law in LAWS},
            gap=_r['SR-2D'] - _r['H-W'],
            rho_SR=float(np.median(rho['SR-2D'][_k])),
            rho_HW=float(np.median(rho['H-W'][_k])),
            gate_pct=100*float((_gate[_k] > 0.5).mean())))
    pd.DataFrame(_extra).to_csv(
        os.path.join(OUT, 'P2_deploy_allclass_rows.csv'), index=False)
    print('  -> P2_deploy_allclass_rows.csv (the two all-class rows '
          'of Table S5a)')
    pvc.to_csv(os.path.join(OUT, 'P2_deploy_byclass.csv'))
    print('  -> P2_deploy_table.csv, P2_deploy_byclass.csv')

    # Fig. 6
    fig, ax = plt.subplots(figsize=(9.6, 7.4))
    D = np.logspace(np.log10(1.2), np.log10(8.0), 200)
    s = t[t.subset == 'all flakes'].set_index('law')
    smp = np.random.default_rng(1).choice(len(Dmm),
                                          min(4000, len(Dmm)), replace=False)
    ax.scatter(Dmm[smp], mass['SR-2D'][smp], s=4, c='#0072B2',
               alpha=0.16, lw=0, zorder=1)
    # Westbrook: a slope band, no prefactor of its own
    anc = aR*2.0**bR
    for lo, hi in [(1.95, 2.15)]:
        ax.fill_between(D, anc*(D/2.0)**lo, anc*(D/2.0)**hi,
                        color='#009E73', alpha=0.17, zorder=2,
                        label=r'Westbrook+ 2004, $d_f=2.05\pm0.1$'
                              '\n(slope only, set at 2 mm)')
    for law in LAWS:
        r = s.loc[law]
        ax.plot(D, r.a*D**r.b, color=COL[law], lw=3.0, zorder=5,
                label=f'{NAME[law]}, $b$ = {r.b:.2f}')
    ax.plot(D, aR*D**bR, color='#D55E00', lw=2.6, ls=':', zorder=4,
            label=f'Rees+ 2021 aggregates, $b$ = {bR:.2f}')
    aA, bA = to_dmax(*REES['all'])
    ax.plot(D, aA*D**bA, color='#D55E00', lw=2.6, ls='-', zorder=4,
            label=f'Rees+ 2021 all, $b$ = {bA:.2f}')
    ax.plot(D[D >= 2], 0.073*D[D >= 2]**1.4, color='#00C08B', lw=2.4,
            ls='-.', zorder=4, label='Locatelli & Hobbs 1974, $b$ = 1.4')
    ax.set(xscale='log', yscale='log', xlim=(1.2, 8), ylim=(5e-3, 5),
           xlabel='$d_{max}$ (mm)', ylabel='retrieved mass (mg)')
    ax.xaxis.set_major_locator(FixedLocator([2, 3, 4, 6, 8]))
    ax.xaxis.set_major_formatter(FixedFormatter(['2', '3', '4', '6', '8']))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(color='0.9', lw=0.8, which='both')
    ax.tick_params(which='both', top=True, right=True)
    ax.legend(fontsize=11.5, loc='upper left', frameon=True,
              framealpha=0.95, edgecolor='0.55')
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'figP2_03_deploy.{e}'),
                    dpi=160 if e == 'png' else None)
    print('  -> figP2_03_deploy.{png,pdf}')


if __name__ == '__main__':
    main()
