#!/usr/bin/env python3
"""Part 1 figures: Figs. 3, 4 and S1, and the parity grids of Figs. S2,
S3, S5 and S6.

Every printed error is a mean over the 20 repetitions of the error on
the held-out families, and every SR-3D point is the run's prediction
averaged over the repetitions that held it out. Both come from
p6_basis, which also feeds Table 2.

    python src/revision/p6_main_figs.py

Writes results/p1_hs<TAG>/figures/
    fig04_correction.{pdf,png}            Fig. 3
    fig05_accuracy.{pdf,png}              Fig. 4
    fig01_baseline_drag_parity.*          Fig. S2
    fig02_baseline_speed_parity.*         Fig. S3
    figS2_/figS3_..._parity_rest.*        Figs. S5, S6
    figS1_design.*                        Fig. S1
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, HERE)
import p1_figures as G                                   # noqa: E402
import p1_hs as H                                        # noqa: E402
import p1_law                                            # noqa: E402
import p1_models as M                                    # noqa: E402
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.patches import Patch                     # noqa: E402
from p6_basis import basis, NAME, LONG, r2_log           # noqa: E402

FIG = os.path.join(P, 'results', 'p1_hs' + _TAG, 'figures')
REV = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
# formulations in the bars of Fig. 4; C-C appears only in Figs. S5-S6
SHOWN = ['SR-3D', 'H-S', 'M-W', 'H-W']
COL = {'SR-3D': G.CLR[G.OURS], 'H-S': G.CLR['H-S'], 'M-W': G.CLR['M-W'],
       'H-W': G.CLR['H-W'], 'C-C': G.CLR['C-C'], 'B-B': G.CLR['B-B'],
       'K-P': G.CLR['K-P'], 'C-G': G.CLR['C-G']}
# class edges of Figs. 3b, 3c and 4c
E_CN = np.linspace(0, 1, 9)          # 8 CSF classes, Fig. 3b medians
E_RATIO = np.linspace(0, 1, 11)      # 10 CSF classes, Fig. 3c
E_RE = np.logspace(0, 4, 13)         # 12 Re classes, Fig. 4c


def empirical_cn(d, p):
    """C_N/C_N^{H-S} implied by each run, on the training filter of the
    search (phi_N > 0.3, t_i > 0.05), for Fig. 3b.

    The lines below copy the target block of p1_hs.main(); keep the two
    in step. Returns (ratio per run, NaN outside the filter; runs kept).
    """
    cs_hs, ct, newt, w, sl = H.parts(d)
    cs_t = (1.0 - w)*cs_hs + w*sl        # P1_TARGET=blended, kappa=1
    base = cs_t/d.Re.values + ct/np.sqrt(d.Re.values)
    t_ = (d.Cd.values - base)/newt
    share = newt/(base + newt)
    r = np.full(len(d), np.nan)
    ok = (t_ > 0.05) & (share > 0.3)
    r[ok] = t_[ok]
    return r, int(ok.sum())


def fig3(B, p):
    """Fig. 3: what the correction does, four panels."""
    d = B.d
    fig, axs = plt.subplots(2, 2, figsize=(16.4, 13.0))

    # (a) the slender-body gate
    G._gate_into(fig, axs[0, 0], d)

    # (b) the correction the data ask for
    ax = axs[0, 1]
    r, n_ok = empirical_cn(d, p)
    q = (pd.DataFrame(dict(group=d.group.values, CSF=d.CSF.values,
                           campaign=d.campaign.values, r=r))
         .dropna().groupby('group')
         .agg(campaign=('campaign', 'first'), CSF=('CSF', 'first'),
              r=('r', 'median')).reset_index())
    # dataset colours as in the parity figures; reference lines in black
    # so that colour always means data
    for c in G.CAMPS:
        s = q[q.campaign == c]
        ax.scatter(s.CSF, s.r, s=95, c=G.CAMP[c], marker=G.MK[c],
                   alpha=.60, lw=0, label=G.SHOW[c])
    bx, by = G.binned(q.CSF.values, q.r.values, E_CN, nmin=6)
    ax.plot(bx, by, color='0.15', lw=2.2, marker='D', ms=10, ls='none',
            markeredgecolor='white', markeredgewidth=1.1,
            label='median of the data')
    x = np.linspace(0.02, 1.0, 300)
    ax.plot(x, 10.0**p1_law.eval_params(p, {'CSF': x}),
            color='k', lw=3.2, label='SR-3D')
    ax.axhline(1, color='k', lw=1.8, ls=':', label='H-S')
    ax.set(xlabel='CSF', ylabel='$C_N\\,/\\,C_N^{\\,\\mathrm{H‐S}}$',
           ylim=(0.3, 3.15), xlim=(0, 1.04))
    G.frame(ax)
    ax.legend(loc='upper right', fontsize=18.2, ncol=2,
              columnspacing=1.1, handlelength=1.5, **G.LEG)

    # (c) what it delivers, held out
    ax = axs[1, 0]
    cd_sr, _, _ = B.pred('SR-3D, equation (1)')
    pr_hs = np.asarray(M.predictions(d, ['H-S'])['H-S'][0])
    for nm, pred in (('H-S', pr_hs), ('SR-3D', cd_sr)):
        ratio = pred/d.Cd.values
        bx, md, lo, hi = G.binned(d.CSF.values, ratio, E_RATIO,
                                  nmin=12, iqr=True)
        ax.fill_between(bx, lo, hi, color=COL[nm], alpha=.18, lw=0)
        ax.plot(bx, md, color=COL[nm], lw=3.2, marker='o', ms=10,
                label=nm)
    ax.axhline(1, color='0.25', lw=1.6)
    # one neutral entry for both bands (they are the 25th-75th
    # percentile of the per-run ratio in each CSF class)
    from matplotlib.patches import Patch as _P
    h_, l_ = ax.get_legend_handles_labels()
    h_.append(_P(facecolor='0.75', alpha=.45, label='interquartile range'))
    ax.set(xlabel='CSF', ylabel=r'$\hat{C}_{D,i}\,/\,C_{D,i}$',
           ylim=(0.45, 1.62), xlim=(0, 1.04))
    G.frame(ax)
    ax.legend(handles=h_, loc='lower right', **G.LEG)

    # (d) the slender-body term on the fibres, held out
    ax = axs[1, 1]
    t6 = pd.read_csv(os.path.join(REV, 'D6_fig3d_fibers.csv'))
    fams = list(dict.fromkeys(t6.family))
    x = np.arange(len(fams))
    # one correlation with the slender-body blend off and on, not two
    # formulations, so the bars get their own palette
    for k, off, col, lab in (
            (0, -.21, '#9ECAE1', r'$\kappa=0$ (H-S viscous term)'),
            (1, +.21, '#08519C', r'$\kappa=1$ (slender-body limit)')):
        s = t6[t6.kappa == k].set_index('family').loc[fams]
        ax.bar(x + off, s.heldout_Cd_mape.values, .42, color=col,
               zorder=3, label=lab)
        for xx, vv in zip(x + off, s.heldout_Cd_mape.values):
            ax.text(xx, vv + 0.8, f'{vv:.1f}', ha='center',
                    fontsize=18.2, zorder=6)
    ax.set(xticks=x, ylabel=r'$\mathrm{MAPE}(C_D)$ (%)', ylim=(0, 46),
           xlabel='fiber families')
    ax.set_xticklabels(fams, fontsize=22.1)
    ax.grid(axis='y', color='0.85', lw=0.8, zorder=0)
    ax.tick_params(which='both', top=True, right=True)
    ax.legend(loc='upper right', fontsize=20.8, **G.LEG)

    for a, L in zip(axs.ravel(), ('(a)', '(b)', '(c)', '(d)')):
        G.tag(a, L)
    fig.tight_layout()
    _save(fig, 'fig04_correction')
    return dict(n_runs_filter=n_ok, n_particles_panel_b=len(q),
                per_dataset=q.campaign.value_counts().to_dict())


def fig4(B):
    """Fig. 4: how accurate, and where the data sit."""
    d = B.d
    fig = plt.figure(figsize=(16.4, 15.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], hspace=0.30,
                          wspace=0.20)
    axb = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]

    # (a, b) held-out error
    vals = {}
    for j, (q, lab) in enumerate(
            (('drag', r'$\mathrm{MAPE}(C_D)$ (%)'),
             ('speed', r'$\mathrm{MAPE}(v_t)$ (%)'))):
        ax, x = axb[j], np.arange(len(SHOWN))
        mu = [B.mape(LONG[n], qty=q)[0] for n in SHOWN]
        sd = [B.mape(LONG[n], qty=q)[1] for n in SHOWN]
        vals[q] = list(zip(SHOWN, mu, sd))
        for i, n in enumerate(SHOWN):
            # no error bars (the spreads are in Table 2); M-W, derived
            # from TRAIL data, is flagged in the caption
            ax.bar(x[i], mu[i], 0.66, color=COL[n], zorder=3)
            ax.text(x[i], mu[i] + max(mu)*0.035,
                    f'{mu[i]:.1f}', ha='center', fontsize=20.8, zorder=6)
        ax.set(xticks=x, ylabel=lab, ylim=(0, max(mu)*1.22))
        ax.set_xticklabels(SHOWN)
        ax.grid(axis='y', color='0.88', lw=0.9, zorder=0)
        ax.tick_params(which='both', top=True, right=True)
        G.tag(ax, '(a)' if j == 0 else '(b)')


    # (c) the measurements and what each formulation says
    ax = fig.add_subplot(gs[1, :])
    for c in G.CAMPS:
        s = d[d.campaign == c]
        ax.scatter(s.Re, s.Cd, s=95, marker=G.MK[c], facecolors='none',
                   edgecolors=G.DATA[c], lw=1.0, alpha=.75, zorder=2,
                   label=G.SHOW[c])
    e = np.logspace(np.log10(d.Re.min()), np.log10(d.Re.max()), 16)
    pub = M.predictions(d, [G.OURS, 'H-S', 'M-W', 'H-W'])
    cd_sr, _, _ = B.pred('SR-3D, equation (1)')
    for n, pred in (('H-S', np.asarray(pub['H-S'][0])),
                    ('M-W', np.asarray(pub['M-W'][0])),
                    ('H-W', np.asarray(pub['H-W'][0])),
                    ('SR-3D', cd_sr)):
        x, y = G.binned(d.Re.values, pred, e)
        ax.plot(x, y, color=COL[n], lw=3.4 if n == 'SR-3D' else 2.8,
                zorder=7 if n == 'SR-3D' else 5,
                ls='-' if n == 'SR-3D' else '--', label=n)
    ax.set(xscale='log', yscale='log', xlabel=r'$Re$', ylabel=r'$C_D$',
           ylim=(0.35, 400), xlim=(1.0, 2.2e4))
    G.frame(ax, minor=False)
    # the only legend of the figure; (a, b) are named by their ticks
    ax.legend(loc='upper right', ncol=2, columnspacing=1.1,
              handlelength=1.6, **G.LEG)
    G.tag(ax, '(c)')
    _save(fig, 'fig05_accuracy')
    return vals, e


def parity_grid(B, rows, qty, name):
    """Parity grid by formulation and dataset (Figs. S2, S3, S5, S6).

    The printed MAPE is the held-out mean over repetitions; R^2 is on
    the points drawn, held-out predictions for SR-3D and the formula's
    own predictions for every published formulation. Returns the
    printed values.
    """
    d = B.d
    cols = [('TRAIL', 'TRAIL'), ('Kobschall', 'K\u00f6bschall'),
            ('Tatsii fibers', 'Tatsii fibers')]
    obs = d.Cd.values if qty == 'drag' else d.v.values
    lims = G.LIM_D if qty == 'drag' else G.LIM_V
    xl, yl = G.XL_D if qty == 'drag' else G.XL_V
    fig, axs = plt.subplots(len(rows), 3, figsize=(16.4, 4.6*len(rows)))
    pub = M.predictions(d, [n for n in rows if n != 'SR-3D'])
    printed = []
    for i, n in enumerate(rows):
        if n == 'SR-3D':
            cd, v, _ = B.pred('SR-3D, equation (1)')
            pred = cd if qty == 'drag' else v
        else:
            pred = np.asarray(pub[n][0 if qty == 'drag' else 1])
        for j, (key, show) in enumerate(cols):
            ax, m = axs[i, j], B.masks[key]
            ax.plot(lims, lims, '-', color='0.25', lw=1.2)
            ax.fill_between(lims, [q*0.7 for q in lims],
                            [q*1.3 for q in lims], color='0.88')
            camp = 'Tatsii' if key.startswith('Tatsii') else key
            ax.scatter(obs[m], pred[m], s=30, c=G.CAMP[camp],
                       marker=G.MK[camp], alpha=.55, lw=0, zorder=3)
            mu = B.mape(LONG[n], m, qty)[0]
            r2 = r2_log(obs[m], pred[m])
            printed.append(dict(formulation=n, dataset=key, qty=qty,
                                mape=mu, r2_log=r2))
            ax.text(0.96, 0.05, f'MAPE {mu:.1f}%\n'
                    r'$R^2_{\log}$ = ' f'{r2:.2f}',
                    transform=ax.transAxes, ha='right', va='bottom',
                    fontsize=19.5, bbox=G.BOX)
            ax.text(0.04, 0.96, f'{n} \u00b7 {show}',
                    transform=ax.transAxes, ha='left', va='top',
                    fontsize=19.5, bbox=G.BOX)
            ax.set(xscale='log', yscale='log', xlim=lims, ylim=lims)
            ax.set_aspect('equal')
            if i == len(rows) - 1:
                ax.set_xlabel(xl)
            if j == 0:
                ax.set_ylabel(yl)
            G.frame(ax, minor=False)
    fig.tight_layout()
    _save(fig, name)
    return pd.DataFrame(printed)


def figS1(B):
    """Fig. S1: which families each repetition held out (a, b) and what
    the search returned per repetition (c)."""
    d = B.d
    fo = B.folds.copy()
    fam = (fo.groupby('family').campaign.first()
           .sort_values(kind='stable').index.tolist())
    reps = sorted(fo.rep.unique())
    A = np.zeros((len(fam), len(reps)))
    for i, f in enumerate(fam):
        for j, r in enumerate(reps):
            A[i, j] = (fo[(fo.family == f) & (fo.rep == r)]
                       .split == 'test').any()
    import matplotlib as mpl
    fig = plt.figure(figsize=(16.4, 15.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0],
                          width_ratios=[2.7, 1.0], hspace=0.17,
                          wspace=0.06)
    a0, a1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    a0.imshow(A, cmap=mpl.colors.ListedColormap(['#EDEDED', '#0072B2']),
              aspect='auto', interpolation='nearest')
    a0.set_xticks(range(len(reps)))
    a0.set_xticklabels(reps, fontsize=18.2)
    a0.set_yticks(range(len(fam)))
    a0.set_yticklabels([G.clean(f) for f in fam], fontsize=18.2)
    for i, f in enumerate(fam):
        a0.get_yticklabels()[i].set_color(
            G.CAMP[fo[fo.family == f].campaign.iloc[0]])
    a0.set_xlabel('repetition')
    a1.barh(range(len(fam)), A.sum(1), color='#0072B2', height=.72)
    a1.set_yticks([])
    a1.invert_yaxis()
    a1.set_ylim(a0.get_ylim())
    a1.set_xlabel('times held out')
    a1.grid(axis='x', color='0.88', lw=0.9)
    a2 = fig.add_subplot(gs[1, :])
    G._reps_into(a2)
    for a_, L in ((a0, '(a)'), (a1, '(b)'), (a2, '(c)')):
        G.tag(a_, L)
    fig.tight_layout()
    _save(fig, 'figS1_design')


def figS4():
    """Fig. S4 is made by p1_fig_family_merged.py; only report whether
    it exists."""
    p = os.path.join(P, 'paper', 'figures' + _TAG, 'figS4_family.pdf')
    print('  figS4_family: ' + ('staged' if os.path.exists(p)
                                else 'run p1_fig_family_merged.py'))


def _save(fig, name):
    # tight box with 0.02 in pad; otherwise the gridspec figures get a
    # wide empty band above the top panels
    os.makedirs(FIG, exist_ok=True)
    f = os.path.join(FIG, name)
    fig.savefig(f + '.png', dpi=200, bbox_inches='tight',
                pad_inches=0.02)
    fig.savefig(f + '.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print(f'  {name}')


if __name__ == '__main__':
    B = basis()
    p = list(p1_law.fn3()[1])
    info = fig3(B, p)
    print(f'  Fig 3b: {info["n_particles_panel_b"]} particles pass the '
          f'training filter ({info["n_runs_filter"]} runs)')
    vals, e_re = fig4(B)
    print('  Fig 4 Re class edges: '
          + ' '.join(f'{v:.3g}' for v in e_re))
    pr = []
    pr.append(parity_grid(B, ['SR-3D', 'H-S', 'M-W', 'H-W'], 'drag',
                          'fig01_baseline_drag_parity'))
    pr.append(parity_grid(B, ['SR-3D', 'H-S', 'M-W', 'H-W'], 'speed',
                          'fig02_baseline_speed_parity'))
    pr.append(parity_grid(B, ['C-C', 'B-B', 'K-P', 'C-G'], 'drag',
                          'figS2_baseline_drag_parity_rest'))
    pr.append(parity_grid(B, ['C-C', 'B-B', 'K-P', 'C-G'], 'speed',
                          'figS3_baseline_speed_parity_rest'))
    t = pd.concat(pr, ignore_index=True)
    figS1(B)
    figS4()
    t.to_csv(os.path.join(REV, 'D7_parity_printed.csv'), index=False)
    print(f'  parity panels printed: {len(t)} -> D7_parity_printed.csv')
