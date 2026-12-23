#!/usr/bin/env python3
"""Part 1 figures, read back from the stored results and evaluated through
p1_models.py, so a figure cannot disagree with the table it illustrates.
Writes results/p1_hs<TAG>/figures/*.png and .pdf; no search, no randomness.

    P1_TAG=<tag> python src/p1_figures.py

  fig01_baseline_drag_parity   Fig. S2, drag parity of the four best
                               published formulations
  fig02_baseline_speed_parity  Fig. S3, the same for fall speed
  fig03_dataset                pooled data and where those laws sit
  fig04_repetitions            held-out error of the 20 draws
  fig05_correction             Fig. 3, what the data ask of the pressure
                               term and the H-S bias the correction removes
  fig06_parity_merged          Fig. 4, held-out accuracy and parity
  fig07/08_family_*            per-family drag and fall speed
  fig09_slender                what the slender-body limit buys
  fig10_headline_comparison    held-out bars alone
  figS1_baseline_parity_rest   parity of the remaining formulations
                               (Figs. S5-S6; also drawn as separate grids)
  figS3_design                 Fig. S1, the 80/20-over-families design
  figS4_structures             candidate forms on identical data
  figS4_constraints            gate, sphere limit, slender term, repetitions
  figS5_sphere_limit           sphere limit and gate, separately

Counts and ranges are not put in legends; they are in
paper_tables/dataset_summary.csv.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(SRC)

# P1_TAG suffixes the result folders, so a convention variant (e.g.
# TRAIL_AP=area_ratio) cannot overwrite the reported run
_TAG = os.environ.get('P1_TAG', '')

sys.path.insert(0, SRC)
OUT = os.path.join(P, 'results', 'p1_hs' + _TAG)
TB = os.path.join(OUT, 'paper_tables')
FIG = os.path.join(OUT, 'figures')

STYLE = {
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Nimbus Roman', 'Liberation Serif'],
    'mathtext.fontset': 'stix',
    # large because the figures are 14-16 in wide and included at
    # \textwidth; these sizes land near body-text size on the page
    'font.size': 24.7, 'axes.labelsize': 27.3,
    'xtick.labelsize': 23.4, 'ytick.labelsize': 23.4, 'legend.fontsize': 23.4,
    'pdf.fonttype': 42, 'axes.linewidth': 1.0,
    'xtick.direction': 'in', 'ytick.direction': 'in'}
matplotlib.rcParams.update(STYLE)
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import drag_correlations as DC
import p1_final as F
import selection as sel
import p1_hs as H
import p1_law
import p1_models as M

OURS = M.NAME
# display name: the data keys stay 'SR-HS', the figures say SR-3D
DISP = {M.NAME: 'SR-3D', M.NAME_FREE: 'SR-3D (freed)'}
def dn(n):
    return DISP.get(n, n)
# Okabe-Ito: separable under all three common colour-vision deficiencies
CAMP = {'TRAIL': '#0072B2', 'Kobschall': '#E69F00', 'Tatsii': '#009E73'}
MK = {'TRAIL': 'o', 'Kobschall': 's', 'Tatsii': '^'}
SHOW = {'Kobschall': 'Köbschall', 'TRAIL': 'TRAIL', 'Tatsii': 'Tatsii'}
CAMPS = ['TRAIL', 'Kobschall', 'Tatsii']
# markers show data, lines show formulations: datasets are greys told
# apart by marker shape, so every colour in CLR means one formulation
DATA = {'TRAIL': '#5F5F5F', 'Kobschall': '#8A8A8A', 'Tatsii': '#B5B5B5'}
# one colour per formulation, in every figure of paper and supplement.
# SR-3D is dark grey, not black, so the hatched bar stays readable; the
# others are saturated enough to stand apart from the grey data at 2 pt.
# H-S blue and H-W orange (Okabe-Ito) and M-W rose (Tol high contrast)
# stay apart under every colour-vision deficiency, and no figure pairs
# red with green
CLR = {OURS: '#333333', M.NAME_FREE: '#CC79A7', 'H-S': '#0072B2',
       'C-C': '#7B3294', 'H-W': '#E69F00', 'M-W': '#BB5566',
       'C-G': '#A0A0A0', 'B-B': '#FF8C00', 'K-P': '#00A2B3',
       'Goral': '#7B3294'}
# C_D and v_t are quantities, not formulations, so their colours stay
# outside CLR
QTY = {'drag': '#6A3D9A', 'speed': '#FF7F00'}
LEG = dict(frameon=True, framealpha=0.96, edgecolor='0.55',
           fancybox=False, borderpad=0.5)
BOX = dict(boxstyle='round', fc='white', alpha=0.92, ec='0.6')
XL_D = (r'measured $C_D$', r'predicted $C_D$')
# units as a solidus (m/s, kg/m^3), as in the tables and text
XL_V = (r'measured $v_t$ (m/s)', r'predicted $v_t$ (m/s)')
# five C-G predictions on TRAIL lie below C_D = 0.1 and are clipped
LIM_D, LIM_V = [0.1, 600], [3e-3, 2]
ORDER = ['H-S', 'M-W', 'H-W', 'C-C']          # best first, by drag


def sv(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    f = os.path.join(FIG, name)
    fig.savefig(f + '.png', dpi=200)
    fig.savefig(f + '.pdf')
    plt.close(fig)
    print(f'  {name}')


# figure widths differ by a factor of four, so a panel letter gets the
# same size on the page only if its point size scales with the width;
# every panel letter goes through panel_fs()
PANEL_PT = 11.0            # on the page, at \textwidth = 6.5 in


def panel_fs(fig, textwidth_in=6.5):
    """Point size that renders PANEL_PT on the page in this figure."""
    return PANEL_PT*fig.get_size_inches()[0]/textwidth_in


def tag(ax, s, loc=None):
    """Bold panel letter above the axes, clear of legends and data.

    `loc` is ignored.
    """
    ax.text(0.0, 1.015, s, transform=ax.transAxes, ha='left',
            va='bottom', fontsize=panel_fs(ax.get_figure()),
            fontweight='bold')


def frame(ax, minor=True):
    """Ticks on all four sides; minor ticks where they help reading."""
    if minor:
        ax.minorticks_on()
    ax.tick_params(which='both', top=True, right=True)
    ax.tick_params(which='major', length=7, width=1.0)
    ax.tick_params(which='minor', length=3.5, width=0.8)


def stats(meas, pred):
    m, p_ = np.asarray(meas, float), np.asarray(pred, float)
    ok = np.isfinite(m) & np.isfinite(p_) & (m > 0) & (p_ > 0)
    e = 100*np.abs(p_[ok]/m[ok] - 1)
    lm, lp = np.log10(m[ok]), np.log10(p_[ok])
    r2 = 1 - np.sum((lm - lp)**2)/np.sum((lm - lm.mean())**2)
    # e is 100|pred/meas - 1| per run, so its mean is the MAPE, eq. (18)
    return (f'MAPE {e.mean():.1f}%\n'
            r'$R^2_{\log}$ = ' f'{r2:.2f}')


def binned(x, y, edges, nmin=8, iqr=False):
    i = np.digitize(x, edges)
    out = [[] for _ in range(4)]
    for k in range(1, len(edges)):
        m = i == k
        if m.sum() >= nmin:
            q = np.percentile(y[m], [25, 50, 75])
            out[0].append(np.median(x[m]))
            out[1].append(q[1]), out[2].append(q[0]), out[3].append(q[2])
    a = [np.array(v) for v in out]
    return (a[0], a[1], a[2], a[3]) if iqr else (a[0], a[1])


def parity_ax(ax, meas, pred, label, lims, color, first=False):
    ax.plot(lims, lims, '-', color='0.25', lw=1.2,
            label='1:1' if first else None)
    ax.fill_between(lims, [v*0.7 for v in lims], [v*1.3 for v in lims],
                    color='0.88', label=r'$\pm$30%' if first else None)
    ax.scatter(meas, pred, s=30, alpha=.6, lw=0, color=color, zorder=3)
    ax.text(0.96, 0.05, stats(meas, pred), transform=ax.transAxes,
            ha='right', va='bottom', fontsize=22.1, bbox=BOX)
    ax.text(0.04, 0.95, label, transform=ax.transAxes, ha='left',
            va='top', fontsize=23.4, bbox=BOX)
    ax.set(xscale='log', yscale='log', xlim=lims, ylim=lims)
    ax.set_aspect('equal')
    frame(ax, minor=False)


def grid(d, models, qty, name):
    pr = M.predictions(d, models)
    lims, (xl, yl) = ((LIM_D, XL_D) if qty == 'drag' else (LIM_V, XL_V))
    fig, ax = plt.subplots(len(models), 3,
                           figsize=(14.4, 4.7*len(models)))
    ax = np.atleast_2d(ax)
    for i, n in enumerate(models):
        cd, v = pr[n]
        p_ = cd if qty == 'drag' else v
        der = ' (der.)' if ((qty == 'speed' and n in M.DERIVED_SPEED)
                            or (qty == 'drag' and n == 'H-W')) else ''
        for j, c in enumerate(CAMPS):
            m = (d.campaign == c).values
            meas = (d.Cd.values if qty == 'drag' else d.v.values)[m]
            parity_ax(ax[i, j], meas, np.asarray(p_)[m],
                      f'{n}{der} · {SHOW[c]}', lims, CAMP[c],
                      first=(i == 0 and j == 0))
    for a in ax[-1, :]:
        a.set_xlabel(xl)
    for a in ax[:, 0]:
        a.set_ylabel(yl)
    ax[0, 0].legend(loc='upper left', bbox_to_anchor=(0.03, 0.86),
                    **LEG)
    sv(fig, name)


def grid_both(d, models, name):
    """Drag and fall-speed parity in one float: one row per formulation,
    the three datasets in drag, then the same three in fall speed."""
    pr = M.predictions(d, models)
    fig, ax = plt.subplots(len(models), 6,
                           figsize=(28.0, 4.7*len(models)))
    ax = np.atleast_2d(ax)
    for i, n in enumerate(models):
        cd, v = pr[n]
        for q, (qty, p_) in enumerate((('drag', cd), ('speed', v))):
            lims, (xl, yl) = ((LIM_D, XL_D) if qty == 'drag'
                              else (LIM_V, XL_V))
            der = ' (der.)' if ((qty == 'speed'
                                 and n in M.DERIVED_SPEED)
                                or (qty == 'drag' and n == 'H-W')) else ''
            for j, c in enumerate(CAMPS):
                k = q*3 + j
                m = (d.campaign == c).values
                meas = (d.Cd.values if qty == 'drag'
                        else d.v.values)[m]
                parity_ax(ax[i, k], meas, np.asarray(p_)[m],
                          f'{n}{der} \u00b7 {SHOW[c]}', lims, CAMP[c],
                          first=(i == 0 and k == 0))
                if i == len(models) - 1:
                    ax[i, k].set_xlabel(xl)
                if j == 0:
                    ax[i, k].set_ylabel(yl)
    ax[0, 0].legend(loc='upper left', bbox_to_anchor=(0.03, 0.86),
                    **LEG)
    sv(fig, name)


def fig03(d):
    fig, ax = plt.subplots(figsize=(12.7, 10.4))
    for c in CAMPS:
        s = d[d.campaign == c]
        ax.scatter(s.Re, s.Cd, s=95, marker=MK[c], facecolors='none',
                   edgecolors=DATA[c], lw=1.0, alpha=.75, zorder=2,
                   label=SHOW[c])
    e = np.logspace(np.log10(d.Re.min()), np.log10(d.Re.max()), 16)
    pr = M.predictions(d, [OURS, 'H-S', 'M-W', 'C-C'])
    for n in ['H-S', 'M-W', 'C-C', OURS]:
        x, y = binned(d.Re.values, np.asarray(pr[n][0]), e)
        # SR-3D solid, thicker and on top of the dashed baselines
        ax.plot(x, y, color=CLR[n], lw=3.4 if n == OURS else 2.8,
                zorder=7 if n == OURS else 5,
                ls='-' if n == OURS else '--', label=dn(n))
    R = np.logspace(np.log10(d.Re.min()), np.log10(d.Re.max()), 200)
    ax.plot(R, DC.cd_sphere_clift_gauvin(R), color=CLR['C-G'], lw=3.4,
            ls=':', zorder=6, label='C-G')
    ax.set(xscale='log', yscale='log', xlabel=r'$Re$', ylabel=r'$C_D$',
           ylim=(0.35, 400), xlim=(1.0, 2.2e4))
    frame(ax, minor=False)
    # inside the axes: the upper right of the C_D-Re plane carries no
    # data, and a legend below the frame crowded the x label
    ax.legend(loc='upper right', ncol=2, columnspacing=1.1,
              handlelength=1.6, **LEG)
    sv(fig, 'fig03_dataset')


def fig04():
    fig, ax = plt.subplots(figsize=(11.6, 6.0))
    _reps_into(ax)
    sv(fig, 'fig04_repetitions')


def _reps_into(ax):
    """Held-out error of each repetition that selected an expression."""
    t = pd.read_csv(os.path.join(TB, 'repetitions.csv'))
    x = np.arange(len(t))
    ax.bar(x - .2, t.drag, .4, color=QTY['drag'], zorder=3,
           label=r'$C_D$' f'   {t.drag.mean():.1f} ' r'$\pm$'
                 f' {t.drag.std():.1f} %')
    ax.bar(x + .2, t.speed, .4, color=QTY['speed'], zorder=3,
           label=r'$v_t$' f'   {t.speed.mean():.1f} ' r'$\pm$'
                 f' {t.speed.std():.1f} %')
    ax.axhline(t.drag.mean(), color=QTY['drag'], lw=1.4, ls='--',
               zorder=2)
    ax.axhline(t.speed.mean(), color=QTY['speed'], lw=1.4, ls='--',
               zorder=2)
    ax.set(xticks=x, xlabel='repetition', ylabel=r'$\mathrm{MAPE}$ (%)',
           ylim=(0, 30), yticks=np.arange(0, 31, 5))
    ax.set_yticks(np.arange(0, 30, 1), minor=True)
    ax.set_xticklabels(t.rep, fontsize=19.5)
    ax.grid(axis='y', which='major', color='0.85', lw=0.8, zorder=0)
    ax.tick_params(which='both', top=True, right=True)
    ax.tick_params(which='major', length=7)
    ax.tick_params(which='minor', length=3.5)
    # inside the axes: the bars stay well below the 30 % top
    ax.legend(loc='upper center', ncol=2, fontsize=19.5, **LEG)


def empirical_ratio(d, p):
    """C_N/C_N^HS implied by each measurement.

    NaN where the pressure term is under 15% of the drag, since the data
    say nothing about it there."""
    cs, ct, NG = F.coeffs(d, p)
    _, _, newt, _, _ = H.parts(d)
    base = cs/d.Re.values + ct/np.sqrt(d.Re.values)
    res = d.Cd.values - base
    ok = (res > 0) & (NG/(base + NG) > 0.15)
    r = np.full(len(d), np.nan)
    with np.errstate(all='ignore'):
        r[ok] = res[ok]/newt[ok]
    return r


def fig05(d, p):
    q = (pd.DataFrame(dict(group=d.group.values, CSF=d.CSF.values,
                           campaign=d.campaign.values,
                           r=empirical_ratio(d, p)))
         .dropna().groupby('group')
         .agg(campaign=('campaign', 'first'), CSF=('CSF', 'first'),
              r=('r', 'median')).reset_index())
    x = np.linspace(0.02, 1.0, 300)
    fig, ax = plt.subplots(1, 2, figsize=(14.4, 6.2))

    for c in CAMPS:
        s = q[q.campaign == c]
        ax[0].scatter(s.CSF, s.r, s=95, c=DATA[c], marker=MK[c],
                      alpha=.60, lw=0, label=SHOW[c])
    bx, by = binned(q.CSF.values, q.r.values, np.linspace(0, 1, 9),
                    nmin=6)
    # white edge separates the binned medians from the SR-3D curve
    ax[0].plot(bx, by, color='0.15', lw=2.2, marker='D', ms=10,
               ls='none', markeredgecolor='white', markeredgewidth=1.1,
               label='median of the data')
    ax[0].plot(x, 10.0**p1_law.eval_params(p, {'CSF': x}), color=CLR[OURS],
               lw=3.2, label=dn(OURS))
    ax[0].axhline(1, color='0.35', lw=1.6, ls=':', label='H-S')
    ax[0].set(xlabel='CSF',
              ylabel='$C_N\\,/\\,C_N^{\\,\\mathrm{H‐S}}$',
              ylim=(0.3, 3.15), xlim=(0, 1.04))
    frame(ax[0])
    # two columns, or the box reaches the Köbschall points at CSF ~ 0.5
    ax[0].legend(loc='upper right', fontsize=18.2, ncol=2,
                 columnspacing=1.1, handlelength=1.5, **LEG)
    tag(ax[0], '(a)')

    pr = M.predictions(d, [OURS, 'H-S'])
    e = np.linspace(0, 1.0, 11)
    for n in ['H-S', OURS]:
        r = np.asarray(pr[n][0])/d.Cd.values
        bx, md, lo, hi = binned(d.CSF.values, r, e, nmin=12, iqr=True)
        ax[1].fill_between(bx, lo, hi, color=CLR[n], alpha=.18, lw=0)
        ax[1].plot(bx, md, color=CLR[n], lw=3.2, marker='o', ms=10,
                   label=dn(n))
    ax[1].axhline(1, color='0.25', lw=1.6)
    ax[1].set(xlabel='CSF',
              # hat marks a predicted value, as in the paper
              ylabel=r'$\hat{C}_{D,i}\,/\,C_{D,i}$',
              ylim=(0.45, 1.62), xlim=(0, 1.04))
    frame(ax[1])
    ax[1].legend(loc='lower right', **LEG)
    tag(ax[1], '(b)')
    sv(fig, 'fig05_correction')


def fig06(d, p, fin):
    fig, ax = plt.subplots(1, 2, figsize=(14.4, 7.0))
    _parity_into(ax, d, p, fin)
    sv(fig, 'fig06_parity')


def _parity_into(ax, d, p, fin, letters=('(a)', '(b)')):
    """Parity panels of the accuracy figure, drawn into given axes.

    In-sample: the constants are fitted on all families and the MAPE and
    R^2 are over all runs. The held-out error is in panels (a, b) and
    Table 2, not here. `fin` is unused.
    """
    cd, v = F.drag(d, p), F.speed(d, p)
    for a, (meas, pred, lims, (xl, yl)) in zip(ax, [
            (d.Cd.values, cd, LIM_D, XL_D),
            (d.v.values, v, LIM_V, XL_V)]):
        a.plot(lims, lims, '-', color='0.25', lw=1.2, label='1:1')
        a.fill_between(lims, [q*0.7 for q in lims],
                       [q*1.3 for q in lims], color='0.88',
                       label=r'$\pm$30%')
        for c in CAMPS:
            m = (d.campaign == c).values
            a.scatter(meas[m], pred[m], s=30, c=CAMP[c], marker=MK[c],
                      alpha=.55, lw=0, zorder=3, label=SHOW[c])
        a.text(0.96, 0.05, stats(meas, pred), transform=a.transAxes,
               ha='right', va='bottom', fontsize=22.1, bbox=BOX)
        a.set(xscale='log', yscale='log', xlim=lims, ylim=lims,
              xlabel=xl, ylabel=yl)
        a.set_aspect('equal')
        frame(a, minor=False)
    # smaller and see-through, or the box covers the +30 % band edge
    ax[0].legend(loc='upper left', fontsize=18.2,
                 **{**LEG, 'framealpha': 0.80})
    tag(ax[0], letters[0], 'upper right')
    tag(ax[1], letters[1], 'upper right')


def clean(f):
    return (str(f).split(':', 1)[1].replace('mct_snowflake_', 'mct_')
            .replace('_closed', '').replace('phasefield_', 'pf_')
            .replace('_final', ''))


def family_fig(qty, name, xmax, thr):
    t = pd.read_csv(os.path.join(TB, 'per_family.csv'))
    models = [OURS] + ORDER
    col = {n: f'{n} {qty}' for n in models}
    bands, ypos, y = [], {}, 0.0
    for c in CAMPS:
        s = t[t.campaign == c].sort_values(col[OURS])
        y0 = y
        for f in s.family:
            ypos[f] = y
            y += 1.0
        bands.append((SHOW[c], y0 - 0.5, y - 0.5))
        y += 1.0
    H_ = 0.17
    fig, ax = plt.subplots(figsize=(11.0, 0.42*y + 2.6))
    for k, (c, lo, hi) in enumerate(bands):
        if k % 2:
            ax.axhspan(lo, hi, color='0.94', zorder=0)
        ax.text(xmax*1.015, (lo + hi)/2, c, rotation=270, va='center',
                ha='left', fontsize=23.4, color='0.35', clip_on=False)
    for k, n in enumerate(models):
        off = (2.0 - k)*H_
        vals = {f: t.loc[t.family == f, col[n]].iloc[0] for f in ypos}
        ax.barh([ypos[f] + off for f in vals],
                [min(vals[f], xmax) for f in vals], H_,
                color=CLR[n], label=dn(n), zorder=2)
        for f, val in vals.items():      # off scale, never silently cut
            if val > xmax:
                ax.annotate('', xy=(xmax*1.003, ypos[f] + off),
                            xytext=(xmax*0.955, ypos[f] + off),
                            arrowprops=dict(arrowstyle='-|>', lw=1.3,
                                            color=CLR[n]),
                            annotation_clip=False)
    ax.axvline(thr, color='0.35', ls='--', lw=1.3, zorder=1)
    ax.set_xlabel(r'$\mathrm{MAPE}(C_D)$ (%)' if qty == 'drag'
                  else r'$\mathrm{MAPE}(v_t)$ (%)')
    ax.set(xlim=(0, xmax), ylim=(-1.2, y - 0.5))
    ax.set_yticks([ypos[f] for f in ypos])
    ax.set_yticklabels([clean(f) for f in ypos], fontsize=22.1)
    ax.tick_params(axis='x', which='both', top=True)
    ax.invert_yaxis()
    ax.legend(ncol=5, loc='lower center', bbox_to_anchor=(0.5, 1.004),
              columnspacing=1.0, handlelength=1.3, fontsize=23.4, **LEG)
    sv(fig, name)


def fig09(d, p):
    """What the slender-body limit buys, on the gated particles; which
    particles the gate selects is in figS5."""
    fig, ax = plt.subplots(figsize=(9.4, 6.4))
    _slender_into(ax, d, p)
    sv(fig, 'fig09_slender')


def _slender_into(ax, d, p):
    """What the slender-body limit buys, on the gated particles."""
    cs_hs, ct, newt, w, sl = H.parts(d)
    g_ = p1_law.eval_params(p, d)
    NG = newt*10.0**np.clip(g_, -3, 3)

    def err(k, m):
        cs = (1 - k*w)*cs_hs + k*w*sl
        cd = cs/d.Re.values + ct/np.sqrt(d.Re.values) + NG
        return H.mape(cd[m], d.Cd.values[m])
    gated = w > 0.5
    fams = sorted(d.family[gated].unique())
    labs = [clean(f) for f in fams] + ['all gated']
    masks = [((d.family == f).values & gated) for f in fams] + [gated]
    x = np.arange(len(labs))
    # coloured as formulations: the H-S viscous term against the blend
    # with the slender-body limit of eq. (11) that SR-3D uses
    ax.bar(x - .21, [err(0.0, m) for m in masks], .42,
           color=CLR['H-S'], zorder=3,
           label=r'H-S viscous term, $\kappa=0$')
    ax.bar(x + .21, [err(1.0, m) for m in masks], .42,
           color=CLR[OURS], zorder=3,
           label=r'SR-3D, slender-body limit, $\kappa=1$')
    ax.set(xticks=x, ylabel=r'$C_D$ MAPE (%)', ylim=(0, 52),
           xlabel='slender families  ($p>10$, gate $w>0.5$)')
    ax.set_xticklabels(labs, fontsize=22.1)
    ax.grid(axis='y', color='0.85', lw=0.8, zorder=0)
    ax.tick_params(which='both', top=True, right=True)
    ax.legend(loc='upper left', fontsize=20.8, **LEG)


def figS3(d):
    fo = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG, 'folds.csv'))
    fam = (fo.groupby('family').campaign.first()
           .sort_values(kind='stable').index.tolist())
    reps = sorted(fo.rep.unique())
    A = np.zeros((len(fam), len(reps)))
    for i, f in enumerate(fam):
        for j, r in enumerate(reps):
            A[i, j] = (fo[(fo.family == f)
                          & (fo.rep == r)].split == 'test').any()
    fig, ax = plt.subplots(1, 2, figsize=(14.0, 10.0),
                           gridspec_kw=dict(width_ratios=[2.7, 1]))
    ax[0].imshow(A, cmap=matplotlib.colors.ListedColormap(
        ['#EDEDED', '#0072B2']), aspect='auto', interpolation='nearest')
    ax[0].set_xticks(range(len(reps)))
    ax[0].set_xticklabels(reps, fontsize=18.2)
    ax[0].set_yticks(range(len(fam)))
    ax[0].set_yticklabels([clean(f) for f in fam], fontsize=18.2)
    for i, f in enumerate(fam):
        ax[0].get_yticklabels()[i].set_color(
            CAMP[fo[fo.family == f].campaign.iloc[0]])
    # repetitions that selected nothing are named in the caption, not
    # marked on the grid
    ax[0].set_xlabel('repetition')
    tag(ax[0], '(a)')
    n = A.sum(1)
    ax[1].barh(range(len(fam)), n, color='#0072B2', height=.72)
    ax[1].set_yticks([])
    ax[1].invert_yaxis()
    ax[1].set_ylim(ax[0].get_ylim())
    # narrow panel: the "of 20" is left to the caption
    ax[1].set_xlabel('times held out')
    tag(ax[1], '(b)', 'upper right')
    sv(fig, 'figS3_design')


def figS4():
    s = pd.read_csv(os.path.join(OUT, 'structures.csv'))
    pr = pd.read_csv(os.path.join(TB, 'paired_structures.csv'))
    order = pr.structure.tolist()
    lab = [n.split('  ')[0] for n in order]
    fig, ax = plt.subplots(1, 2, figsize=(14.4, 6.0))
    for i, n in enumerate(order):
        v = s[s.structure == n].drag.values
        ax[0].scatter(v, np.full(len(v), i)
                      + np.linspace(-.16, .16, len(v)), s=22,
                      c='#7F7F7F', lw=0, alpha=.7)
        ax[0].scatter([v.mean()], [i], s=130, marker='|',
                      c=CLR[OURS], lw=2.8, zorder=3)
    ax[0].set_yticks(range(len(order)))
    ax[0].set_yticklabels(lab, fontsize=20.8)
    for i, n in enumerate(order):
        if 'rep all' in n:
            ax[0].get_yticklabels()[i].set_color(CLR[OURS])
            ax[0].get_yticklabels()[i].set_fontweight('bold')
    ax[0].invert_yaxis()
    ax[0].set_xlabel(r'$\mathrm{MAPE}(C_D)$ (%)')
    frame(ax[0], minor=False)
    tag(ax[0], '(a)', 'upper right')

    ref = s[s.structure == order[0]].set_index('rep').drag
    for i, n in enumerate(order):
        dd = (s[s.structure == n].set_index('rep').drag - ref).values
        ax[1].scatter(dd, np.full(len(dd), i)
                      + np.linspace(-.16, .16, len(dd)), s=22,
                      c='#7F7F7F', lw=0, alpha=.7)
        ax[1].errorbar([dd.mean()], [i], xerr=[dd.std()], fmt='o',
                       ms=8, lw=2.4, capsize=3, zorder=3,
                       color=CLR[OURS] if 'rep all' in n else '#444444')
    for i, r in pr.iterrows():
        ax[1].annotate(f'{int(r.worse_in_reps)}/20', (1.0, i),
                       xycoords=('axes fraction', 'data'),
                       xytext=(-8, 0), textcoords='offset points',
                       ha='right', va='center', fontsize=20.8,
                       color='0.35')
    ax[1].axvline(0, color='0.3', lw=1.4)
    ax[1].set_yticks(range(len(order)))
    ax[1].set_yticklabels([])
    ax[1].invert_yaxis()
    ax[1].set_xlabel('paired difference vs best (pp)')
    frame(ax[1], minor=False)
    tag(ax[1], '(b)', 'upper right')
    sv(fig, 'figS4_structures')


def figS5(d, p):
    """(a) the sphere limit; (b) which particles the gate selects."""
    fig, ax = plt.subplots(1, 2, figsize=(15.0, 6.5),
                           gridspec_kw=dict(width_ratios=[1, 1.25]))
    _sphere_into(ax[0], d, p)
    tag(ax[0], '(a)', 'upper right')
    _gate_into(fig, ax[1], d)
    tag(ax[1], '(b)', 'upper right')
    sv(fig, 'figS5_sphere_limit')


def _sphere_into(ax0, d, p):
    """Eq. (1) at sphere descriptors against the Clift-Gauvin curve."""
    R = np.logspace(-1, 4, 200)
    sp = sel.sphere_row(d[d.family.str.endswith(':sphere')])
    got = np.array([float(F.drag(sp, p, Re=np.array([r]))[0])
                    for r in R])
    ax0.plot(R, DC.cd_sphere_clift_gauvin(R), color=CLR['C-G'], lw=3.2,
               label='Clift & Gauvin (1971)')
    ax0.plot(R, got, color=CLR[OURS], lw=2.4, ls='--', label=dn(OURS))
    ax0.plot(R, 24/R, color='#D55E00', lw=1.6, ls=':',
               label=r'Stokes  $24/Re$')
    ax0.set(xscale='log', yscale='log', xlabel=r'$Re$',
              ylabel=r'$C_D$', ylim=(1e-1, 3e2))
    frame(ax0, minor=False)
    ax0.legend(loc='lower left', fontsize=22.1, **LEG)

def _gate_into(fig, ax1, d):
    """Which particles the slender-body gate acts on."""
    cs_hs, ct, newt, w, sl = H.parts(d)
    q = d.groupby('group').first().reset_index()
    gi = d.groupby('group').indices
    ar = 1.0/np.clip(q.flatness.values*q.elongation.values, 1e-4, None)
    rat = np.array([np.median(((1 - w)*cs_hs + w*sl)[gi[g]]/cs_hs[gi[g]])
                    for g in q.group])
    ww = np.array([np.median(w[gi[g]]) for g in q.group])
    sc = ax1.scatter(ar, rat, c=ww, s=70, cmap='viridis', vmin=0,
                       vmax=1, lw=0, zorder=3)
    cb = fig.colorbar(sc, ax=ax1)
    # symbols only: w is eq. (13), p is in Table S2
    cb.set_label(r'$w$')
    ax1.axhline(1, color='0.25', lw=1.8, ls=':',
                  label='$C_S=C_S^{\\,\\mathrm{H‐S}}$')
    ax1.axvline(10, color='0.6', lw=1.4, ls='--', label=r'$p=10$')
    ax1.set(xscale='log', ylim=(0.8, 2.55), xlim=(0.9, 140),
              xlabel=r'$p = L/S$',
              ylabel='$C_S\\,/\\,C_S^{\\,\\mathrm{H‐S}}$')
    ax1.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(
        [1, 2, 5, 10, 20, 50, 100]))
    ax1.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax1.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(
        base=10.0, subs=np.arange(2, 10)*0.1, numticks=20))
    ax1.tick_params(which='both', top=True, right=True)
    ax1.tick_params(which='major', length=7)
    ax1.tick_params(which='minor', length=3.5)
    ax1.legend(loc='upper left', fontsize=20.8, **LEG)


def fig06_merged(d, p, fin):
    """Fig. 4, the accuracy of SR-3D.

    (a, b) held-out means and spread over the family sets, the quantity
    the paper claims; (c, d) in-sample parity over all runs, since the
    two constants are fitted on all families. The held-out row leads so
    the two are not read as one measurement.
    """
    t, lbl, x = _headline_table()
    fig, axs = plt.subplots(2, 2, figsize=(15.4, 13.4))
    _headline_into(axs[0], t, lbl, x, letters=('(a)', '(b)'))
    _parity_into(axs[1], d, p, fin, letters=('(c)', '(d)'))
    fig.tight_layout()
    # the legend belongs to (a, b) and sits in the band between the rows;
    # hspace leaves it clear of the (c), (d) letters
    fig.subplots_adjust(bottom=0.085, hspace=0.56)
    y0 = min(axs[0, 0].get_position().y0, axs[0, 1].get_position().y0)
    fig.legend(handles=_headline_legend(), loc='upper center',
               bbox_to_anchor=(0.5, y0 - 0.060), ncol=2, fontsize=20.8,
               **LEG)
    os.makedirs(FIG, exist_ok=True)
    f = os.path.join(FIG, 'fig06_parity_merged')
    fig.savefig(f + '.png', dpi=200)
    fig.savefig(f + '.pdf')
    plt.close(fig)
    print('  fig06_parity_merged')


def figS4_merged(d, p):
    """What the physical conditions of Section 2.4 cost and deliver, in
    one float: gate, sphere limit, slender-body term, repetitions."""
    # panels in the order the text cites them (Sections 2.3, 3.1.1, 3.1.2)
    fig, axs = plt.subplots(2, 2, figsize=(16.4, 13.0))
    _gate_into(fig, axs[0, 0], d)
    _sphere_into(axs[0, 1], d, p)
    _slender_into(axs[1, 0], d, p)
    _reps_into(axs[1, 1])
    for a, L in zip(axs.ravel(), ('(a)', '(b)', '(c)', '(d)')):
        tag(a, L)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    f = os.path.join(FIG, 'figS4_constraints')
    fig.savefig(f + '.png', dpi=200)
    fig.savefig(f + '.pdf')
    plt.close(fig)
    print('  figS4_constraints')


def _headline_table():
    """The table fig10 plots, without drawing anything."""
    return fig10(_table_only=True)


def fig10(_table_only=False):
    """Mean held-out C_D and v_t error of SR-3D and the published laws on
    the same 20 held-out family sets (Table 2), read from the stored
    tables. Returns the table, tick labels and positions.

    M-W is hatched: it was derived from the TRAIL campaign
    (doi:10.1002/qj.3936), 869 of the 1186 runs, so its bar is largely
    in-sample. SR-3D appears twice: first the cross-validation of the
    search procedure (20 folds, 20 expressions), then the reported
    formula with its two constants refit inside each training half.
    """
    ref = pd.read_csv(os.path.join(OUT, 'paper_tables',
                                   'reference_scores.csv'))
    short = {'Holzer & Sommerfeld (2008)': 'H-S',
             'Heymsfield & Westbrook (2010)': 'H-W',
             'Condo-Colcha et al. (2026)': 'C-C',
             'McCorquodale & Westbrook (2021)': 'M-W'}
    ref['tag'] = ref.model.map(short)
    ref = ref.dropna(subset=['tag'])
    cv = pd.read_csv(os.path.join(OUT, 'cv_summary.csv'))
    cv = cv[cv.subset == 'held-out families']

    # the reported form, constants refit inside each training half and
    # scored on the same 20 held-out sets
    # unrounded per-repetition scores: the summary table is rounded to
    # 2 dp, which can flip the last digit printed at 1 dp
    _sr = pd.read_csv(os.path.join(OUT, 'structures.csv'))
    _sr = _sr[_sr.structure.str.contains('rep all')]
    f_ = pd.Series(dict(drag=_sr.drag.mean(), drag_sd=_sr.drag.std(),
                        speed=_sr.speed.mean(), speed_sd=_sr.speed.std()))
    rows = [dict(tag='SR-HS', note='procedure',
                 drag=cv.drag.mean(), drag_sd=cv.drag.std(),
                 speed=cv.speed.mean(), speed_sd=cv.speed.std()),
            dict(tag='SR-HS', note='formula',
                 drag=float(f_.drag), drag_sd=float(f_.drag_sd),
                 speed=float(f_.speed), speed_sd=float(f_.speed_sd))]
    for _, r in ref.iterrows():
        rows.append(dict(tag=r.tag, note='', drag=r.drag,
                         drag_sd=r.drag_sd, speed=r.speed,
                         speed_sd=r.speed_sd))
    t = pd.DataFrame(rows)
    # ours first, then the literature ordered by drag error
    lit = t[t.tag != 'SR-HS'].sort_values('drag')
    t = pd.concat([t[t.tag == 'SR-HS'], lit], ignore_index=True)

    # the legend names the two SR-3D estimators; dn() maps the data key
    # SR-HS to the display name SR-3D
    lbl = [dn(x) for x in t.tag]
    x = np.arange(len(t))
    if _table_only:
        return t, lbl, x
    fig, axs = plt.subplots(1, 2, figsize=(15.0, 6.4))
    _headline_into(axs, t, lbl, x)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.20)
    fig.legend(handles=_headline_legend(), loc='lower center', ncol=4,
               bbox_to_anchor=(0.5, 0.012), fontsize=19.5, **LEG)
    os.makedirs(FIG, exist_ok=True)
    f = os.path.join(FIG, 'fig10_headline_comparison')
    fig.savefig(f + '.png', dpi=200)
    fig.savefig(f + '.pdf')
    plt.close(fig)
    print('  fig10_headline_comparison')
    return t, lbl, x


def _headline_legend():
    return [Patch(facecolor=CLR['SR-HS'], edgecolor='0.25',
                  label='SR-3D (search procedure)'),
            Patch(facecolor=CLR['SR-HS'], edgecolor='0.25', hatch='..',
                  label='SR-3D (reported formula)'),
            Patch(facecolor='0.6', edgecolor='0.25', label='literature'),
            Patch(facecolor='0.85', edgecolor='0.25', hatch='//',
                  label='TRAIL-derived: in-sample, not a baseline')]


def _headline_into(axs, t, lbl, x, letters=('(c)', '(d)')):
    """Held-out bars of the accuracy figure, drawn into given axes."""
    for ax, key, ttl in ((axs[0], 'drag', r'$\mathrm{MAPE}(C_D)$ (%)'),
                         (axs[1], 'speed', r'$\mathrm{MAPE}(v_t)$ (%)')):
        for i, (_, r) in enumerate(t.iterrows()):
            ours = r.tag == 'SR-HS'
            # second SR-3D bar dot-hatched, not faded: faded it looks
            # like another formulation
            ax.bar(i, r[key], 0.66,
                   color=CLR.get(r.tag, '0.6'),
                   hatch=('//' if r.tag == 'M-W' else
                          ('..' if ours and r.note == 'formula' else None)),
                   edgecolor='0.25', linewidth=1.0, zorder=3)
            ax.errorbar(i, r[key], yerr=r[f'{key}_sd'], fmt='none',
                        ecolor='0.25', elinewidth=1.2, capsize=4, zorder=4)
            ax.text(i, r[key] + r[f'{key}_sd'] + 0.9, f'{r[key]:.1f}',
                    ha='center', va='bottom', fontsize=20.8, zorder=5)
        ax.set_xticks(x)
        ax.set_xticklabels(lbl, fontsize=19.5)
        ax.set_ylabel(ttl)
        ax.set_ylim(0, max(t[key] + t[f'{key}_sd'])*1.16)
        ax.grid(axis='y', color='0.9', zorder=0)
        ax.set_axisbelow(True)
    tag(axs[0], letters[0])
    tag(axs[1], letters[1])
    return axs


def main():
    fin = json.load(open(os.path.join(OUT, 'final.json')))
    p = [fin['a'], fin['b']]
    d = H.load()
    print(f'Part 1 (v2) figures -> {FIG}')
    grid(d, ORDER, 'drag', 'fig01_baseline_drag_parity')
    grid(d, ORDER, 'speed', 'fig02_baseline_speed_parity')
    fig03(d)
    fig04()
    fig05(d, p)
    fig06(d, p, fin)
    fig06_merged(d, p, fin)        # Fig. 4
    family_fig('drag', 'fig07_family_drag', 40.0, 20.0)
    family_fig('speed', 'fig08_family_speed', 30.0, 15.0)
    fig09(d, p)
    fig10()
    grid(d, M.EXTRA, 'drag', 'figS1_baseline_drag_parity_rest')
    grid(d, M.EXTRA, 'speed', 'figS2_baseline_speed_parity_rest')
    # the supplement uses the combined float; separate grids kept
    grid_both(d, M.EXTRA, 'figS1_baseline_parity_rest')
    figS3(d)
    figS4()
    figS5(d, p)
    figS4_merged(d, p)


if __name__ == '__main__':
    main()
