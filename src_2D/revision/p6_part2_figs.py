#!/usr/bin/env python3
"""Part 2 figures: Fig. 7 (laboratory: cost of the silhouettes per family
against psi, and the formulation comparison) and Fig. 8 (field:
effective density and the mass-size exponent against published values).
Also writes the field mass ratios of Table S11.

    python src_2D/revision/p6_part2_figs.py

Writes paper/figures<TAG>/fig07_part2_lab.pdf (Fig. 7) and
fig08_field.pdf (Fig. 8), and in results/revision_2026-10-27<TAG>/
D3_family_cost_psi.csv, D9*_field_mass_ratio_*.csv and
D10_field_exponents.csv.
"""
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
sys.path.insert(0, HERE)
import matplotlib
matplotlib.use('Agg')
# font sizes as in Fig. 4 (p1_figures.STYLE)
matplotlib.rcParams.update({'font.family': 'serif',
                            'font.serif': ['Times New Roman', 'Nimbus Roman',
                                           'Liberation Serif'],
                            'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
                            'font.size': 24.7, 'axes.labelsize': 27.3,
                            'xtick.labelsize': 23.4,
                            'ytick.labelsize': 23.4})
import matplotlib.pyplot as plt                          # noqa: E402
import p3_mascdb as MD                                   # noqa: E402
import p1_hs as H                                        # noqa: E402
import p1_law                                            # noqa: E402
import p1_structures as ST                               # noqa: E402
from p2_deploy_compare import drag                       # noqa: E402
from p2_lab import load, preds, SR2D                     # noqa: E402
import p1_figures as PF                                  # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
FIG = os.path.join(P, 'paper', 'figures' + _TAG)
RHO_ICE = 916.7
LAWS = ['SR-2D', 'scaffold', 'H-W']
NM = {'SR-2D': 'SR-2D', 'scaffold': 'H-S', 'H-W': 'H-W'}
# formulation colours from p1_figures.CLR, as in Part 1
COL = {'SR-2D': PF.CLR[PF.OURS], 'scaffold': PF.CLR['H-S'],
       'H-W': PF.CLR['H-W']}
# the project palette (p1_figures.CAMP), not matplotlib's
DCOL = {'TRAIL': '#0072B2', 'Kobschall': '#E69F00',
        'Tatsii': '#009E73'}
# families labelled in Fig. 7a
LABEL_ME = ['Ag', 'CR', 'MR', 'CC', 'CCP_a', 'R', 'D1', 'CD', 'HC',
            'Wang_S', 'Wang_BBP', 'Agg3-5', 'Agg6-10', 'Agg15-30',
            'cyl', 'semi', 'quarter']
# candidate offsets in points, tried in this order
CANDS = [(0, 15), (0, -17), (24, 4), (-24, 4), (24, -8), (-24, -8),
         (0, 29), (0, -31), (40, 12), (-40, 12), (40, -14), (-40, -14),
         (56, 2), (-56, 2), (0, 44), (0, -46), (40, 30), (-40, 30),
         (40, -34), (-40, -34), (68, 14), (-68, 14), (68, -18),
         (-68, -18), (0, 60), (0, -62), (62, 44), (-62, 44),
         (62, -48), (-62, -48), (88, 4), (-88, 4), (0, 78), (0, -80)]
# far placements, tried last: six families overlap around psi = 1.4-1.7
# and the only free room is outside the cluster, reached by a leader
CANDS += [(105, 0), (91, 52), (53, 91), (0, 105), (-52, 91), (-91, 52), (-105, 0), (-91, -53), (-53, -91), (0, -105), (53, -91), (91, -53), (140, 0), (121, 70), (70, 121), (0, 140), (-70, 121), (-121, 70), (-140, 0), (-121, -70), (-70, -121), (0, -140), (70, -121), (121, -70), (180, 0), (156, 90), (90, 156), (0, 180), (-90, 156), (-156, 90), (-180, 0), (-156, -90), (-90, -156), (0, -180), (90, -156), (156, -90)]


def place_labels(fig, ax, pts, names, sizes, fontsize=19,
                 obstacles=None):
    """Label each point at the first offset in CANDS whose text box
    clears the labels already placed, every marker disc (the largest are
    15 px across) and the axes edge. A label with no clear spot is left
    out.

    Returns [(name, (dx, dy) or None if left out)].
    """
    rend = fig.canvas.get_renderer()
    px = fig.dpi/72.0
    # obstacles are all markers of the panel, labelled or not
    src = obstacles if obstacles is not None else list(zip(pts, sizes))
    discs = [(ax.transData.transform(p), np.sqrt(sz/np.pi)*px + 2)
             for p, sz in src]
    axbb = ax.get_window_extent(renderer=rend)
    taken, placed = [], []

    def overlap(a, b):
        w = min(a.x1, b.x1) - max(a.x0, b.x0)
        h = min(a.y1, b.y1) - max(a.y0, b.y0)
        return w*h if (w > 0 and h > 0) else 0.0

    for k, ((x, y), nm) in enumerate(zip(pts, names)):
        best, best_cost, best_t, best_clash = None, None, None, None
        for dx, dy in CANDS:
            t = ax.annotate(
                nm, (x, y), textcoords='offset points', xytext=(dx, dy),
                ha='right' if dx < -12 else ('left' if dx > 12 else 'center'),
                va='center' if abs(dy) < 10 else
                   ('bottom' if dy > 0 else 'top'),
                fontsize=fontsize, color='0.2', zorder=7,
                bbox=dict(boxstyle='round,pad=0.14', fc='white',
                          ec='none', alpha=0.82),
                arrowprops=dict(arrowstyle='-', color='0.6', lw=0.9,
                                shrinkA=1, shrinkB=6)
                if (abs(dx) > 12 or abs(dy) > 20) else None)
            bb = t.get_window_extent(renderer=rend).expanded(1.05, 1.14)
            # cost: outside the axes is fatal, then overlapped area
            # with labels already placed and with marker discs, then a
            # small preference for the shortest leader
            out = (max(0, axbb.x0 + 2 - bb.x0) + max(0, bb.x1 - axbb.x1 + 2)
                   + max(0, axbb.y0 + 2 - bb.y0)
                   + max(0, bb.y1 - axbb.y1 + 2))
            cost = 1e6*out + sum(overlap(bb, o) for o in taken)
            me = ax.transData.transform((x, y))
            for (cx, cy), r in discs:
                if abs(cx - me[0]) < .5 and abs(cy - me[1]) < .5:
                    continue       # a label always sits by its own marker
                d = type(bb)([[cx - r, cy - r], [cx + r, cy + r]])
                cost += overlap(bb, d)
            clash = cost                     # overlap only, no distance
            cost += 0.02*(abs(dx) + abs(dy))   # prefer the short leader
            if best_cost is None or cost < best_cost:
                if best_t is not None:
                    best_t.remove()
                best, best_cost, best_t, best_clash = (dx, dy), cost, t, clash
            else:
                t.remove()
            if clash == 0:
                break              # clean placement, stop searching
        if best_clash > 0:
            # nothing clean anywhere: leave it out rather than print
            # two labels on top of each other
            best_t.remove()
            placed.append((nm, None))
            continue
        taken.append(best_t.get_window_extent(renderer=rend)
                     .expanded(1.05, 1.14))
        # a clean far placement counts as placed
        ok = best if best_clash == 0 else None
        placed.append((nm, ok))
    return placed


def d3_family_cost():
    """Per family: psi, runs and the cost of the silhouettes in v_t
    (2D error minus 3D error), for Fig. 7a.

    Mean and standard deviation are over the paired per-repetition
    differences, using the repetitions that hold the family out with at
    least five runs on both sides.
    """
    d_all, d, folds, a, b = load()
    per = preds(d, a, b, folds)
    d3 = H.load().reset_index(drop=True)
    fn, p0 = p1_law.fn3()[0], list(p1_law.fn3()[1])
    sr = ST.sphere_row_cached()
    psi = pd.read_csv(os.path.join(OUT, 'P2_psi_family.csv')
                      ).set_index('family')
    rows = []
    for fam in sorted(d.family.unique()):
        sm = (d.family == fam).values
        short = fam.split(':')[-1]
        per2 = {}
        for rep, msk, p in per:
            k = msk & sm
            if k.sum() >= 5:
                per2[rep] = H.mape(p[SR2D][1][k], d.v.values[k])
        per3 = {}
        for rep in sorted(folds.rep.unique()):
            te = set(folds[(folds.rep == rep) & (folds.split == 'test')].group)
            tr = set(folds[(folds.rep == rep) & (folds.split == 'train')].group)
            m3 = d3.group.isin(te).values & (d3.family == fam).values
            if m3.sum() < 5:
                continue
            pp = ST.fit(fn, p0, d3[d3.group.isin(tr)], sphere_row=sr)
            per3[rep] = ST.score(fn, pp, d3[m3])[1]
        both = sorted(set(per2) & set(per3))
        if not both or short not in psi.index:
            continue
        diff = np.array([per2[r] - per3[r] for r in both])
        rows.append(dict(
            family=short, dataset=d.loc[sm, 'campaign'].iloc[0],
            runs=int(sm.sum()), particles=int(d.loc[sm, 'group'].nunique()),
            psi=float(psi.loc[short, 'psi']),
            speed2D=float(np.mean([per2[r] for r in both])),
            speed3D=float(np.mean([per3[r] for r in both])),
            cost_vt=float(diff.mean()),
            cost_vt_sd=float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
            n_reps=len(both)))
    t = pd.DataFrame(rows).sort_values('psi').reset_index(drop=True)
    p = os.path.join(OUT, 'D3_family_cost_psi.csv')
    t.to_csv(p, index=False)
    print(f'D3  {len(t)} families -> {p}')
    return t


def fig7(t3):
    """Fig. 7 (fig07_part2_lab): Part 2 in the laboratory."""
    import p2_fig_campaign as CMP
    camp = pd.read_csv(os.path.join(OUT, 'P2_campaign_full.csv'))
    fig = plt.figure(figsize=(16.2, 14.6))
    # wide psi panel (a) on top, the two bar panels (b), (c) below
    gs = fig.add_gridspec(2, 2, height_ratios=[1.30, 1.0], hspace=0.28,
                          wspace=0.19)
    bars = np.array([[fig.add_subplot(gs[1, 0]),
                      fig.add_subplot(gs[1, 1])]])
    CMP.draw_into(bars[0], camp, CMP.MAIN, set(),
                  letters=('b', 'c'), fs=1.12)

    ax = fig.add_subplot(gs[0, :])
    smax = t3.runs.max()
    for ds in ('TRAIL', 'Kobschall', 'Tatsii'):
        s = t3[t3.dataset == ds]
        # opaque, dark outline and the dataset marker of the other
        # figures, so the datasets differ in shape as well as colour
        ax.scatter(s.psi, s.cost_vt, s=70 + 760*s.runs/smax,
                   c=DCOL[ds], marker=PF.MK[ds], lw=1.2, edgecolors='k',
                   zorder=3)
    ax.axvline(1.0, color='0.45', ls=':', lw=1.8, zorder=1)
    ax.axhline(0.0, color='0.45', ls=':', lw=1.8, zorder=1)
    ax.set(xscale='log', xlim=(0.42, 15), ylim=(-16, 72),
           xlabel=r'$\psi = A_p/A$',
           ylabel=r'$\mathrm{MAPE}_\mathrm{2D}(v_t)-'
                  r'\mathrm{MAPE}_\mathrm{3D}(v_t)$')
    ax.set_xticks([0.5, 1, 2, 5, 10])
    ax.set_xticklabels(['0.5', '1', '2', '5', '10'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(color='0.9', lw=0.8, which='both')
    ax.tick_params(which='both', top=True, right=True)
    # legend for datasets only; marker area is proportional to runs
    ds_ref = [plt.scatter([], [], s=240, c=DCOL[k], marker=PF.MK[k],
                          edgecolors='k', lw=1.2,
                          label={'Kobschall': 'Köbschall'}.get(k, k))
              for k in ('TRAIL', 'Kobschall', 'Tatsii')]
    ax.legend(handles=ds_ref, loc='upper left',
              fontsize=21, frameon=True, framealpha=0.95,
              edgecolor='0.55', labelspacing=0.55, borderpad=0.6)
    # labels last, once the axes limits are final; the biggest markers
    # pick first, so a crowded small neighbour is the one to move
    lab = (t3[t3.family.isin(LABEL_ME)]
           .sort_values('runs', ascending=False))
    fig.canvas.draw()
    pts = list(zip(lab.psi, lab.cost_vt))
    sz = list(70 + 760*lab.runs/smax)
    obstacles = list(zip(zip(t3.psi, t3.cost_vt),
                         70 + 760*t3.runs/smax))
    # Six families between psi = 1.4 and 1.7 overlap, so no font size
    # fits all 17 labels (12 pt still collides). Labels stay at the
    # tick-label size; those left out are printed and are all in
    # D3_family_cost_psi.csv.
    fs_lab = 23.4
    pl = place_labels(fig, ax, pts, list(lab.family), sz,
                      fontsize=fs_lab, obstacles=obstacles)
    miss = [n for n, o in pl if o is None]
    print(f'    Fig 7a: {len(pl) - len(miss)} of {len(pl)} labels at '
          f'{fs_lab} pt, none overlapping'
          + (f'; no room for {miss}' if miss else ''))
    ax.text(0.0, 1.012, '(a)', transform=ax.transAxes, va='bottom',
            ha='left', fontsize=PF.panel_fs(fig), fontweight='bold')
    os.makedirs(FIG, exist_ok=True)
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig07_part2_lab.{e}'),
                    dpi=160 if e == 'png' else None,
                    bbox_inches='tight', pad_inches=0.05)
    shutil.copy(os.path.join(OUT, 'fig07_part2_lab.pdf'),
                os.path.join(FIG, 'fig07_part2_lab.pdf'))
    plt.close(fig)
    print('  fig07_part2_lab')


# Rows 4-6 of the exponent panel: published aggregate relations.
# Rees: their aggregate exponent converted to d_max, 2.170/1.06 = 2.047;
# the all-particle value (2.423) is another population and is only in
# Table 6. Locatelli and Hobbs (1974) is the same particle class, with
# D the maximum dimension (closer to our d_max than Rees's D_eff), and
# Rees et al. compare their exponent with it; with it the panel shows
# that the two measured references differ about as much as SR-2D and
# H-W do. Short labels keep the row names clear of panel (a).
PUBLISHED = [('Rees 2021', 'point', 2.047, 2.047),
             ('Westbrook 2004', 'band', 1.95, 2.15),
             # two lines; on one it runs into panel (a)
             ('Locatelli &\nHobbs 1974', 'band', 1.4, 1.9)]
OURS_ROWS = [('SR-2D', 'SR-2D', COL['SR-2D']),
             ('H-S', 'scaffold', COL['scaffold']),
             ('H-W', 'H-W', COL['H-W'])]


def _exponent_panel(ax):
    """Fig. 8b: the mass-size exponent against published values.

    Per row, a filled circle for the OLS exponent on all 95450 flakes and
    an open circle for the aggregate class, each with a whisker to the
    class-medians estimate. Values are read from P2_deploy_table.csv,
    the source of Table 6.
    """
    tab = pd.read_csv(os.path.join(OUT, 'P2_deploy_table.csv'))
    rows, export = [], []
    _drawn = []          # (rightmost b, row y) of every element drawn
    y_of = {}
    for k, (label, law, col) in enumerate(OURS_ROWS):
        y = len(OURS_ROWS) + len(PUBLISHED) - 1 - k
        y_of[label] = y
        for sub, dy, fill, sel in (('all flakes', +0.18, True, 'all'),
                                   ('aggregate class', -0.18, False,
                                    'aggregates')):
            r = tab[(tab.law == law) & (tab.subset == sub)].iloc[0]
            b_ols, b_med = float(r.b), float(r.b_binned)
            ax.plot([b_ols, b_med], [y + dy]*2, color=col, lw=1.2,
                    zorder=3, solid_capstyle='butt')
            ax.plot([b_med, b_med], [y + dy - 0.10, y + dy + 0.10],
                    color=col, lw=1.2, zorder=3)
            ax.plot([b_ols], [y + dy], marker='o', ms=9, zorder=4,
                    color=col, mfc=col if fill else 'white',
                    mec=col, mew=1.4)
            _drawn.append((min(b_ols, b_med), max(b_ols, b_med),
                           y + dy))
            export += [dict(row=label, selection=sel, estimator='OLS',
                            b_low=b_ols, b_high=b_ols),
                       dict(row=label, selection=sel,
                            estimator='medians',
                            b_low=b_med, b_high=b_med)]
    for k, (label, kind, lo, hi) in enumerate(PUBLISHED):
        y = len(PUBLISHED) - 1 - k
        y_of[label] = y
        if kind == 'point':
            ax.plot([lo], [y], marker='D', ms=10, mfc='white',
                    mec='0.35', mew=1.6, zorder=4)
        else:
            ax.add_patch(plt.Rectangle((lo, y - 0.22), hi - lo, 0.44,
                                       facecolor='0.45', alpha=0.45,
                                       edgecolor='none', zorder=2))
        _drawn.append((lo, hi, y))
        export.append(dict(row=label, selection='published',
                           estimator='published', b_low=lo, b_high=hi))
    # ours above, published below
    ax.axhline(len(PUBLISHED) - 0.5, color='0.8', lw=1.0, zorder=1)
    labels = [l for l, _, _ in OURS_ROWS] + [l for l, _, _, _ in PUBLISHED]
    ax.set_yticks([y_of[l] for l in labels])
    ax.set_yticklabels(labels)
    # even row spacing; the legend goes inside the axes
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlim(1.35, 2.35)
    ax.set_xticks([1.4, 1.6, 1.8, 2.0, 2.2])
    ax.set_xlabel(r'exponent $b$')
    ax.grid(axis='x', color='0.9', lw=0.8)
    ax.tick_params(which='both', top=True, right=True)
    # short legend entries so the legend fits inside the axes; the
    # caption explains them
    h = [plt.Line2D([], [], marker='o', ls='none', ms=9, color='0.45',
                    mfc='0.45', label='all'),
         plt.Line2D([], [], marker='o', ls='none', ms=9, color='0.45',
                    mfc='white', mew=1.4, label='aggregates'),
         plt.Line2D([], [], marker='|', ls='-', lw=1.2, ms=12,
                    color='0.45', label='to class medians')]
    # place the legend at the first location that overlaps no drawn
    # element; upper left is normally free
    fig = ax.get_figure()
    placed = None
    for loc in ('upper left', 'lower right', 'upper right'):
        leg = ax.legend(handles=h, loc=loc, fontsize=16, frameon=True,
                        framealpha=0.95, edgecolor='0.55',
                        labelspacing=0.3, borderpad=0.4,
                        handletextpad=0.5)
        fig.canvas.draw()
        bb = leg.get_window_extent(renderer=fig.canvas.get_renderer())
        inv = ax.transData.inverted()
        x0, y0 = inv.transform((bb.x0, bb.y0))
        x1, y1 = inv.transform((bb.x1, bb.y1))
        # a true rectangle overlap against every element's extent
        hit = any(not (x1 < b_lo or x0 > b_hi or y1 < y_el - 0.26
                       or y0 > y_el + 0.26)
                  for b_lo, b_hi, y_el in _drawn)
        if not hit:
            placed = loc
            print(f'    Fig 8b: legend inside, {loc} '
                  f'(b {x0:.2f}-{x1:.2f}, rows {y0:.2f}-{y1:.2f})')
            break
        leg.remove()
    if placed is None:
        ax.legend(handles=h, loc='lower center', ncol=3, fontsize=16,
                  frameon=True, framealpha=0.95, edgecolor='0.55',
                  bbox_to_anchor=(0.5, 1.085))
        print('    Fig 8b: legend ABOVE the axes (no clear spot inside)')
    pd.DataFrame(export).to_csv(
        os.path.join(OUT, 'D10_field_exponents.csv'), index=False)
    return export


def fig8():
    """Fig. 8 (fig08_field): Part 2 in the field. Returns the numbers
    the caption quotes."""
    d = MD.load(require_mass=False)
    msk, mass = None, {}
    for law in LAWS:
        cd, m, Re, Ph = drag(d, law)
        if msk is None:
            msk = ((Re > MD.RE_MIN) & (Ph < 1 - 1e-9)
                   & (d.D_ref.values >= MD.DMAX_MIN_PX*MD.PX))
        mass[law] = m[msk]*1e6                      # mg
    Dmm = d.D_ref.values[msk]*1e3                   # mm
    rho = {l: mass[l]*1e-6/(np.pi/6*(Dmm*1e-3)**3) for l in LAWS}
    tab = pd.read_csv(os.path.join(OUT, 'P2_deploy_table.csv'))
    tab = tab[tab.subset == 'all flakes'].set_index('law')

    # wspace 0.40 keeps the row labels of (b), outside its axes, clear
    # of (a)
    fig = plt.figure(figsize=(17.4, 7.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.40)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    # (a) PDF of log10 rho_eff: count/(N_total * class width in log10),
    # normalised by all flakes, so the share below the plotted range is
    # missing from the curve, not renormalised away
    edges = np.logspace(np.log10(0.2), np.log10(3000), 90)
    ctr = np.sqrt(edges[1:]*edges[:-1])
    dlog = np.diff(np.log10(edges))
    per_decade = (len(edges) - 1)/np.log10(edges[-1]/edges[0])
    stats = {}
    for law in LAWS:
        v = rho[law]
        below = float((v < edges[0]).mean())
        vin = v[(v >= edges[0]) & (v <= edges[-1])]
        h, _ = np.histogram(vin, bins=edges)
        dens = h/(len(v)*dlog)
        stats[NM[law]] = dict(peak=float(dens.max()),
                              integral=float((dens*dlog).sum()),
                              below_pct=100*below)
        ax[0].plot(ctr, dens, color=COL[law], lw=2.6,
                   label=NM[law])
    ax[0].axvline(RHO_ICE, color='0.25', lw=1.8, ls='--', zorder=5)
    ax[0].text(RHO_ICE*0.90, ax[0].get_ylim()[1]*0.52, 'solid ice',
               rotation=90, ha='right', va='center', fontsize=19,
               color='0.25')
    ax[0].set(xscale='log', xlim=(0.5, 3000),
              xlabel=r'$\rho_\mathrm{eff}$ (kg/m$^3$)',
              ylabel=r'$\mathrm{PDF}(\log_{10}\rho_\mathrm{eff})$')
    ax[0].legend(loc='upper right', fontsize=19, frameon=True,
                 framealpha=0.95, edgecolor='0.55')

    # mass ratios to SR-2D per size class, not plotted; D9 and D9b feed
    # Table S11. The ratio must equal C_D,law / C_D,SR-2D; checked.
    cls = d.snowflake_class_name.values[msk]
    r_hw = mass['H-W']/mass['SR-2D']
    r_hs = mass['scaffold']/mass['SR-2D']
    rng = np.random.default_rng(3)
    pick = rng.choice(len(r_hw), 1000, replace=False)
    cd_sr = drag(d, 'SR-2D')[0][msk]
    cd_hw = drag(d, 'H-W')[0][msk]
    dev = float(np.abs(r_hw[pick]/(cd_hw[pick]/cd_sr[pick]) - 1.0).max())
    assert dev < 1e-9, f'the ratio is not the C_D ratio: {dev}'

    x_all = np.log10(Dmm)
    ed = np.linspace(x_all.min(), x_all.max(), 13)
    ib = np.digitize(x_all, ed[1:-1])
    dropped = [(i2, int((ib == i2).sum())) for i2 in range(12)
               if (ib == i2).sum() < 30]
    agg = cls == 'aggregate'
    for sel, name in ((np.ones(len(agg), bool),
                       'D9_field_mass_ratio_classes.csv'),
                      (agg, 'D9b_field_mass_ratio_aggregates.csv')):
        rows = {'lo_mm': [], 'hi_mm': [], 'center_mm': [],
                'n_snowflakes': []}
        for t_ in ('HW', 'HS'):
            for q in ('median', 'p25', 'p75'):
                rows[f'{q}_r_{t_}'] = []
        for i2 in range(12):
            k2 = (ib == i2) & sel
            if k2.sum() < 30:
                continue
            rows['lo_mm'].append(10**ed[i2])
            rows['hi_mm'].append(10**ed[i2+1])
            rows['center_mm'].append(10**x_all[k2].mean())
            rows['n_snowflakes'].append(int(k2.sum()))
            for t_, r in (('HW', r_hw), ('HS', r_hs)):
                rows[f'median_r_{t_}'].append(float(np.median(r[k2])))
                rows[f'p25_r_{t_}'].append(float(np.percentile(r[k2], 25)))
                rows[f'p75_r_{t_}'].append(float(np.percentile(r[k2], 75)))
        pd.DataFrame(rows).to_csv(os.path.join(OUT, name), index=False)
    slope_hw = float(np.polyfit(x_all, np.log10(r_hw), 1)[0])
    slope_hs = float(np.polyfit(x_all, np.log10(r_hs), 1)[0])

    _exponent_panel(ax[1])

    for a_, L in zip(ax, ('(a)', '(b)')):
        a_.grid(color='0.9', lw=0.8, which='both')
        a_.tick_params(which='both', top=True, right=True)
        a_.text(0.0, 1.012, L, transform=a_.transAxes, va='bottom',
                ha='left', fontsize=PF.panel_fs(fig), fontweight='bold')
    os.makedirs(FIG, exist_ok=True)
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'fig08_field.{e}'),
                    dpi=160 if e == 'png' else None,
                    bbox_inches='tight', pad_inches=0.05)
    shutil.copy(os.path.join(OUT, 'fig08_field.pdf'),
                os.path.join(FIG, 'fig08_field.pdf'))
    plt.close(fig)
    print('  fig08_field')
    return dict(per_decade=per_decade, class_edges_mm=list(10**ed),
                density_stats=stats, dropped_classes=dropped,
                dev_max=dev, slope_hw=slope_hw, slope_hs=slope_hs,
                ratio_rows=rows,
                fits={NM[l]: (float(tab.loc[l].a), float(tab.loc[l].b))
                      for l in LAWS})


if __name__ == '__main__':
    t3 = d3_family_cost()
    fig7(t3)
    info = fig8()
    print(f'  Fig 8a: {info["per_decade"]:.1f} classes per order of '
          f'magnitude')
    print('  Fig 8b class edges (mm): '
          + ' '.join(f'{v:.2f}' for v in info['class_edges_mm']))
    print('  Fig 8b fitted lines:', info['fits'])
