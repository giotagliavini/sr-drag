#!/usr/bin/env python3
"""Bar charts of the Part 2 laboratory errors per dataset: fall speed
(figP2_01_speed) and drag (figP2_S1_drag). p6_part2_figs.py reuses
draw_into for the panels of Fig. 7. Each figure pairs a one-particle
panel with a population panel:

  total retrieved mass   the speed is measured, the mass is not, so
                         m_pred/m_obs = Cd_pred/Cd_obs exactly, and
                         the population quantity is the summed mass
  mass-weighted speed    the mass is known, the speed is not

The three datasets stand side by side because a pooled bar would be
dominated by TRAIL, 867 of the 1130 runs and the habit class a ground
instrument sees least.

Reads P2_campaign_full.csv and writes the .png and .pdf to
results/revision_2026-10-27<TAG>/.

    python src_2D/revision/p2_fig_campaign.py
"""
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
sys.path.insert(0, HERE)
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'font.family': 'serif',
                            'font.serif': ['Times New Roman', 'Nimbus Roman',
                                           'Liberation Serif'],
                            'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
                            'font.size': 23.8})
import matplotlib.pyplot as plt                          # noqa: E402
import p1_figures as PF                                  # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
# colours of p1_figures.CLR, so a formulation keeps one colour across
# both parts; order as in Fig. 4: SR, the scaffold, then the two field
# formulations. All four take silhouette inputs here.
LAWS = [('SR-2D', 'SR-2D', PF.CLR[PF.OURS]),
        ('scaffold, delta = 0', 'H-S', PF.CLR['H-S']),
        ('M-W, silhouette inputs', 'M-W', PF.CLR['M-W']),
        ('H-W', 'H-W', PF.CLR['H-W'])]
# dataset names only, counts go in the caption. TRAIL also holds two
# aggregate families, so it is not labelled "pristine".
CAMP = [('TRAIL', 'TRAIL'),
        ('Kobschall', 'K\u00f6bschall'),
        ('Tatsii', 'Tatsii')]
MAIN = [('speed_flake', r'fall speed $v_t$, one particle', 60),
        ('Vm_err', r'mass-weighted fall speed $V_m$, population', 64)]
SUPP = [('drag_flake', r'drag $C_D$, one particle', 96),
        ('Mm_err', 'total retrieved mass, population', 46)]


SDCOL = {'speed_flake': 'speed_flake_sd', 'Vm_err': 'Vm_sd',
         'drag_flake': 'drag_flake_sd', 'Mm_err': 'Mm_sd'}
# the y axis names the quantity, MAPE (eq. 17) of each; the
# mass-weighted fall speed is lower-case v_m as in the text
YLAB = {'speed_flake': r'$\mathrm{MAPE}(v_t)$ (%)',
        'Vm_err': r'$\mathrm{MAPE}(v_m)$ (%)',
        'drag_flake': r'$\mathrm{MAPE}(C_D)$ (%)',
        'Mm_err': r'$\mathrm{MAPE}(\textstyle\sum_i m_i)$ (%)'}


def draw(t, panels, name, thresh):
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.4))
    draw_into(axes, t, panels, thresh)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'{name}.{e}'),
                    dpi=160 if e == 'png' else None)
    print(f'wrote {name}.{{png,pdf}}')


def draw_into(axes, t, panels, thresh, letters=('a', 'b'), fs=1.0):
    """Draw the per-dataset bars into axes supplied by the caller.

    fs scales the in-panel text, for reuse in a larger multi-panel
    figure.
    """
    x = np.arange(len(CAMP))
    # gap of 10 % of a bar width inside a group and 1.5 bar widths
    # between groups: four bars at pitch 1.1 w plus the gap is 5.8 w
    w = 1.0/(len(LAWS)*1.1 + 1.5)
    pitch = 1.1*w
    off = (len(LAWS) - 1)/2.0
    for j, (col, lab, ymax) in enumerate(panels):
        ax = axes.flat[j]
        top = 0.0
        vals = {}      # label height per bar, for the dodge
        for i, (law, nm, c) in enumerate(LAWS):
            r_ = [t[(t.campaign == cc) & (t.law == law)] for cc, _ in CAMP]
            v = [float(q[col].iloc[0]) for q in r_]
            # bars are means over the 20 held-out splits; the spread is
            # read but not drawn (it is in Table 4 and the captions)
            sd = [float(q[SDCOL[col]].iloc[0]) for q in r_]
            top = max(top, max(v)*1.07)
            ax.bar(x + (i - off)*pitch, v, w, color=c, zorder=3,
                   label=nm if j == 0 else None)
            for xx, vv in zip(x + (i - off)*pitch, v):
                # dodge: when this bar and its left neighbour are nearly
                # equal their labels touch, so the later one moves up
                lift = ymax*0.018
                prev = vals.get(round(xx - pitch, 6))
                if prev is not None and abs(vv - prev) < ymax*0.06:
                    lift += ymax*0.042
                vals[round(xx, 6)] = vv + (lift - ymax*0.018)/1.0
                ax.text(xx, vv + lift, f'{vv:.1f}',
                        ha='center', fontsize=12.5*fs, zorder=6)
        ymax = max(ymax, top*1.12)
        ax.set(xticks=x, ylim=(0, ymax), ylabel=YLAB[col])
        ax.set_xticklabels([s_ for _, s_ in CAMP], fontsize=19.6*fs)
        ax.grid(axis='y', color='0.88', lw=0.9, zorder=0)
        ax.tick_params(which='both', top=True, right=True)
        # no panel title, the caption names each panel; lab is still
        # passed by the callers
        ax.text(0.0, 1.012, '(%s)' % letters[j], transform=ax.transAxes,
                va='bottom', ha='left',
                fontsize=PF.panel_fs(ax.get_figure()),
                fontweight='bold')
        if col in thresh:
            ax.axhline(15, color='0.35', ls=':', lw=1.7, zorder=2)
            ax.text(-0.44, 15 + ymax*0.012, '15 %', fontsize=12.5*fs,
                    color='0.3', ha='left', va='bottom', zorder=6)
    axes.flat[0].legend(fontsize=18.9*fs, loc='upper right',
                        frameon=True, framealpha=0.96,
                        edgecolor='0.55')
    return axes


def main():
    t = pd.read_csv(os.path.join(OUT, 'P2_campaign_full.csv'))
    draw(t, MAIN, 'figP2_01_speed', {'Vm_err'})
    draw(t, SUPP, 'figP2_S1_drag', {'Mm_err'})


if __name__ == '__main__':
    main()
