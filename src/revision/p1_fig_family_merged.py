#!/usr/bin/env python3
"""Fig. S4: held-out error per shape family, (a) drag and (b) fall speed,
drawn from the existing per_family.csv without recomputing anything.

    python src/revision/p1_fig_family_merged.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
# P1_TAG reads tagged results and writes tagged outputs, so a rerun
# cannot overwrite the baseline.
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
import matplotlib
matplotlib.use('Agg')
import p1_figures as PF                                   # noqa: E402
import matplotlib.pyplot as plt                           # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
FIG = os.path.join(P, 'paper', 'figures' + _TAG)


def panel(ax, t, qty, xmax, thr, ylabels):
    # C-C left out to keep four series
    models = [PF.OURS] + [m for m in PF.ORDER if m != 'C-C']
    col = {n: f'{n} {qty}' for n in models}
    bands, ypos, y = [], {}, 0.0
    for c in PF.CAMPS:
        s = t[t.campaign == c].sort_values(col[PF.OURS])
        y0 = y
        for f in s.family:
            ypos[f] = y
            y += 1.0
        bands.append((PF.SHOW[c], y0 - 0.5, y - 0.5))
        y += 1.0
    H_ = 0.17
    for k, (c, lo, hi) in enumerate(bands):
        if k % 2:
            ax.axhspan(lo, hi, color='0.94', zorder=0)
        if not ylabels:                       # name the band once only
            ax.text(xmax*1.015, (lo + hi)/2, c, rotation=270,
                    va='center', ha='left', fontsize=19.5, color='0.35',
                    clip_on=False)
    for k, n in enumerate(models):
        off = (2.0 - k)*H_
        vals = {f: t.loc[t.family == f, col[n]].iloc[0] for f in ypos}
        ax.barh([ypos[f] + off for f in vals],
                [min(vals[f], xmax) for f in vals], H_,
                color=PF.CLR[n], label=PF.dn(n) if ylabels else None,
                zorder=2)
        for f, val in vals.items():
            if val > xmax:
                ax.annotate('', xy=(xmax*1.003, ypos[f] + off),
                            xytext=(xmax*0.955, ypos[f] + off),
                            arrowprops=dict(arrowstyle='-|>', lw=1.1,
                                            color=PF.CLR[n]),
                            annotation_clip=False)
                # bar runs off the axis; no value is printed
    ax.axvline(thr, color='0.35', ls='--', lw=1.2, zorder=1)
    ax.set_xlabel(r'$\mathrm{MAPE}(C_D)$ (%)' if qty == 'drag'
                  else r'$\mathrm{MAPE}(v_t)$ (%)', fontsize=22.1)
    ax.set(xlim=(0, xmax), ylim=(-1.2, y - 0.5))
    ax.set_yticks([ypos[f] for f in ypos])
    ax.set_yticklabels([PF.clean(f) for f in ypos] if ylabels else [],
                       fontsize=16.9)
    ax.tick_params(axis='x', which='both', top=True, labelsize=12)
    ax.invert_yaxis()
    return y


def main():
    t = pd.read_csv(os.path.join(PF.TB, 'per_family.csv'))
    n = len(t)
    # Axes cut at 30 % (drag) and 25 % (speed) so most families are not
    # bunched at the left edge; longer bars end in an arrow.
    fig, ax = plt.subplots(1, 2, figsize=(15.2, 0.345*n + 2.7),
                           gridspec_kw=dict(wspace=0.06))
    panel(ax[0], t, 'drag', 30.0, 20.0, True)
    panel(ax[1], t, 'speed', 25.0, 20.0, False)
    for j, a_ in enumerate(ax):
        a_.text(0.0, 1.004, '(%s)' % 'ab'[j], transform=a_.transAxes,
                va='bottom', ha='left', fontsize=PF.panel_fs(fig),
                fontweight='bold')
    ax[0].legend(ncol=5, loc='lower center', bbox_to_anchor=(1.03, 1.028),
                 columnspacing=1.0, handlelength=1.3, fontsize=19.5,
                 **PF.LEG)
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'figS_family_merged.{e}'),
                    dpi=150 if e == 'png' else None, bbox_inches='tight',
                    pad_inches=0.02)
    import shutil
    shutil.copy(os.path.join(OUT, 'figS_family_merged.pdf'),
                os.path.join(FIG, 'figS4_family.pdf'))
    print(f'  figS_family_merged -> paper/figures/figS4_family.pdf '
          f'({n} families)')


if __name__ == '__main__':
    main()
