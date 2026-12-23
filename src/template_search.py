#!/usr/bin/env python3
"""
Compare drag-law scaffolds whose Stokes and Newton limits hold by
construction, with PySR searching only the shape functions. No Re, Ga,
W or density ratio may enter a slot: shape can be retrieved from
images, while the flow forcing enters only through the scaffold.
Other scripts import load_frames, cs_hs, ct_hs, cgV, cgN and eval_expr
from here.

  v3      : the law of portfolio.py, already fitted, scored as is
  hw      : Heymsfield-Westbrook template
            Cd = C0(shape) * (1 + d0(shape)/sqrt(Re))^2
            (their form; (d0, C0) -> (8, 0.35/sqrt(Ar)) is the
            aggregate corner)
  cg2     : Clift-Gauvin two-factor (Ganser-type)
            Cd = fS(shape)*cgV(Re) + fN(shape)*cgN(Re)
  skel    : free three-coefficient skeleton
            Cd = CS(shape)/Re + CT(shape)/sqrt(Re) + CN(shape)
  slender : skeleton with the viscous slot fixed by theory,
            CS = max(CS_HolzerSommerfeld, CS_slender-body); only
            CT, CN discovered, so the slot that fails on the Tatsii
            fibres has no fitted parameter.

Cd on A_p, Re on D_max throughout. Slots are fitted on TRAIL only,
alternating between slot targets on regime-sliced rows, maxsize 12
per slot. Scored on drag and inverted fall speed on TRAIL, on Kobschall
(drag and rise speed) and Tatsii (fall speed) without refit, against
Holzer & Sommerfeld (2008) and Heymsfield & Westbrook (2010). The Wang
families are also counted apart (suspected data artefact).

Writes the fronts, per-template figures and comparison.csv to
results/26_templates/.

    python src/template_search.py [--quick]
"""

import json
import os
import re as regex
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev
import portfolio as pf
import symbolic_regression as sr
from drag_correlations import cd_holzer_sommerfeld

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJECT, 'results', '26_templates')

FEATS = ['epsilon', 'CSF', 'sphericity', 'crosswise_sph', 'area_ratio',
         'elongation', 'flatness', 'I_star_stl', 'I_ratio_ac']
QUICK = '--quick' in sys.argv
NIT = 8 if QUICK else 120
POPS = 12 if QUICK else 24


# data frames: the name of the D_max column differs between campaigns
def dcol(d):
    for c in ('Diameter', 'D', 'D_max'):
        if c in d.columns:
            return c
    raise KeyError('no diameter column')


def cs_hs(d):
    """Stokes coefficient implied by H-S's viscous terms, experimental
    convention (Cd*Re -> CS as Re -> 0)."""
    return (d['cd_deq_to_exp'] * d[dcol(d)] / d['d_eq']
            * (8/np.sqrt(d['crosswise_sph']) + 16/np.sqrt(d['sphericity'])))


def ct_hs(d):
    """H-S's transitional 3/sqrt(Re_deq) term in experimental convention."""
    return (d['cd_deq_to_exp'] * np.sqrt(d[dcol(d)]/d['d_eq'])
            * 3.0/d['sphericity']**0.75)


def cs_slender(d):
    """Transverse slender-body theory (Cox 1970/Batchelor 1970),
    experimental convention; AR from the bounding box (L/S =
    1/(flatness*elongation)). Zero fitted parameters."""
    ar = 1.0/np.clip(d['flatness']*d['elongation'], 1e-4, None)
    return 32.0/(np.clip(d['area_ratio'], 1e-4, None)
                 * (np.log(2.0*ar) + 0.5))


def load_frames():
    # same tag as symbolic_regression.ENRICHED_CSV: a tagged run must
    # read the cache its own enrich() wrote
    _tag = os.environ.get('P1_TAG', '')
    tr = pd.read_csv(os.path.join(PROJECT, 'data',
                                  f'training_data_enriched{_tag}.csv'))
    kb = pd.read_csv(os.path.join(PROJECT, 'results', '01_kobschall',
                                  'kobschall_enriched.csv'))
    tt = pd.read_csv(os.path.join(PROJECT, 'results', '04_tatsii',
                                  'tatsii_features_full.csv'))
    tr['X'] = tr['Best_computed']
    kb['X'] = (2*np.abs(kb['V_table']*kb['rho_f']-kb['mass'])*9.81
               * kb['D']**2/(kb['rho_f']*kb['nu']**2*kb['A_p_meas']))
    tt['X'] = tt['Ga']**2
    tt['Re'] = tt['v_meas']*tt['D_max']/tt['nu']   # truth-side only
    return tr, kb, tt


def fit_slot(dfr, target_log10, mask, label, outdir):
    """One PySR slot search on log10(target); returns (expr_string,
    front_df). Selection: PySR score maximum (front archived for
    manual re-scan)."""
    m = sr.make_pysr_model(niterations=NIT, populations=POPS,
                           maxsize=12, parsimony=0.01,
                           timeout_in_seconds=1200)
    idx = np.where(mask & np.isfinite(target_log10))[0]
    m.fit(dfr.iloc[idx][FEATS].values, target_log10[idx],
          variable_names=FEATS)
    front = m.equations_.copy()
    front.to_csv(os.path.join(outdir, f'front_{label}.csv'), index=False)
    best = front.loc[front['score'].idxmax()]
    print(f"    slot {label}: n={len(idx)} chosen c={int(best['complexity'])}"
          f"  {best['equation'][:70]}")
    return str(best['equation']), front


def eval_expr(expr, d):
    env = {c: d[c].values.astype(float) for c in FEATS}
    env.update(sqrt=np.sqrt, log=np.log, exp=np.exp,
               inv=lambda x: 1.0/x)
    ex = regex.sub(r'\^', '**', expr)
    with np.errstate(all='ignore'):
        v = eval(ex, {'__builtins__': {}}, env)
    return np.nan_to_num(np.asarray(v, float) * np.ones(len(d)),
                         nan=0.0, posinf=50.0, neginf=-50.0)


# Clift-Gauvin viscous and Newton parts; each fit_* returns cd_fn(d, Re)
def cgV(Re):
    return 24.0/Re*(1.0 + 0.15*Re**0.687)


def cgN(Re):
    return 0.42/(1.0 + 42500.0/Re**1.16)


def fit_hw(tr, outdir):
    Cd, Re = tr['Cd'].values, tr['Re'].values
    d0 = np.full(len(tr), 8.0)
    exprs = {}
    for it in range(2):
        C0_t = Cd/(1.0 + d0/np.sqrt(Re))**2
        exprs['C0'], _ = fit_slot(tr, np.log10(np.clip(C0_t, 1e-6, None)),
                                  C0_t > 0, f'hw_C0_i{it}', outdir)
        C0 = 10**np.clip(eval_expr(exprs['C0'], tr), -3, 3)
        r = Cd/np.clip(C0, 1e-6, None)
        ok = r > 1.05
        d0_t = (np.sqrt(np.clip(r, 1.0, None)) - 1.0)*np.sqrt(Re)
        exprs['d0'], _ = fit_slot(tr, np.log10(np.clip(d0_t, 1e-3, None)),
                                  ok, f'hw_d0_i{it}', outdir)
        d0 = 10**np.clip(eval_expr(exprs['d0'], tr), -1, 2)

    def cd_fn(d, Re):
        C0 = 10**np.clip(eval_expr(exprs['C0'], d), -3, 3)
        dd = 10**np.clip(eval_expr(exprs['d0'], d), -1, 2)
        return C0*(1.0 + dd/np.sqrt(Re))**2
    return cd_fn, exprs


def fit_cg2(tr, outdir):
    Cd, Re = tr['Cd'].values, tr['Re'].values
    fS = (cs_hs(tr)/24.0).values          # physics initialization
    exprs = {}
    for it in range(2):
        resN = Cd - fS*cgV(Re)
        shareN = cgN(Re)/(cgV(Re) + cgN(Re))
        fN_t = resN/cgN(Re)
        exprs['fN'], _ = fit_slot(tr, np.log10(np.clip(fN_t, 1e-6, None)),
                                  (fN_t > 0.01) & (shareN > 0.3),
                                  f'cg2_fN_i{it}', outdir)
        fN = 10**np.clip(eval_expr(exprs['fN'], tr), -3, 3)
        resS = Cd - fN*cgN(Re)
        fS_t = resS/cgV(Re)
        exprs['fS'], _ = fit_slot(tr, np.log10(np.clip(fS_t, 1e-6, None)),
                                  (fS_t > 0.01) & (shareN < 0.7),
                                  f'cg2_fS_i{it}', outdir)
        fS = 10**np.clip(eval_expr(exprs['fS'], tr), -3, 3)

    def cd_fn(d, Re):
        fS_ = 10**np.clip(eval_expr(exprs['fS'], d), -3, 3)
        fN_ = 10**np.clip(eval_expr(exprs['fN'], d), -3, 3)
        return fS_*cgV(Re) + fN_*cgN(Re)
    return cd_fn, exprs


def fit_skel(tr, outdir, pin_cs=None):
    Cd, Re = tr['Cd'].values, tr['Re'].values
    CS = (pin_cs(tr).values if pin_cs is not None else cs_hs(tr).values)
    CT = ct_hs(tr).values
    exprs = {}
    tag = 'slender' if pin_cs is not None else 'skel'
    for it in range(2):
        tot = CS/Re + CT/np.sqrt(Re)
        CN_t = Cd - tot
        exprs['CN'], _ = fit_slot(tr, np.log10(np.clip(CN_t, 1e-6, None)),
                                  (CN_t > 0.02) & (CN_t/Cd > 0.25),
                                  f'{tag}_CN_i{it}', outdir)
        CN = 10**np.clip(eval_expr(exprs['CN'], tr), -3, 3)
        if pin_cs is None:
            CS_t = (Cd - CT/np.sqrt(Re) - CN)*Re
            share = (CS/Re)/np.clip(CS/Re + CT/np.sqrt(Re) + CN, 1e-12,
                                    None)
            exprs['CS'], _ = fit_slot(tr, np.log10(np.clip(CS_t, 1e-6,
                                                           None)),
                                      (CS_t > 0) & (share > 0.3),
                                      f'{tag}_CS_i{it}', outdir)
            CS = 10**np.clip(eval_expr(exprs['CS'], tr), -3, 5)
        CT_t = (Cd - CS/Re - CN)*np.sqrt(Re)
        shareT = (CT/np.sqrt(Re))/np.clip(CS/Re + CT/np.sqrt(Re) + CN,
                                          1e-12, None)
        exprs['CT'], _ = fit_slot(tr, np.log10(np.clip(CT_t, 1e-6, None)),
                                  (CT_t > 0) & (shareT > 0.15),
                                  f'{tag}_CT_i{it}', outdir)
        CT = 10**np.clip(eval_expr(exprs['CT'], tr), -3, 4)

    def cd_fn(d, Re):
        CS_ = (pin_cs(d).values if pin_cs is not None
               else 10**np.clip(eval_expr(exprs['CS'], d), -3, 5))
        CT_ = 10**np.clip(eval_expr(exprs['CT'], d), -3, 4)
        CN_ = 10**np.clip(eval_expr(exprs['CN'], d), -3, 3)
        return CS_/Re + CT_/np.sqrt(Re) + CN_
    return cd_fn, exprs


def hs_pub(d):
    """H-S as published where a measured area exists; face-on else."""
    if 'A_p_m2' in d.columns:
        pp = (np.pi/4*d['d_eq']**2/d['A_p_m2']).values
    elif 'A_p_meas' in d.columns:
        pp = (np.pi/4*d['d_eq']**2/d['A_p_meas']).values
    else:
        pp = d['crosswise_sph'].values
    re_deq = d['Re']*d['d_eq']/d[dcol(d)]
    return (cd_holzer_sommerfeld(re_deq, d['sphericity'], pp)
            * d['cd_deq_to_exp']).values, pp


def cd_hw10(d, Re):
    """HW10 exact, drag form, experimental convention."""
    ar = np.clip(d['area_ratio'].values, 1e-4, None)
    return 0.35*(1.0 + 8.0/np.sqrt(Re))**2/np.sqrt(ar)


def invert(cd_fn, d, X):
    """Re from C_D(Re) Re^2 = X (eq. 2), bisection in log10 Re."""
    lo = np.full(len(d), -3.0)
    hi = np.full(len(d), 6.5)
    for _ in range(70):
        mid = 0.5*(lo + hi)
        Re = 10.0**mid
        with np.errstate(all='ignore'):
            F = cd_fn(d, Re)*Re**2
        low = F < X
        lo = np.where(low, mid, lo)
        hi = np.where(low, hi, mid)
    return 10.0**(0.5*(lo + hi))


def invert_hs_pub(d, X):
    pp = hs_pub(d)[1]

    def fn(dd, Re):
        re_deq = Re*dd['d_eq'].values/dd[dcol(dd)].values
        return (cd_holzer_sommerfeld(re_deq, dd['sphericity'].values, pp)
                * dd['cd_deq_to_exp'].values)
    return invert(fn, d, X)


def mape(p, t):
    return 100*np.abs(np.asarray(p)/np.asarray(t) - 1)


def evaluate_template(name, cd_fn, exprs, tr, kb, tt, rows):
    out = os.path.join(OUT, name)
    os.makedirs(out, exist_ok=True)
    res = {'template': name}

    cd_tr = cd_fn(tr, tr['Re'].values)
    e = mape(cd_tr, tr['Cd'])
    per = tr.assign(a=e).groupby('Particle')['a'].mean()
    nw = per.drop([f for f in ('Wang_S', 'Wang_BBP') if f in per.index])
    res.update(trail_cd=e.mean(), trail_cd_med=np.median(e),
               trail_fams20=int((per > 20).sum()),
               trail_fams20_noWang=int((nw > 20).sum()),
               trail_worst=f"{per.idxmax()} {per.max():.0f}%")
    v_tr = invert(cd_fn, tr, tr['X'].values)*tr['nu']/tr[dcol(tr)]
    res['trail_v'] = mape(v_tr, tr['Average_fall_v']).mean()

    cd_kb = cd_fn(kb, kb['Re'].values)
    res['kob_cd'] = mape(cd_kb, kb['Cd']).mean()
    v_kb = invert(cd_fn, kb, kb['X'].values)*kb['nu']/kb[dcol(kb)]
    res['kob_v'] = mape(v_kb, kb['v']).mean()

    v_tt = invert(cd_fn, tt, tt['X'].values)*tt['nu']/tt[dcol(tt)]
    e_tt = mape(v_tt, tt['v_meas'])
    fib = (tt['shape'] != 'sphere').values
    res['tatsii_v_fibers'] = e_tt[fib].mean()
    res['tatsii_v_spheres'] = e_tt[~fib].mean()

    per.round(1).to_csv(os.path.join(out, 'per_family_cd.csv'))
    with open(os.path.join(out, 'chosen_expressions.json'), 'w') as f:
        json.dump(exprs, f, indent=1)
    rows.append(res)
    print(f"  [{name}] TRAIL cd {res['trail_cd']:.1f}% v {res['trail_v']:.1f}%"
          f" | KOB cd {res['kob_cd']:.1f}% v {res['kob_v']:.1f}%"
          f" | TATSII fibers {res['tatsii_v_fibers']:.1f}%"
          f" sph {res['tatsii_v_spheres']:.1f}%")
    make_figures(name, cd_fn, tr, cd_tr, out)
    return res


def make_figures(name, cd_fn, tr, cd_tr, out):
    import matplotlib
    matplotlib.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica', 'Nimbus Sans', 'Arial'],
        'font.size': 12, 'pdf.fonttype': 42, 'axes.linewidth': 0.8,
        'xtick.direction': 'in', 'ytick.direction': 'in'})
    import matplotlib.pyplot as plt
    C_HS, C_HW, C_ME = '#E69F00', '0.45', '#CC79A7'
    cd_hs, _ = hs_pub(tr)
    cd_hw = cd_hw10(tr, tr['Re'].values)
    lims = [0.3, 60]

    # global parity
    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    ax.plot(lims, lims, '-', color='0.25', lw=1.0)
    ax.fill_between(lims, [l*0.7 for l in lims], [l*1.3 for l in lims],
                    color='0.9', zorder=0)
    for cat, color in ev.CATEGORY_COLORS.items():
        m = (tr['category'] == cat).values
        ax.scatter(tr['Cd'][m], cd_tr[m], s=14, alpha=0.55, color=color,
                   marker=ev.CATEGORY_MARKERS[cat], edgecolors='none',
                   label=cat, zorder=3)
    met = ev.metrics(tr['Cd'], cd_tr)
    ax.text(0.97, 0.03, f"mean {met['MAPE_%']:.1f}%\n"
            f"median {met['MedAPE_%']:.1f}%\n$R^2$ = "
            f"{met['R2_log']:.2f} (log)", transform=ax.transAxes,
            ha='right', va='bottom', fontsize=10,
            bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
    ax.set(xscale='log', yscale='log', xlim=lims, ylim=lims,
           xlabel=r'measured $C_d$', ylabel=r'predicted $C_d$',
           title=f'template: {name}')
    ax.set_aspect('equal')
    ax.legend(frameon=False, loc='upper left', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'parity_global.png'), dpi=300,
                bbox_inches='tight')
    plt.close(fig)

    # Pareto fronts of this template's slots
    fronts = [f for f in os.listdir(out) if f.startswith('front_')]
    if fronts:
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        for f in sorted(fronts):
            fr = pd.read_csv(os.path.join(out, f))
            ax.plot(fr['complexity'], fr['loss'], 'o-', ms=4, lw=1.2,
                    label=f.replace('front_', '').replace('.csv', ''))
        ax.set(yscale='log', xlabel='expression complexity (nodes)',
               ylabel='slot loss (log-target MSE)',
               title=f'{name}: slot Pareto fronts')
        ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(os.path.join(out, 'pareto_fronts.png'), dpi=300,
                    bbox_inches='tight')
        plt.close(fig)

    # Cd-Re plane with H-S and HW10 reference curves
    tr2 = tr.copy()
    tr2['fam'] = tr2['Particle'].replace({'Wang_S': 'Wang',
                                          'Wang_BBP': 'Wang'})
    Re_line = np.logspace(-2, 5, 300)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True)
    for ax, fam in zip(axes.ravel(), ['HP', 'S', 'B', 'Ag']):
        g = tr2[tr2['fam'] == fam]
        med = g.median(numeric_only=True)
        gd = pd.DataFrame([med]*len(Re_line)).reset_index(drop=True)
        ax.axvspan(g['Re'].min(), g['Re'].max(), color='0.93', zorder=0)
        re_deq = Re_line*med['d_eq']/med['Diameter']
        hs_line = (cd_holzer_sommerfeld(re_deq, med['sphericity'],
                                        np.pi/4*med['d_eq']**2/med['A_p_m2'])
                   * med['cd_deq_to_exp'])
        ax.plot(Re_line, hs_line, color=C_HS, lw=1.8,
                label='Hölzer & Sommerfeld (2008)')
        ax.plot(Re_line, 0.35*(1+8/np.sqrt(Re_line))**2
                / np.sqrt(med['area_ratio']), color=C_HW, lw=1.6,
                ls='--', label='Heymsfield & Westbrook (2010)')
        ax.plot(Re_line, cd_fn(gd, Re_line), color=C_ME, lw=2.0,
                label=f'this template ({name})')
        ax.scatter(g['Re'], g['Cd'], s=14, color='0.15', alpha=0.5,
                   zorder=3, edgecolors='none', label='measurements')
        ax.set(xscale='log', yscale='log', xlim=[1e-2, 1e5],
               ylim=[0.2, 2e4], title=fam)
        ax.grid(alpha=0.15)
    for ax in axes[1]:
        ax.set_xlabel(r'$Re$')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$C_d$')
    axes[0, 0].legend(frameon=False, fontsize=9, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'cd_re_plane.png'), dpi=300,
                bbox_inches='tight')
    plt.close(fig)

    # per-family bars against both baselines
    tr3 = tr.assign(fam=tr2['fam'], e_me=mape(cd_tr, tr['Cd']),
                    e_hs=mape(cd_hs, tr['Cd']),
                    e_hw=mape(cd_hw, tr['Cd']))
    gb = tr3.groupby('fam')[['e_hs', 'e_hw', 'e_me']].mean() \
        .sort_values('e_hs', ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 0.5*len(gb)+1.2))
    y = np.arange(len(gb))
    for off, col, c, lab in ((0.27, 'e_hs', C_HS,
                              'Hölzer & Sommerfeld (2008)'),
                             (0.0, 'e_hw', C_HW,
                              'Heymsfield & Westbrook (2010)'),
                             (-0.27, 'e_me', C_ME,
                              f'this template ({name})')):
        ax.barh(y+off, gb[col][::-1], height=0.24, color=c, label=lab)
    ax.set_yticks(y, gb.index[::-1], fontsize=10)
    for x, ls in [(10, ':'), (15, ':'), (20, '--')]:
        ax.axvline(x, color='0.4', ls=ls, lw=1.0)
    ax.set_xlabel('mean drag error [%]')
    ax.legend(frameon=False, fontsize=9.5, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'bars_per_family.png'), dpi=300,
                bbox_inches='tight')
    plt.close(fig)

    # per-family parity, with the improvement over H-S
    fams = sorted(tr3['fam'].unique())
    ncol = 6
    nrow = int(np.ceil(len(fams)/ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3*ncol, 2.4*nrow),
                             sharex=True, sharey=True)
    for ax, fam in zip(axes.ravel(), fams):
        g = tr3[tr3['fam'] == fam]
        ax.plot(lims, lims, '-', color='0.3', lw=0.7)
        ax.scatter(g['Cd'], cd_hs[g.index], s=9, alpha=0.5, color=C_HS,
                   edgecolors='none')
        ax.scatter(g['Cd'], cd_tr[g.index], s=9, alpha=0.6, color=C_ME,
                   edgecolors='none')
        d_e = g['e_hs'].mean() - g['e_me'].mean()
        ax.set(xscale='log', yscale='log', xlim=lims, ylim=lims)
        ax.set_title(fam, fontsize=9, pad=2)
        ax.text(0.05, 0.85, f"{g['e_me'].mean():.0f}%"
                f" ({'-' if d_e >= 0 else '+'}{abs(d_e):.0f} vs H-S)",
                fontsize=7.5, transform=ax.transAxes,
                color='#8E4A78')
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[len(fams):]:
        ax.axis('off')
    fig.suptitle(f'{name} (pink) vs Hölzer & Sommerfeld (orange); '
                 'panel note: template error (change vs H-S)',
                 fontsize=12)
    fig.supxlabel(r'measured $C_d$', fontsize=12)
    fig.supylabel(r'predicted $C_d$', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'parity_per_family.png'), dpi=300,
                bbox_inches='tight')
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    tr, kb, tt = load_frames()
    rows = []

    # baseline rows for the comparison table
    cd_hs_tr, _ = hs_pub(tr)
    cd_hs_kb, _ = hs_pub(kb)
    v_hs_tr = invert_hs_pub(tr, tr['X'].values)*tr['nu']/tr[dcol(tr)]
    v_hs_kb = invert_hs_pub(kb, kb['X'].values)*kb['nu']/kb[dcol(kb)]
    v_hs_tt = invert_hs_pub(tt, tt['X'].values)*tt['nu']/tt[dcol(tt)]
    fib = (tt['shape'] != 'sphere').values
    rows.append(dict(template='H-S (as published)',
                     trail_cd=mape(cd_hs_tr, tr['Cd']).mean(),
                     trail_v=mape(v_hs_tr, tr['Average_fall_v']).mean(),
                     kob_cd=mape(cd_hs_kb, kb['Cd']).mean(),
                     kob_v=mape(v_hs_kb, kb['v']).mean(),
                     tatsii_v_fibers=mape(v_hs_tt, tt['v_meas'])[fib].mean(),
                     tatsii_v_spheres=mape(v_hs_tt, tt['v_meas'])[~fib].mean()))
    v_hw = {}
    for tag, d, vcol in (('tr', tr, 'Average_fall_v'), ('kb', kb, 'v'),
                         ('tt', tt, 'v_meas')):
        v_hw[tag] = invert(cd_hw10, d, d['X'].values)*d['nu']/d[dcol(d)]
    rows.append(dict(template='Heymsfield-Westbrook (2010)',
                     trail_cd=mape(cd_hw10(tr, tr['Re'].values),
                                   tr['Cd']).mean(),
                     trail_v=mape(v_hw['tr'], tr['Average_fall_v']).mean(),
                     kob_cd=mape(cd_hw10(kb, kb['Re'].values),
                                 kb['Cd']).mean(),
                     kob_v=mape(v_hw['kb'], kb['v']).mean(),
                     tatsii_v_fibers=mape(v_hw['tt'], tt['v_meas'])[fib].mean(),
                     tatsii_v_spheres=mape(v_hw['tt'],
                                           tt['v_meas'])[~fib].mean()))

    # the v3 law, with its own conventions in portfolio.py
    def cd_v3(d, Re):
        return pf.cd_portfolio_v3(d, Re=Re)
    evaluate_template('v3_incumbent', cd_v3, {'note': 'portfolio.py'},
                      tr, kb, tt, rows)

    print('\n=== fitting templates (TRAIL only) ===')
    for name, fitter in (('hw', fit_hw), ('cg2', fit_cg2),
                         ('skel', fit_skel)):
        print(f'  fitting {name} ...')
        od = os.path.join(OUT, name)
        os.makedirs(od, exist_ok=True)
        cd_fn, exprs = fitter(tr, od)
        evaluate_template(name, cd_fn, exprs, tr, kb, tt, rows)

    print('  fitting slender ...')
    od = os.path.join(OUT, 'slender')
    os.makedirs(od, exist_ok=True)

    def pin(d):
        return np.maximum(cs_hs(d), cs_slender(d))
    cd_fn, exprs = fit_skel(tr, od, pin_cs=pin)
    evaluate_template('slender', cd_fn, exprs, tr, kb, tt, rows)

    comp = pd.DataFrame(rows)
    comp.round(2).to_csv(os.path.join(OUT, 'comparison.csv'), index=False)
    print('\n=== COMPARISON ===')
    print(comp.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
