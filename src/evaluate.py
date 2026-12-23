#!/usr/bin/env python3
"""Error metrics, diagnostic plots, leave-one-shape-out refits and physical
sanity checks, used by template_search.py.

An overall error can hide failure on one shape family, so evaluations are
also broken down per particle type. MAPE (eq. 18) is the headline number.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJECT, 'results')

# Okabe-Ito colorblind-safe palette, fixed category order (never cycled).
# Color + marker double-encoding: classes stay separable in grayscale.
CATEGORY_COLORS = {
    'Plate-like': '#0072B2',    # blue
    'Column-like': '#E69F00',   # orange
    'Rosettes': '#D55E00',      # red (vermillion)
    'Aggregates': '#009E73',    # green
}
CATEGORY_MARKERS = {
    'Plate-like': 'o',
    'Column-like': 's',
    'Rosettes': '^',
    'Aggregates': 'D',
}


# Metrics

def metrics(y_true, y_pred):
    """Error metrics. Cd and v span decades and the errors are
    multiplicative, so the headline metrics are relative: MAPE, MedAPE
    (its median, less sensitive to outliers), and R2_log (on log10
    values; the linear-space R2 is dominated by the few largest rows).
    MAE/RMSE are in absolute units, carry the same large-value bias, and
    are not used in the paper tables."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    resid = y_pred - y_true
    ss_res = np.sum(resid**2)
    ss_tot = np.sum((y_true - y_true.mean())**2)
    ok = (y_true > 0) & (y_pred > 0)
    if ok.sum() > 2:
        lt, lp = np.log10(y_true[ok]), np.log10(y_pred[ok])
        ssr = np.sum((lp - lt)**2)
        sst = np.sum((lt - lt.mean())**2)
        r2_log = float(1.0 - ssr / sst) if sst > 0 else np.nan
    else:
        r2_log = np.nan
    return {
        'MAE': float(np.mean(np.abs(resid))),
        'RMSE': float(np.sqrt(np.mean(resid**2))),
        'R2': float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        'R2_log': r2_log,
        'MAPE_%': float(100.0 * np.mean(np.abs(resid / y_true))),
        'MedAPE_%': float(100.0 * np.median(np.abs(resid / y_true))),
    }


def metrics_per_type(df, true_col='Cd', pred_col='Cd_pred',
                     group_col='Particle'):
    """Per-shape-type metric table, sorted worst-first by MAPE."""
    rows = []
    for name, g in df.groupby(group_col):
        m = metrics(g[true_col], g[pred_col])
        m[group_col] = name
        m['n'] = len(g)
        rows.append(m)
    out = pd.DataFrame(rows).set_index(group_col)
    return out.sort_values('MAPE_%', ascending=False)


# Plots

def parity_plot(df, true_col='Cd', pred_col='Cd_pred', title='',
                fname='parity_Cd.png', quantity='C_d'):
    """Predicted vs measured, log-log, colored by shape category,
    with ±30% envelope (the usual acceptability band for drag laws)
    and an RMSE/MAPE annotation."""
    fig, ax = plt.subplots(figsize=(6.5, 6))
    lims = [min(df[true_col].min(), df[pred_col].min()) * 0.8,
            max(df[true_col].max(), df[pred_col].max()) * 1.2]
    ax.plot(lims, lims, '-', color='0.3', lw=1, zorder=1)
    ax.fill_between(lims, [l * 0.7 for l in lims], [l * 1.3 for l in lims],
                    color='0.85', zorder=0, label='±30%')
    for cat, color in CATEGORY_COLORS.items():
        g = df[df['category'] == cat]
        if len(g):
            ax.scatter(g[true_col], g[pred_col], s=30, alpha=0.65,
                       color=color, marker=CATEGORY_MARKERS[cat],
                       label=cat, edgecolors='none', zorder=2)
    ax.set(xscale='log', yscale='log', xlim=lims, ylim=lims,
           xlabel=f'measured ${quantity}$', ylabel=f'predicted ${quantity}$',
           title=title)
    ax.legend(frameon=False, fontsize=9)
    m = metrics(df[true_col], df[pred_col])
    ax.text(0.97, 0.03,
            f"RMSE = {m['RMSE']:.3g}\nMAPE = {m['MAPE_%']:.1f}%",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8,
                      edgecolor='0.7'))
    ax.set_aspect('equal')
    fig.tight_layout()
    path = os.path.join(RESULTS, fname)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def cd_re_curves(df, predict_fn, particles, fname='cd_re_curves.png'):
    """Measured points + predicted Cd(Re) curve for selected shapes.

    predict_fn(re_array, row) must return Cd using the row's shape
    descriptors with Re swept over the experimental range.
    """
    n = len(particles)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, part in zip(axes, particles):
        g = df[df['Particle'] == part]
        cat = g['category'].iloc[0] if len(g) else 'Plate-like'
        color = CATEGORY_COLORS.get(cat, '0.2')
        ax.scatter(g['Re'], g['Cd'], s=26, color=color, alpha=0.7,
                   marker=CATEGORY_MARKERS.get(cat, 'o'), label='exp')
        if len(g):
            re_sweep = np.logspace(np.log10(g['Re'].min()),
                                   np.log10(g['Re'].max()), 100)
            ax.plot(re_sweep, predict_fn(re_sweep, g.iloc[0]),
                    '-', color='0.2', lw=1.5, label='formula')
        ax.set(xscale='log', yscale='log', xlabel='Re', title=part)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel('$C_d$')
    fig.tight_layout()
    path = os.path.join(RESULTS, fname)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def pareto_front_plot(model, fname='pareto_front.png'):
    """Accuracy-vs-complexity front from a fitted PySRRegressor.
    Choose the formula at the elbow: where added complexity stops paying."""
    eqs = model.equations_
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(eqs['complexity'], eqs['loss'], 'o-', color='#0072B2', ms=5)
    best = eqs.loc[eqs['score'].idxmax()]
    ax.scatter([best['complexity']], [best['loss']], s=90, zorder=3,
               facecolors='none', edgecolors='#D55E00', lw=2,
               label=f"best score (complexity {int(best['complexity'])})")
    ax.set(yscale='log', xlabel='formula complexity (nodes)',
           ylabel='loss (MSE)', title='Pareto front')
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path = os.path.join(RESULTS, fname)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def error_by_type_plot(per_type, fname='error_by_type.png'):
    """Horizontal MAPE bar chart per particle type, worst on top."""
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(per_type) + 1))
    ax.barh(per_type.index[::-1], per_type['MAPE_%'][::-1],
            color='#0072B2', height=0.7)
    ax.set_xlabel('MAPE [%]')
    ax.axvline(30, color='0.4', lw=1, ls='--')
    fig.tight_layout()
    path = os.path.join(RESULTS, fname)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# Cross-validation

def cv_option_a(df, true_col='Cd', pred_col='Cd_pred'):
    """Per-shape MAPE on training predictions. Not a cross-validation, but
    shows at once which shapes the formula fails on."""
    return metrics_per_type(df, true_col, pred_col)


def cv_option_b(df, form_fn, p0, features, target_col='Cd',
                group_col='Particle', log_target=False):
    """Leave-one-shape-out with a fixed functional form; only the
    constants are refitted per fold, so it tests whether the structure
    generalizes to unseen shapes.

    Args:
        form_fn: f(X, *params) -> target, X shape (n, n_features)
        p0: initial parameter guess (from the PySR formula constants)
    """
    from scipy.optimize import curve_fit

    rows = []
    for shape in df[group_col].unique():
        train = df[df[group_col] != shape]
        test = df[df[group_col] == shape]
        y_train = train[target_col].values
        y_test = test[target_col].values
        if log_target:
            y_train = np.log10(y_train)
        try:
            popt, _ = curve_fit(form_fn, train[features].values, y_train,
                                p0=p0, maxfev=20000)
            pred = form_fn(test[features].values, *popt)
            if log_target:
                pred = 10.0**pred
            m = metrics(y_test, pred)
        except Exception as exc:
            m = {'MAE': np.nan, 'RMSE': np.nan, 'R2': np.nan,
                 'MAPE_%': np.nan}
            print(f"  fold {shape}: fit failed ({exc})")
        m[group_col] = shape
        m['n_test'] = len(test)
        rows.append(m)
    return pd.DataFrame(rows).set_index(group_col).sort_values(
        'MAPE_%', ascending=False)


# Physical sanity checks

def sanity_checks(cd_fn, re_range=(3.0, 2000.0), verbose=True):
    """Probe cd_fn(Re, W, epsilon, CSF, Phi, Phi_perp) on synthetic grids.
    Wrap fitted laws with the adapters in portfolio.cd_synthetic.

    1. Cd decreases with Re at low Re.
    2. Stokes scaling: Cd*Re constant to 5% between Re 1e-4 and 1e-3.
    3. Newton regime: |dlogCd/dlogRe| < 0.5 at high Re.
    4. Porosity: Cd increases with epsilon at fixed Re.
    5. Near-sphere limit (eps→0, CSF→1, Phi=Phi_perp=1): within a
       factor ~2 of Clift-Gauvin.
    """
    from drag_correlations import cd_sphere_clift_gauvin

    results = {}
    W, eps, csf, Phi, Pp = 30.0, 0.5, 0.1, 0.5, 0.9  # mid-range particle

    re_low = np.logspace(np.log10(re_range[0]), 1.3, 20)
    cd_low = cd_fn(re_low, W, eps, csf, Phi, Pp)
    results['cd_decreasing_low_re'] = bool(np.all(np.diff(cd_low) < 0))

    cdre = [float(cd_fn(np.array([r]), W, eps, csf, Phi, Pp)[0])*r
            for r in (1e-4, 1e-3)]
    results['stokes_cdre_const'] = bool(abs(cdre[1]/cdre[0]-1) < 0.05)

    re_high = np.logspace(2.8, np.log10(re_range[1]), 20)
    cd_high = cd_fn(re_high, W, eps, csf, Phi, Pp)
    slope = np.diff(np.log(cd_high)) / np.diff(np.log(re_high))
    results['newton_plateau'] = bool(np.all(np.abs(slope) < 0.5))

    eps_sweep = np.linspace(0.05, 0.8, 20)
    cd_eps = np.array([float(cd_fn(np.array([200.0]), W, e, csf,
                                   Phi, Pp)[0]) for e in eps_sweep])
    results['cd_increases_with_epsilon'] = bool(np.all(np.diff(cd_eps) > 0))

    re_mid = np.logspace(1, 3, 10)
    cd_sphere_like = cd_fn(re_mid, 1e-3, 1e-3, 1.0, 1.0, 1.0)
    ratio = cd_sphere_like / cd_sphere_clift_gauvin(re_mid)
    results['sphere_limit_ratio_range'] = (round(float(ratio.min()), 2),
                                           round(float(ratio.max()), 2))
    results['sphere_limit_ok'] = bool((ratio.min() > 0.5)
                                      and (ratio.max() < 2.0))
    if verbose:
        for k, v in results.items():
            print(f"  {k}: {v}")
    return results
