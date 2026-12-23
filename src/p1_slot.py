#!/usr/bin/env python3
"""Slot search of Table S3: search the crosswise-sphericity input of the
H-S scaffold as well as the Newton correction.

Eq. (18) keeps Holzer-Sommerfeld's own shape inputs and corrects only the
Newton term:

    Cd = C_S(Phi,Phi_perp)/Re + C_T(Phi)/sqrt(Re)
         + newt(Phi,Phi_perp) * 10^g(shape)

Here the search may also replace Phi_perp by a function S(shape), keeping
the scaffold and both asymptotic limits:

    Phi_perp  ->  S(shape)

S is substituted wherever Phi_perp appears, as 1/sqrt(S) in the Stokes term
and as 1/S in the Newton term. That double appearance separates S from g:
S sets the magnitude through the viscous term, g tilts the Newton asymptote.
The per-particle oracle shows they are not redundant: 10.36 % (g alone),
10.30 % (slot alone), 7.16 % (both).

Re is excluded from both slots, Ga and rho_tilde are not. The slots multiply
fixed powers of Re: if S contained Re^p, the Stokes term would scale as
Re^-(1+p/2) and the Newton term as Re^-p, breaking both limits and the
monotonicity of Cd*Re^2 that keeps the fall-speed inversion single-valued.
Ga and rho_tilde carry no such power; they enter the vocabulary through
I_star_dyn = rho_tilde * I*_stl * (d_eq/D)^5 and W = I_star_dyn*Ga^1.4.
In the g-only search they were offered in all 20 folds and selected in none
(W admissible 12/20, I_star_dyn 0/20); they are offered again for the slot.

main() holds Phi = sphericity fixed and searches S and g; Phi enters three
terms nonlinearly, and freeing it too would destabilise the alternation.
run_pass2 frees Phi separately. The paper's fronts are the 1800-iteration
ones of src/revision/p1_slot_1800.py, which calls these functions.

Output -> results/p1_slot<TAG>/
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_hs as H
import p1_refit as RF
import selection as sel
import symbolic_regression as sr
from remediation_fits import cs_theory_v2

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P1_TAG suffixes the result folders, so a convention variant (e.g.
# TRAIL_AP=area_ratio) cannot overwrite the baseline run.
_TAG = os.environ.get('P1_TAG', '')

OUT = os.path.join(P, 'results', 'p1_slot' + _TAG)
SRC = os.path.join(P, 'results', 'p1' + _TAG)

# The g vocabulary plus sphericity. p1_hs.FULL has crosswise_sph but not
# sphericity; each slot searches a substitute for one of the two, so both
# must be available, or "H-S's variable was already right" cannot be
# expressed. Re stays out (see module docstring).
FULL = list(H.FULL) + ['sphericity']
FULL_T = FULL
# Both slots are searched in log10 units and consumed as 10^expr, as g
# is in p1_hs. S enters as 1/sqrt(S), so it must be positive for any
# expression the search returns; in linear units the search hands back
# negative values and every candidate fails in sqrt().
LN10 = float(np.log(10.0))
IDENTITY = f'log(crosswise_sph) / {LN10!r}'     # = log10(Phi_perp)
# run_pass2 also frees the sphericity slot. Phi needs a tighter guard than
# Phi_perp: the Newton coefficient contains (-log10 Phi)^0.2, which is
# complex for Phi > 1, so the slot must land in (0, 1]. Clipping the
# log10 exponent to [-3, 0] enforces it. Measured sphericity is
# 0.153-0.9998, i.e. already inside, so the identity is unaffected.
IDENTITY_T = f'log(sphericity) / {LN10!r}'      # = log10(Phi)


# The scaffold, with Phi_perp replaced by an arbitrary S
def parts(d, S, T=None):
    """H-S coefficients with the crosswise-sphericity slot filled by S
    and (pass 2) the sphericity slot filled by T.

    Identical to p1_hs.parts when S = d['crosswise_sph'] and
    T = d['sphericity'].
    """
    Dq = d['D'].values/d['d_eq'].values
    conv = d['cd_deq_to_exp'].values
    phi = d['sphericity'].values if T is None else np.asarray(T, float)
    S = np.asarray(S, float)
    cs_hs = conv*Dq*(8/np.sqrt(S) + 16/np.sqrt(phi))
    ct = conv*np.sqrt(Dq)*3.0/phi**0.75
    newt = (0.42*10**(0.4*(-np.log10(phi))**0.2)/S)*conv
    w = H.gate(d)
    blend = np.asarray(cs_theory_v2(d), float)
    with np.errstate(all='ignore'):
        sl = np.where(w > 1e-6,
                      cs_hs + (blend - cs_hs)/np.clip(w, 1e-6, None),
                      cs_hs)
    return cs_hs, ct, newt, w, sl


def assemble(d, S, g, kappa, Re=None, T=None):
    cs_hs, ct, newt, w, sl = parts(d, S, T)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    R = d['Re'].values if Re is None else Re
    return cs/R + ct/np.sqrt(R) + newt*10.0**np.clip(g, -3, 3)


def _ev(expr, d, feats):
    """Evaluate a slot expression. The env always carries sphericity
    so the Phi identity is expressible, even when the search vocabulary
    did not include it."""
    ex = list(dict.fromkeys(list(feats) + ['sphericity']))
    return H.on(expr, d, ex)


def S_of(S_expr, d, feats):
    """The slot value: searched in log10, consumed as 10^expr so that
    S > 0 by construction."""
    return 10.0**np.clip(_ev(S_expr, d, feats), -3, 3)


def T_of(T_expr, d, feats):
    """The sphericity slot: clipped to (0, 1], which the Newton
    coefficient (-log10 Phi)^0.2 requires to stay real."""
    if T_expr is None:
        return None
    return 10.0**np.clip(_ev(T_expr, d, feats), -3, 0)


def cd_of(d, S_expr, g_expr, kappa, feats, Re=None, T_expr=None):
    S = S_of(S_expr, d, feats)
    g = _ev(g_expr, d, feats)
    return assemble(d, S, g, kappa, Re=Re, T=T_of(T_expr, d, feats))


def speed(d, S_expr, g_expr, kappa, feats, T_expr=None):
    S = S_of(S_expr, d, feats)
    g = _ev(g_expr, d, feats)
    cs_hs, ct, newt, w, sl = parts(d, S, T_of(T_expr, d, feats))
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    NG = newt*10.0**np.clip(g, -3, 3)
    X = d['X'].values
    lo, hi = np.full(len(X), 1e-4), np.full(len(X), 1e7)
    for _ in range(80):
        m = np.sqrt(lo*hi)
        f = cs*m + ct*m**1.5 + NG*m*m - X
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return np.sqrt(lo*hi)*d['nu'].values/d['D'].values


# Slot targets: what each search has to reproduce
def g_target(d, S, kappa, T=None):
    """10^g = (Cd - cs/Re - ct/sqrt(Re)) / newt, given the slot."""
    cs_hs, ct, newt, w, sl = parts(d, S, T)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    R = d['Re'].values
    with np.errstate(all='ignore'):
        t = (d['Cd'].values - cs/R - ct/np.sqrt(R))/newt
    return t, np.isfinite(t) & (t > 0)


def T_target(d, S, g, kappa, lo=1e-3, hi=1.0, n=90):
    """The sphericity T that makes the scaffold hit the measured Cd.

    Cd decreases in T in all three terms it touches (16/sqrt(T),
    3/T^0.75, and 0.42*10^(0.4(-log10 T)^0.2)), so bisection in log T
    is safe. Bracketed in (0, 1] for the same domain reason as T_of.
    """
    g = np.asarray(g, float)*np.ones(len(d))
    a = np.full(len(d), lo)
    b = np.full(len(d), hi)
    meas = d['Cd'].values
    for _ in range(n):
        m = np.sqrt(a*b)
        with np.errstate(all='ignore'):
            f = assemble(d, S, g, kappa, T=m) - meas
        a = np.where(f > 0, m, a)
        b = np.where(f > 0, b, m)
    T = np.sqrt(a*b)
    ok = np.isfinite(T) & (T > lo*1.01) & (T < hi*0.999)
    return T, ok


def S_target(d, g, kappa, lo=1e-3, hi=1e2, n=90):
    """The S that makes the scaffold hit the measured Cd, per run.

    Cd is strictly decreasing in S (the slot enters as 1/sqrt(S) and
    1/S), so a bisection in log S is safe and needs no derivative.
    """
    g = np.asarray(g, float)*np.ones(len(d))
    a = np.full(len(d), lo)
    b = np.full(len(d), hi)
    meas = d['Cd'].values
    for _ in range(n):
        m = np.sqrt(a*b)
        with np.errstate(all='ignore'):
            f = assemble(d, m, g, kappa) - meas
        # f decreasing in S: if f > 0 the trial S is too small
        a = np.where(f > 0, m, a)
        b = np.where(f > 0, b, m)
    S = np.sqrt(a*b)
    ok = np.isfinite(S) & (S > lo*1.01) & (S < hi*0.99)
    return S, ok


# One PySR fit for one slot
def fit_slot(train, mask, y, feats, path, iterations, maxsize=20):
    # Fronts are cached on disk; record the vocabulary they were searched
    # under, or adding a feature would silently reuse fronts without it.
    key = path + '.feats'
    if os.path.exists(path):
        was = open(key).read().split() if os.path.exists(key) else None
        if was != list(feats):
            raise SystemExit(
                f'{os.path.basename(path)} was searched under {was}, '
                f'but this run asks for {list(feats)}. Delete it to '
                f're-search.')
        return pd.read_csv(path)
    m = sr.make_pysr_model(niterations=iterations, populations=48,
                           maxsize=maxsize, parsimony=0.01,
                           timeout_in_seconds=3600)
    m.fit(train.loc[mask, feats].values, y[mask], variable_names=feats)
    m.equations_.to_csv(path, index=False)
    open(key, 'w').write(' '.join(feats))
    return m.equations_


def _front_exprs(front, cap):
    """Shortest-first unique expressions from a Pareto front."""
    f = front.sort_values('complexity')
    out = []
    for _, r in f.iterrows():
        e = str(r['equation'])
        if e not in [o[0] for o in out]:
            out.append((e, float(r['complexity'])))
        if len(out) >= cap:
            break
    return out


# Admissibility and BIC over pairs of slots
def _equal_treatment(Se, ge, Te, train, kap, feats, sphere_row):
    """Give a slot candidate the refit the winner gets (see p1_refit).

    p1_final.fit refits the constants of eq. (18) under a barrier that
    holds delta(sphere) inside the admissible window; candidates are
    screened after the same refit.

    Every fitted constant of the triple is refit jointly; the barrier
    target is g at the sphere row, exactly as in p1_final. S and T are
    included because their value at unit descriptors also moves the
    sphere limit. Admissibility still decides afterwards: the barrier
    only points the fit the right way.
    """
    from scipy.optimize import least_squares
    # The incumbent slots carry no fitted constants. Their only literal
    # is ln(10) in log(x)/ln(10); refitting it replaces H-S's input with a
    # rescaled copy (e.g. log(crosswise_sph)/1.9495) that then passes as
    # a discovery. So the identity slots are not templatised.
    tS, pS = ((Se, []) if Se == IDENTITY else RF.templatise(Se))
    tg, pg = RF.templatise(ge)
    tT, pT = ((Te, []) if Te in (None, IDENTITY_T)
              else RF.templatise(Te))
    if Te is None:
        tT = None
    start = list(pS) + list(pg) + list(pT)
    if not start:
        return Se, ge, Te
    nS, ng = len(pS), len(pg)
    import p1_final as F                   # local: avoids a cycle
    lo, hi = F.SPHERE_WINDOW               # the window p1_final uses

    def split(p):
        # a protected slot has no placeholders, so fill() returns it
        # unchanged and its parameter slice is empty
        return (RF.fill(tS, p[:nS]), RF.fill(tg, p[nS:nS + ng]),
                RF.fill(tT, p[nS + ng:]) if tT is not None else None)

    y = np.log10(train.Cd.values)
    fam = train.family.values
    uf = np.unique(fam)

    def resid(p):
        S1, g1, T1 = split(p)
        with np.errstate(all='ignore'):
            try:
                cd = cd_of(train, S1, g1, kap, feats, T_expr=T1)
            except Exception:                            # noqa: BLE001
                return np.full(len(uf) + 1, 10.0)
            r = np.log10(np.clip(cd, 1e-12, None)) - y
        r = np.nan_to_num(r, nan=10.0, posinf=10.0, neginf=10.0)
        out = [r[fam == f].mean() for f in uf]
        pen = 0.0
        with np.errstate(all='ignore'):
            try:
                ds = float(np.atleast_1d(_ev(g1, sphere_row, feats))[0])
                pen = RF.BARRIER_WEIGHT*max(0.0, lo - ds, ds - hi)
            except Exception:                            # noqa: BLE001
                pen = 0.0
        out.append(pen)
        return np.array(out, float)

    try:
        return split(least_squares(resid, start, max_nfev=600).x)
    except Exception:                                    # noqa: BLE001
        return Se, ge, Te


def candidates(train, d, S_front, g_front, feats, cap=14, T_front=None):
    """Every (S, g) pair that passes admissibility, with its BIC MSE.

    Complexity is the sum of the two slot complexities, so a two-slot
    law is charged for both and stays comparable with eq. (18) under the
    same BIC (eq. 15).
    """
    fib = train[H.gate(train) > 0.5]
    ks = np.linspace(0.0, 1.0, 101)
    grid = np.logspace(np.log10(train.Re.min()),
                       np.log10(train.Re.max()), 60)
    sre = np.logspace(-1, 4, 40)
    sphere_row = sel.sphere_row(
        d[d.family.str.endswith(':sphere')])
    gv = train.group.values
    units = train.group.unique()

    S_list = [(IDENTITY, 1.0)] + _front_exprs(S_front, cap)
    g_list = [('0.0', 1.0)] + _front_exprs(g_front, cap)
    # T_front None: the sphericity slot stays H-S's own input and is
    # charged no complexity.
    T_list = ([(None, 0.0)] if T_front is None
              else [(IDENTITY_T, 1.0)] + _front_exprs(T_front, cap))
    cands, rej = [], dict(nonfinite=0, monotone=0, sphere=0)
    for Se, Sk in S_list:
      for Te, Tk in T_list:
        for ge, gk in g_list:
            try:
                if len(fib):
                    err = [H.mape(cd_of(fib, Se, ge, k, feats, T_expr=Te),
                                  fib.Cd.values) for k in ks]
                    kap = float(ks[int(np.argmin(err))])
                else:
                    kap = 1.0
                S1, g1, T1 = Se, ge, Te
                if RF.enabled():
                    # fresh names: Se and Te are the enclosing loops'
                    # variables, and rebinding them would carry this
                    # candidate's refit into the next g iteration
                    S1, g1, T1 = _equal_treatment(
                        Se, ge, Te, train, kap, feats, sphere_row)
                cd = cd_of(train, S1, g1, kap, feats, T_expr=T1)
                if not np.all(np.isfinite(cd)) or np.any(cd <= 0):
                    rej['nonfinite'] += 1
                    continue
                if not sel.monotone_over_grid(
                        lambda R: cd_of(train, S1, g1, kap, feats, Re=R,
                                        T_expr=T1), grid):
                    rej['monotone'] += 1
                    continue
                ok, dev = sel.sphere_admissible(
                    lambda R: cd_of(sphere_row, S1, g1, kap, feats, Re=R,
                                    T_expr=T1), sre, tol=sel.SPHERE_TOL)
                if not ok:
                    rej['sphere'] += 1
                    continue
                res = (np.log10(cd) - np.log10(train.Cd.values))**2
                cands.append(dict(
                    mse=float(np.mean([res[gv == u].mean() for u in units])),
                    k=Sk + gk + Tk, S=S1, g=g1, T=T1,
                    S_searched=Se, g_searched=ge, T_searched=Te,
                    k_S=Sk, k_g=gk, k_T=Tk, kappa=kap,
                    sphere_dev=round(float(dev), 3)))
            except Exception:                            # noqa: BLE001
                rej['nonfinite'] += 1
    return cands, rej


# The alternating search
def newton_mask(train, S, kappa, T=None):
    """Rows where the Newton term carries enough of the drag for its
    correction to be identifiable - the same rule p1_hs uses."""
    cs_hs, ct, newt, w, sl = parts(train, S, T)
    cs = (1 - kappa*w)*cs_hs + kappa*w*sl
    R = train.Re.values
    base = cs/R + ct/np.sqrt(R)
    with np.errstate(all='ignore'):
        t = (train.Cd.values - base)/newt
    share = newt/(base + newt)
    return t, np.isfinite(t) & (t > 0.05) & (share > 0.3)


def pick(cands, n_units):
    """Minimum BIC over the admissible (S, g) pairs."""
    if not cands:
        return None
    for c in cands:
        c['bic'] = sel.bic(c['mse'], c['k'], n_units)
    return sorted(cands, key=lambda c: c['bic'])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rep', default='all',
                    help="fold index, or 'all' for the screening run")
    ap.add_argument('--summary', action='store_true')
    # The paper's fronts used 1800 (src/revision/p1_slot_1800.py).
    ap.add_argument('--iterations', type=int, default=1800)
    a = ap.parse_args()
    feats = FULL
    os.makedirs(OUT, exist_ok=True)

    if a.summary:
        import glob
        rows = [pd.read_csv(p) for p in
                sorted(glob.glob(os.path.join(OUT, 'rep*', 'scores.csv')))]
        if not rows:
            sys.exit('no folds yet')
        t = pd.concat(rows, ignore_index=True)
        t.to_csv(os.path.join(OUT, 'cv_summary.csv'), index=False)
        h = t[t.subset == 'held-out families']
        print(f'TWO-SLOT CV ({h.rep.nunique()} reps, held-out FAMILIES)')
        print(f'  drag  {h.drag.mean():5.2f} +/- {h.drag.std():.2f} %')
        print(f'  speed {h.speed.mean():5.2f} +/- {h.speed.std():.2f} %')
        print('\nper fold:')
        print(h[['rep', 'drag', 'speed', 'complexity', 'kappa',
                 'S', 'g']].to_string(index=False))
        return

    allrep = a.rep == 'all'
    d = H.load(None if allrep else int(a.rep))
    tag = 'all' if allrep else f'rep{int(a.rep)}'
    train = d if allrep else d[d.split == 'train']
    o = os.path.join(OUT, tag)
    os.makedirs(o, exist_ok=True)
    print(f'[{tag}] train {len(train)} runs / '
          f'{train.group.nunique()} particles / '
          f'{train.family.nunique()} families')

    # Round A: slot at the H-S default, search g
    S0 = S_of(IDENTITY, train, feats)
    t_, mA = newton_mask(train, S0, 1.0)
    # n counts the sample the residual is averaged over: every
    # training particle, not only the Newton-fit mask.
    nA = int(train.group.nunique())
    print(f'  round A  g | S=Phi_perp : Newton fit on {int(mA.sum())} '
          f'rows / {nA} particles')
    fA = fit_slot(train, mA, np.log10(np.clip(t_, 1e-12, None)), feats,
                  os.path.join(o, 'front_gA.csv'), a.iterations)
    cA, rA = candidates(train, d, pd.DataFrame(columns=['equation',
                                                        'complexity']),
                        fA, feats)
    bA = pick(cA, nA)
    print(f'    rejected {rA};  incumbent g = {bA["g"]}  '
          f'(k={bA["k"]:.0f}, kappa={bA["kappa"]:.2f})')

    # Round B: freeze g, search the slot
    gI = H.on(bA['g'], train, feats)
    S_req, mB = S_target(train, gI, bA['kappa'])
    print(f'  round B  S | g fixed    : slot fit on {int(mB.sum())} '
          f'rows / {int(train.loc[mB, "group"].nunique())} particles; '
          f'required S median {np.median(S_req[mB]):.3f}, '
          f'sd(log) {np.std(np.log(S_req[mB])):.3f}')
    fB = fit_slot(train, mB, np.log10(np.clip(S_req, 1e-12, None)), feats,
                  os.path.join(o, 'front_S.csv'), a.iterations)

    # Round C: freeze the slot, re-search g
    cB, rB = candidates(train, d, fB, fA, feats)
    bB = pick(cB, nA)
    S1 = S_of(bB['S'], train, feats)
    t2, mC = newton_mask(train, S1, bB['kappa'])
    nC = int(train.loc[mC, 'group'].nunique())
    print(f'  round C  g | S searched : incumbent S = {bB["S"]}; '
          f'Newton fit on {int(mC.sum())} rows / {nC} particles')
    fC = fit_slot(train, mC, np.log10(np.clip(t2, 1e-12, None)), feats,
                  os.path.join(o, 'front_gC.csv'), a.iterations)

    # Final selection over every (S, g) pair
    g_all = pd.concat([fA, fC], ignore_index=True)
    cands, rej = candidates(train, d, fB, g_all, feats)
    if not cands:
        sys.exit(f'[{tag}] no admissible (S, g) pair')
    best = pick(cands, nA)
    pd.DataFrame(cands).sort_values('bic').to_csv(
        os.path.join(o, 'candidates.csv'), index=False)
    print(f'\n  SELECTED  S = {best["S"]}')
    print(f'            g = {best["g"]}')
    print(f'            k = {best["k"]:.0f} (S {best["k_S"]:.0f} + '
          f'g {best["k_g"]:.0f}), kappa = {best["kappa"]:.3f}, '
          f'sphere dev {best["sphere_dev"]:.3f}')
    print(f'  rejected: {rej}')

    # Scores
    rows = []
    subsets = [('training', train)]
    if not allrep:
        te = d[d.split == 'test']
        subsets += [('held-out families', te)]
        for c in ('TRAIL', 'Kobschall', 'Tatsii'):
            s = te[te.campaign == c]
            if len(s):
                subsets.append((f'held-out {c}', s))
    subsets.append(('spheres (all)', d[d.family.str.endswith(':sphere')]))
    for lab, s in subsets:
        if not len(s):
            continue
        cd = cd_of(s, best['S'], best['g'], best['kappa'], feats)
        v = speed(s, best['S'], best['g'], best['kappa'], feats)
        rows.append(dict(rep=(-1 if allrep else int(a.rep)), subset=lab,
                         n=len(s), drag=round(H.mape(cd, s.Cd.values), 2),
                         speed=round(H.mape(v, s.v.values), 2),
                         complexity=best['k'], kappa=best['kappa'],
                         S=best['S'], g=best['g']))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(o, 'scores.csv'), index=False)
    json.dump({k: best[k] for k in
               ('S', 'g', 'k', 'k_S', 'k_g', 'kappa', 'mse', 'bic',
                'sphere_dev')},
              open(os.path.join(o, 'selection.json'), 'w'), indent=1)
    print()
    print(t[['subset', 'n', 'drag', 'speed']].to_string(index=False))

    # eq. (18) on the same rows, for reference
    import p1_final as F
    p = F.fit(train)
    print('\n  published one-slot law, same rows:')
    for lab, s in subsets:
        if not len(s):
            continue
        print(f'    {lab:22s} drag {H.mape(F.drag(s, p), s.Cd.values):6.2f} %'
              f'   speed {H.mape(F.speed(s, p), s.v.values):6.2f} %')


if __name__ == '__main__':
    main()


# Further modes: pass 1b (slot against the g of eq. 18) and pass 2 (Phi)
def v2_final_g(train):
    """The Newton correction of eq. (18), delta = a^CSF + b with b < 0,
    refitted on train and returned as a searchable expression with its
    complexity.

    Added to every g pool. Round A's front is one stochastic PySR draw
    and need not contain a^CSF + b; freezing a worse g would distort the
    slot target the next round inverts for. BIC still chooses (on the
    all-data pool it picked a^CSF + b over round A's c/CSF by dBIC 3.05).
    """
    import p1_final as F
    p = F.fit(train)
    return '%.12g ** CSF + (%.12g)' % (float(abs(p[0])), float(p[1])), 5.0


def g_pool(o, train, extra=()):
    """Every g candidate: round A's front, round C's if present, and
    the g of eq. (18)."""
    fr = [pd.read_csv(os.path.join(o, f)) for f in
          ('front_gA.csv', 'front_gC.csv')
          if os.path.exists(os.path.join(o, f))]
    ge, gk = v2_final_g(train)
    fr.append(pd.DataFrame([dict(complexity=gk, equation=ge)]))
    for f in extra:
        if os.path.exists(f):
            fr.append(pd.read_csv(f))
    return pd.concat(fr, ignore_index=True)


def run_pass1b(train, d, o, feats, iterations):
    """Re-derive the slot target with the g of eq. (18) frozen, then
    search the slot again. Re-scoring the pass-1 front against a
    stronger g tests the candidates; only a new search tests the search.
    """
    ge, _ = v2_final_g(train)
    gI = _ev(ge, train, feats)
    S_req, m = S_target(train, gI, 1.0)
    print(f'  [1b] slot | v2-final g : {int(m.sum())} rows / '
          f'{int(train.loc[m, "group"].nunique())} particles; '
          f'required S median {np.median(S_req[m]):.3f}, '
          f'sd(log) {np.std(np.log(S_req[m])):.3f}')
    fS = fit_slot(train, m, np.log10(np.clip(S_req, 1e-12, None)), feats,
                  os.path.join(o, 'front_S_pubg.csv'), iterations)
    return fS


def run_pass2(train, d, o, feats, iterations):
    """Free the sphericity slot, with Phi_perp held at the H-S value
    (pass 1's verdict) and the g pool containing the g of eq. (18)."""
    gp = g_pool(o, train)
    cands, _ = candidates(train, d,
                          pd.DataFrame(columns=['equation', 'complexity']),
                          gp, feats)
    S0 = S_of(IDENTITY, train, feats)
    _, mA = newton_mask(train, S0, 1.0)
    # n counts the sample the residual is averaged over: every
    # training particle, not only the Newton-fit mask.
    n = int(train.group.nunique())
    b = pick(cands, n)
    print(f'  [2] incumbent g = {b["g"][:60]}  (k={b["k"]:.0f})')
    gI = _ev(b['g'], train, feats)
    T_req, m = T_target(train, S0, gI, b['kappa'])
    print(f'  [2] Phi slot : {int(m.sum())} rows / '
          f'{int(train.loc[m, "group"].nunique())} particles; '
          f'required Phi median {np.median(T_req[m]):.4f}, '
          f'sd(log) {np.std(np.log(T_req[m])):.3f}')
    fT = fit_slot(train, m, np.log10(np.clip(T_req, 1e-12, None)),
                  FULL_T, os.path.join(o, 'front_T.csv'), iterations)
    return fT, n
