#!/usr/bin/env python3
"""Slot search of Table S3 at 1800 iterations: PySR searches for
replacements of the H-S inputs Phi_perp and Phi in the scaffold, and
the summary says whether any replacement beats them on BIC (eq. 16).

  rounds A-C (as p1_slot.main --rep all) -> front_gA, front_S, front_gC
  p1_slot.run_pass1b                     -> front_S_pubg (Phi_perp slot)
  p1_slot.run_pass2                      -> front_T      (Phi slot)
  summary below                          -> the three Table S3 rows

p1_slot.OUT is redirected to a folder of its own, so fronts at another
budget are neither overwritten nor picked up by the front cache. The
last step of p1_slot.main (selection over every (S, g) pair, about
3.5 h) is skipped: no table reads it. PySR settings (Table S13) come
from symbolic_regression.make_pysr_model via p1_slot.fit_slot;
vocabulary p1_slot.FULL (12 inputs); all 33 families, all Re. PySR is
multithreaded, so a rerun gives different fronts.

Writes results/p1_slot<TAG>_it1800/all/front_*.csv, timing.csv (wall
clock per PySR call) and paper_tables/slot_search_summary.csv.

    python src/revision/p1_slot_1800.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(P, 'src'))
import p1_hs as H                                          # noqa: E402
import p1_slot as S                                        # noqa: E402
import selection as sel                                    # noqa: E402

ITER = 1800
_TAG = os.environ.get('P1_TAG', '')
S.OUT = os.path.join(P, 'results', 'p1_slot' + _TAG + '_it1800')
O = os.path.join(S.OUT, 'all')
TIMES = []
_fit = S.fit_slot
EMPTY = pd.DataFrame(columns=['equation', 'complexity'])


def identity_pair(x):
    """True when the candidate keeps both Holzer-Sommerfeld inputs."""
    return (x['S'] == S.IDENTITY
            and (x['T'] is None or x['T'] == S.IDENTITY_T))


def timed_fit(train, mask, y, feats, path, iterations, maxsize=20):
    assert iterations == ITER, iterations
    cached = os.path.exists(path)
    t0 = time.time()
    f = _fit(train, mask, y, feats, path, iterations, maxsize)
    if not cached:
        TIMES.append(dict(front=os.path.basename(path), iterations=ITER,
                          wall_s=round(time.time() - t0, 1),
                          rows=int(np.sum(mask)), n_front=len(f),
                          finished=time.strftime('%F %T')))
        pd.DataFrame(TIMES).to_csv(os.path.join(O, 'timing.csv'),
                                   mode='a', header=not os.path.exists(
                                       os.path.join(O, 'timing.csv')),
                                   index=False)
        TIMES.clear()
        print(f'  [{os.path.basename(path)}] {len(f)} expressions, '
              f'{(time.time() - t0)/60:.1f} min', flush=True)
    return f


S.fit_slot = timed_fit


def rounds_abc(train, d, feats):
    """p1_slot.main, rounds A-C, without the final all-pairs
    selection."""
    S0 = S.S_of(S.IDENTITY, train, feats)
    t_, mA = S.newton_mask(train, S0, 1.0)
    nA = int(train.group.nunique())
    fA = S.fit_slot(train, mA, np.log10(np.clip(t_, 1e-12, None)), feats,
                    os.path.join(O, 'front_gA.csv'), ITER)
    cA, _ = S.candidates(train, d, pd.DataFrame(columns=['equation',
                                                         'complexity']),
                         fA, feats)
    bA = S.pick(cA, nA)
    print(f'  round A incumbent g = {bA["g"]} (k={bA["k"]:.0f})',
          flush=True)
    gI = H.on(bA['g'], train, feats)
    S_req, mB = S.S_target(train, gI, bA['kappa'])
    fB = S.fit_slot(train, mB, np.log10(np.clip(S_req, 1e-12, None)),
                    feats, os.path.join(O, 'front_S.csv'), ITER)
    cB, _ = S.candidates(train, d, fB, fA, feats)
    bB = S.pick(cB, nA)
    S1 = S.S_of(bB['S'], train, feats)
    t2, mC = S.newton_mask(train, S1, bB['kappa'])
    print(f'  round C incumbent S = {bB["S"]}', flush=True)
    S.fit_slot(train, mC, np.log10(np.clip(t2, 1e-12, None)), feats,
               os.path.join(O, 'front_gC.csv'), ITER)


def main():
    os.makedirs(O, exist_ok=True)
    print('run settings: ' + ' '.join(f'{k}={v}' for k, v in
                                      H.effective_env().items()))
    feats = S.FULL
    d = H.load().drop(columns=['split'], errors='ignore')
    train = d
    print(f'{len(d)} runs, {d.group.nunique()} particles, '
          f'{d.family.nunique()} families; {len(feats)} inputs',
          flush=True)
    rounds_abc(train, d, feats)
    fB = S.run_pass1b(train, d, O, feats, ITER)
    fT, n = S.run_pass2(train, d, O, feats, ITER)
    gp = S.g_pool(O, train)

    # summary of the three slot experiments, one row each
    rows = []
    for nm, Sf, Tf in (('Phi_perp free', fB, None),
                       ('Phi free', EMPTY, fT),
                       ('both free', fB, fT)):
        c, rej = S.candidates(train, d, Sf, gp, feats, T_front=Tf)
        tot = len(c) + sum(rej.values())
        for x in c:
            x['bic'] = sel.bic(x['mse'], x['k'], n)
        c.sort(key=lambda x: x['bic'])
        pd.DataFrame(c).to_csv(os.path.join(
            O, f'candidates_{nm.replace(" ", "_")}.csv'), index=False)
        b0 = c[0]['bic']
        w = c[0]
        disc = [x for x in c if not identity_pair(x)]
        best = disc[0] if disc else None

        def drag(x):
            return H.mape(S.cd_of(d, x['S'], x['g'], x['kappa'], feats,
                                  T_expr=x['T']), d.Cd.values)

        rows.append(dict(
            experiment=nm, pairs=tot, admissible=len(c),
            rej_sphere=rej['sphere'], rej_monotone=rej['monotone'],
            rej_nonfinite=rej['nonfinite'],
            winner=('H-S inputs retained' if identity_pair(w)
                    else 'DISCOVERED WINS'),
            winner_k=w['k'], winner_drag=round(drag(w), 2),
            winner_S=w['S'], winner_T=w['T'], winner_g=w['g'],
            best_discovered_dBIC=(round(best['bic'] - b0, 1)
                                  if best else np.nan),
            best_discovered_k=(best['k'] if best else np.nan),
            best_discovered_drag=(round(drag(best), 2) if best else np.nan),
            best_discovered_expr=((best['T'] if best['T'] not in
                                   (None, S.IDENTITY_T) else best['S'])
                                  if best else ''),
            best_S=best['S'] if best else '', best_T=best['T'] if best
            else '', best_g=best['g'] if best else '',
            best_kappa=best['kappa'] if best else np.nan))
        r = rows[-1]
        print(f"{nm:14s} pairs {tot:5d} adm {len(c):5d} "
              f"sphere-rej {rej['sphere']:5d} | {r['winner']:20s} "
              f"best disc {r['best_discovered_dBIC']:+} BIC, "
              f"drag {r['best_discovered_drag']}% "
              f"[{str(r['best_discovered_expr'])[:60]}]", flush=True)
    tb = os.path.join(S.OUT, 'paper_tables')
    os.makedirs(tb, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        os.path.join(tb, 'slot_search_summary.csv'), index=False)
    print(f'\n-> {tb}/slot_search_summary.csv', flush=True)


if __name__ == '__main__':
    main()
