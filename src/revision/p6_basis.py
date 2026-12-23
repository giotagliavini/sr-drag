#!/usr/bin/env python3
"""Held-out error basis shared by the revised figures, built on
p1_heldout.build() (the source of Table 3), so the refit and the folds
are not re-implemented here.

Every printed error is held-out: per repetition, the MAPE over the runs
of the families it held out, then the mean over repetitions. The plotted
SR-3D prediction of a run is the mean, over the repetitions that held its
family out, of eq. (18) refitted on that repetition's training families.

    from p6_basis import basis
    B = basis()
    B.mape('SR-3D, equation (1)', B.m_trail)     -> (mean, sd, n_reps)
    B.pred('SR-3D, equation (1)')                -> (cd, v, n_held) per run

The key 'SR-3D, equation (1)' is the row name p1_heldout uses for eq. (18).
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
import p1_hs as H                                        # noqa: E402
import p1_heldout as HO                                  # noqa: E402

# short names for the rows p1_heldout produces
NAME = {'SR-3D, search procedure': 'SR-3D, search procedure',
        'SR-3D, equation (1)': 'SR-3D',
        'Holzer & Sommerfeld (2008)': 'H-S',
        'McCorquodale & Westbrook (2021)': 'M-W',
        'Heymsfield & Westbrook (2010)': 'H-W',
        'Condo-Colcha et al. (2026)': 'C-C',
        'Bagheri & Bonadonna (2016)': 'B-B',
        'Kalman & Portnikov (2024)': 'K-P',
        'Clift & Gauvin (1971)': 'C-G',
        'Tatsii et al. (2024)': 'Tatsii (2024)'}
LONG = {v: k for k, v in NAME.items()}


class Basis:
    def __init__(self):
        self.d = H.load()
        self.folds = pd.read_csv(os.path.join(P, 'results', 'p1' + _TAG,
                                              'folds.csv'))
        self.per, self.names = HO.build(self.d, self.folds)
        d = self.d
        tat = (d.campaign == 'Tatsii').values
        sph = d.family.str.endswith(':sphere').values
        self.masks = {
            'TRAIL': (d.campaign == 'TRAIL').values,
            'Kobschall': (d.campaign == 'Kobschall').values,
            # spheres kept apart from the fibers in the parity figures
            'Tatsii fibers': tat & ~sph,
            'Tatsii spheres': tat & sph,
            'all': np.ones(len(d), bool)}

    def mape(self, long_name, mask=None, qty='drag'):
        """(mean, sd, n_reps) of the held-out MAPE.

        One MAPE per repetition over the held-out runs inside `mask`, then
        the mean. Repetitions with no such run are skipped, hence n_reps.
        """
        d = self.d
        obs = d.Cd.values if qty == 'drag' else d.v.values
        k = np.ones(len(d), bool) if mask is None else mask
        out = []
        for _r, m, pr in self.per:
            if long_name not in pr:
                continue
            sel = m & k
            if not sel.any():
                continue
            pred = pr[long_name][0 if qty == 'drag' else 1]
            out.append(H.mape(np.asarray(pred)[sel], obs[sel]))
        if not out:
            return (np.nan, np.nan, 0)
        a = np.array(out, float)
        return (float(a.mean()),
                float(a.std(ddof=1)) if len(a) > 1 else 0.0, len(a))

    def pred(self, long_name):
        """Per-run held-out prediction: the mean over the repetitions
        that held the run out. Returns (cd, v, n_held)."""
        n = len(self.d)
        scd, sv, cnt = np.zeros(n), np.zeros(n), np.zeros(n, int)
        for _r, m, pr in self.per:
            if long_name not in pr:
                continue
            cd, v = pr[long_name]
            scd[m] += np.asarray(cd)[m]
            sv[m] += np.asarray(v)[m]
            cnt[m] += 1
        with np.errstate(invalid='ignore'):
            return (np.where(cnt > 0, scd/np.maximum(cnt, 1), np.nan),
                    np.where(cnt > 0, sv/np.maximum(cnt, 1), np.nan),
                    cnt)


_B = []


def basis():
    """One instance per process: build() refits 20 times."""
    if not _B:
        _B.append(Basis())
    return _B[0]


def r2_log(obs, pred):
    """R^2 on log10, the quantity the parity panels print."""
    o, p = np.asarray(obs, float), np.asarray(pred, float)
    k = np.isfinite(o) & np.isfinite(p) & (o > 0) & (p > 0)
    lo, lp = np.log10(o[k]), np.log10(p[k])
    ss = np.sum((lo - lp)**2)
    tt = np.sum((lo - lo.mean())**2)
    return float(1.0 - ss/tt) if tt > 0 else np.nan


if __name__ == '__main__':
    B = basis()
    print('held-out MAPE, all runs (work order A1):')
    for ln in B.names:
        m, s, n = B.mape(ln)
        mv, sv, _ = B.mape(ln, qty='speed')
        print(f'  {NAME.get(ln, ln):26s} C_D {m:6.2f} +- {s:4.2f}   '
              f'v_t {mv:6.2f} +- {sv:4.2f}   ({n} reps)')
    cd, v, cnt = B.pred('SR-3D, equation (1)')
    print(f'\nA3 held-out predictions: {int((cnt > 0).sum())} of '
          f'{len(cnt)} runs covered, each by {cnt[cnt > 0].min()} to '
          f'{cnt.max()} repetitions')
    print(f'  R^2_log on them, C_D {r2_log(B.d.Cd.values, cd):.3f}   '
          f'v_t {r2_log(B.d.v.values, v):.3f}')
