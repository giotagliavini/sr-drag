#!/usr/bin/env python3
"""Splits the held-out Part 2 error of each law into bias and scatter, per
campaign, to show why the laws reorder between a single particle and a
population (Table S8).

On the log ratio, ln(pred/obs) = mu + eps with sd(eps) = s. Averaging
over N particles divides s by sqrt(N) and leaves mu, so a law whose
error is mostly bias does not improve with averaging. The second half
measures this directly on random blocks of N held-out particles.

    P1_TAG=<tag> python src_2D/revision/p2_bias_scatter.py

Writes results/revision_2026-10-27<TAG>/P2_bias_scatter.csv and
P2_blocks_campaign.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))

# P1_TAG selects the Part 1 results read and suffixes the outputs
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
sys.path.insert(0, HERE)
from p2_lab import SR2D, SCAF, HW, load, preds           # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
LAWS = [SR2D, SCAF, HW]
CAMP = ['Kobschall', 'TRAIL', 'Tatsii']


def main():
    d_all, d, folds, a, b = load()
    per = preds(d, a, b, folds)
    vo, co = d.v.values, d.Cd_obs.values
    rows = []
    for c in CAMP:
        cm = (d.campaign == c).values
        for n in LAWS:
            acc = {k: [] for k in ('mu_v', 's_v', 'mu_d', 's_d')}
            for _, m, p in per:
                k = m & cm
                if k.sum() < 5:
                    continue
                for q, tag, obs in ((1, 'v', vo), (0, 'd', co)):
                    r = np.log(np.clip(p[n][q][k]/obs[k], 1e-12, None))
                    acc[f'mu_{tag}'].append(r.mean())
                    acc[f's_{tag}'].append(r.std(ddof=1))
            rec = dict(campaign=c, law=n)
            for k, v in acc.items():
                rec[k] = float(np.mean(v))
            # as percentages: a log offset mu is a (e^mu - 1) bias
            rec['bias_v'] = 100*(np.exp(rec['mu_v']) - 1)
            rec['scat_v'] = 100*(np.exp(rec['s_v']) - 1)
            rec['bias_d'] = 100*(np.exp(rec['mu_d']) - 1)
            rec['scat_d'] = 100*(np.exp(rec['s_d']) - 1)
            rec['frac_bias_v'] = rec['mu_v']**2/(rec['mu_v']**2
                                                 + rec['s_v']**2)
            rec['frac_bias_d'] = rec['mu_d']**2/(rec['mu_d']**2
                                                 + rec['s_d']**2)
            rows.append(rec)
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print('bias and scatter of ln(pred/obs), held out, per campaign')
    print('bias = exp(mu)-1, scatter = exp(s)-1, both in per cent\n')
    print('FALL SPEED')
    print(t[['campaign', 'law', 'bias_v', 'scat_v',
             'frac_bias_v']].to_string(
                 index=False, float_format=lambda x: f'{x:9.2f}'))
    print('\nDRAG, which is also the retrieved mass')
    print(t[['campaign', 'law', 'bias_d', 'scat_d',
             'frac_bias_d']].to_string(
                 index=False, float_format=lambda x: f'{x:9.2f}'))
    t.to_csv(os.path.join(OUT, 'P2_bias_scatter.csv'), index=False)

    # the same, measured on random blocks rather than modelled
    print('\n\nMeasured: error of the mass-weighted mean fall speed')
    print('of N random held-out particles of that campaign, per cent,')
    print('600 random blocks per repetition then averaged.\n')
    rng = np.random.default_rng(20261030)
    w = d.d_eq.values**3
    NS = (1, 3, 10, 30, 100)
    print(f'{"campaign":11s} {"law":22s}'
          + ''.join(f'{f"N={N}":>8s}' for N in NS))
    blk = []
    for c in CAMP:
        cm = (d.campaign == c).values
        for n in LAWS:
            line = f'{c:11s} {n:22s}'
            rec = dict(campaign=c, law=n)
            for N in NS:
                e = []
                for _, m, p in per:
                    k = m & cm
                    if k.sum() < 5:
                        continue
                    vp, vq, ww = p[n][1][k], vo[k], w[k]
                    idx = rng.integers(0, k.sum(), size=(600, N))
                    num = (ww[idx]*vp[idx]).sum(1)
                    den = (ww[idx]*vq[idx]).sum(1)
                    e.append(100*np.mean(np.abs(num/den - 1)))
                rec[f'N{N}'] = float(np.mean(e))
                line += f'{np.mean(e):8.1f}'
            blk.append(rec)
            print(line)
    pd.DataFrame(blk).to_csv(os.path.join(OUT, 'P2_blocks_campaign.csv'),
                             index=False)
    print('\nA law whose error is scatter falls along a row and flattens')
    print('at its own bias. A law whose error is bias does not move.')


if __name__ == '__main__':
    main()
