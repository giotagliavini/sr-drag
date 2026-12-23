#!/usr/bin/env python3
"""Score eq. (18) and the fibre-specific models on the 131 fibre runs of
Tatsii et al., split into straight and curved, in drag and in speed
(MAPE, eq. 17).

Models
  this work          the law of Part 1, unchanged
  Tatsii (2024)      Bagheri-Bonadonna, simplified form factors,
                     averaged orientation: the arithmetic mean of the
                     maximum-drag (rho'=1) and random (true rho')
                     predictions, as their Sec. 3.1 defines it
  B-B accurate       Bagheri-Bonadonna erratum, full d_eq^3/(LIS)
  B-B simplified     the same with the factor set to 1
  Goral 2023 fibre   max(19 Re^-0.6, 0.86)
  H-S, H-W, C-C      the general-purpose laws, for reference

Writes results/p1_hs/paper_tables/fibre_benchmarks.csv.

    python src/p1_fibres.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_hs as H
import p1_models as M
from drag_correlations import cd_bagheri_bonadonna, cd_goral_fibre

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TB = os.path.join(P, 'results', 'p1_hs' + os.environ.get('P1_TAG', ''),
                  'paper_tables')
G = 9.81


def tatsii(d):
    """Tatsii et al. (2024): Bagheri-Bonadonna with simplified form
    factors, averaged over the two orientation members.

    Shared with p1_heldout.py so both score the same prediction.
    Returns (C_D at the measured Re, predicted fall speed).
    """
    g = M.geom(d)
    one = np.ones(len(d))

    def bb(deq3, rho):
        return lambda R: cd_bagheri_bonadonna(
            R*g['dq'], d.flatness.values, d.elongation.values,
            rho, deq3)*g['conv']

    f_rand, f_max = bb(one, d.rho_tilde.values), bb(one, one)
    v_rand = M.invert(f_rand, d.X.values, d.nu.values, d.D.values)
    v_max = M.invert(f_max, d.X.values, d.nu.values, d.D.values)
    return (0.5*(f_rand(d.Re.values) + f_max(d.Re.values)),
            0.5*(v_rand + v_max))


def main():
    d = H.load()
    g = M.geom(d)
    L = d.D.values
    I_ = d.elongation.values*L
    S = d.flatness.values*I_
    one = np.ones(len(d))

    def bb(deq3, rho):
        return lambda R: cd_bagheri_bonadonna(
            R*g['dq'], d.flatness.values, d.elongation.values,
            rho, deq3)*g['conv']

    pred = {}
    for nm in (M.NAME, 'H-S', 'H-W', 'C-C'):
        pred[nm] = M.predictions(d, [nm])[nm]

    for nm, deq3 in (('B-B accurate', g['deq3_LIS']),
                     ('B-B simplified', one)):
        f = bb(deq3, d.rho_tilde.values)
        pred[nm] = (f(d.Re.values),
                    M.invert(f, d.X.values, d.nu.values, d.D.values))

    pred['Tatsii (2024)'] = tatsii(d)

    # Zhang & Choi (2022) is not evaluated: the transcription in
    # drag_correlations.cd_zhang_choi could not be checked against the
    # article.

    # Goral fibre: A = L*d, d the fibre diameter (= S here)
    conv_g = (L*S)/(np.pi/4.0*g['deq']**2/g['conv'])
    f_gf = lambda R: cd_goral_fibre(R*g['dq'])*conv_g
    pred['Goral (2023) fibre'] = (
        f_gf(d.Re.values),
        M.invert(f_gf, d.X.values, d.nu.values, d.D.values))

    groups = [('straight cylinders', (d.family == 'Tatsii:cyl').values),
              ('curved arcs',
               d.family.isin(['Tatsii:quarter', 'Tatsii:semi']).values),
              ('all fibres', ((d.campaign == 'Tatsii')
                              & ~d.family.str.endswith(':sphere')).values)]
    rows = []
    order = [M.NAME, 'Tatsii (2024)', 'B-B simplified', 'B-B accurate',
             'Goral (2023) fibre',
             'C-C', 'H-W', 'H-S']
    for nm in order:
        cd, v = pred[nm]
        r = dict(model=nm)
        for lbl, k in groups:
            r[f'{lbl} drag'] = round(float(H.mape(np.asarray(cd)[k],
                                                  d.Cd.values[k])), 1)
            r[f'{lbl} speed'] = round(float(H.mape(np.asarray(v)[k],
                                                   d.v.values[k])), 1)
        rows.append(r)
    t = pd.DataFrame(rows)
    os.makedirs(TB, exist_ok=True)
    t.to_csv(os.path.join(TB, 'fibre_benchmarks.csv'), index=False)
    print('FIBRE BENCHMARKS (n straight = %d, curved = %d)'
          % (groups[0][1].sum(), groups[1][1].sum()))
    print(t.to_string(index=False))
    print(f'\n-> {TB}/fibre_benchmarks.csv')
    print('\nTatsii et al. report 8.6 +/- 8.2 %% in SPEED on their '
          'straight fibres with this model; we obtain %.1f %%.'
          % t.loc[t.model == 'Tatsii (2024)',
                  'straight cylinders speed'].iloc[0])



if __name__ == '__main__':
    main()
