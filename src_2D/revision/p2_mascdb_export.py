#!/usr/bin/env python3
"""Per-snowflake MASCDB values behind Fig. 8, Table 6 and Tables 5 and S11.

Writes two files, both keyed by MASCDB flake_id:
  mascdb_selection.csv       every flake that passes the measurement
                             filter of p3_mascdb.load (good conditions),
                             with the two remaining selection flags
  mascdb_retrieved_mass.csv  the selected flakes, with the mass and
                             effective density of SR-2D, H-S and H-W

Nothing is refitted: the masses are those of p2_deploy_final.py, from
the same load() and drag() calls and the same mask.

Output in results/revision_2026-10-27<TAG>/.

    python src_2D/revision/p2_mascdb_export.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, os.path.join(P, 'src_2D'))
sys.path.insert(0, HERE)
import p3_mascdb as MD                                   # noqa: E402
from p2_deploy_compare import drag                       # noqa: E402

OUT = os.path.join(P, 'results', 'revision_2026-10-27' + _TAG)
LAWS = {'SR-2D': 'sr2d', 'scaffold': 'hs', 'H-W': 'hw'}


def main():
    d = MD.load(require_mass=False)
    cd, m, Re, Ph = drag(d, 'SR-2D')
    re_ok = Re > MD.RE_MIN
    # perimeter and resolution limits of the silhouette descriptors
    desc_ok = (Ph < 1 - 1e-9) & (d.D_ref.values >= MD.DMAX_MIN_PX*MD.PX)
    sel = re_ok & desc_ok
    lw = MD.law(d)
    s = pd.DataFrame(dict(
        flake_id=d.flake_id.values, campaign=d.campaign.values,
        snowflake_class=d.snowflake_class_name.values,
        good_conditions=True, re_above_10=re_ok,
        descriptors_in_range=desc_ok, selected=sel,
        d_max_m=d.D_ref.values, Ar2=lw.Ar2.values,
        fall_speed_m_s=d.fallspeed.values, Re=Re))
    s.to_csv(os.path.join(OUT, 'mascdb_selection.csv'), index=False,
             float_format='%.6g')
    r = pd.DataFrame(dict(flake_id=d.flake_id.values[sel]))
    vol = np.pi/6*d.D_ref.values[sel]**3
    for law, k in LAWS.items():
        mk = drag(d, law)[1][sel]                         # kg
        r[f'mass_{k}_kg'] = mk
        r[f'rho_eff_{k}_kg_m3'] = mk/vol
    r.to_csv(os.path.join(OUT, 'mascdb_retrieved_mass.csv'), index=False,
             float_format='%.6g')
    print(f'{len(s)} flakes pass the measurement filter, {int(sel.sum())} '
          f'selected -> {OUT}/mascdb_selection.csv, '
          f'mascdb_retrieved_mass.csv')


if __name__ == '__main__':
    main()
