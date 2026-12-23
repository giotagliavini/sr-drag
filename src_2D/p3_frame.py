#!/usr/bin/env python3
"""Build the Part 2 frame: the Part 1 scaffold with 2D (silhouette) inputs,
one row per run, used by the SR-2D search (eq. 16).

The scaffold of eq. (18) is kept (both asymptotic limits, the slender gate,
monotonicity, the sphere limit), and each 3D input is replaced by its 2D
counterpart from dimensional reduction (eq. 3): surface -> perimeter,
volume -> area, projected area -> projected width. Each is a direct
measurement, not a regression estimate:

    d_eq  = (6V/pi)^(1/3)       ->  d_A      = 2 sqrt(A/pi)
    Phi   = pi d_eq^2/A_surf    ->  Phi_2    = pi d_A / perim
    Phi_perp = (pi/4 d_eq^2)/A_perp -> Phi_perp_2 = d_A / Dmax
    A_p                          ->  A        = the silhouette area

Only `g` is left for SR to discover, over the field vocabulary below.

Referencing Cd to A and taking d_A from the same A makes the convention
factor

    conv = (pi/4 d_A^2) / A  ==  1   by construction,

so the scaffold carries no conversion and no estimated length scale.
It also preserves the sphere limit: a disc silhouette gives Phi_2 = 1
and Phi_perp_2 = 1, so the Part 1 admissibility test transfers
unchanged (measured: the Tatsii spheres land at 0.995 and 0.999).

The area-equivalent diameter must come from the mean area over the three
cameras, not as the mean of the per-camera req: mean(sqrt A)
!= sqrt(mean A), and the difference drives conv down to 0.891.

The target contains no estimated quantity, or the law would be scored
against its own guess: Cd is referenced to the
camera-mean silhouette area and Re to the max-over-cameras Dmax,
which is MASCDB's own flake_Dmax convention.

Vocabulary: only quantities MASCDB ships, as dimensionless combinations
over the three horizontal cameras (area excluding holes, outer perimeter,
max caliper Dmax, req = sqrt(A/pi), second-moment ellipse aspect ratio =
MASCDB ell_fit_a_r):

    asp, asp_min, asp_spread    thickness-to-width, and its spread
    fill   = area/(pi/4 Dmax^2) silhouette fill factor
    circ   = perim/(2 pi req)   geometric complexity
    elong  = D_min/D_max        in-plane elongation across cameras
    req_D  = req/D_max          compactness
    a_spread, D_spread          across-camera variation

Absent: rect_L/rect_W (bounding box - MASCDB ships no
such column), solidity/convexity (need the hull, not shipped), and
ARM's complexity (carries a brightness term a rendered mask cannot
produce; MASCDB's is the geometric chi under a mislabel).

    python src_2D/p3_frame.py   ->  results_2D_armB<TAG>/p3_frame.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(HERE)

# P1_TAG reads tagged Part 1 results and writes tagged outputs, so a
# rerun cannot overwrite the baseline.
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, os.path.join(P, 'src'))
sys.path.insert(0, HERE)
import p1_hs as H

OUT = os.path.join(P, 'results_2D_armB' + _TAG)
CAMS = ['masc0', 'masc36', 'masc72']
# The vocabulary is the 2D counterpart of Part 1's, feature by feature
# (Table 2), built only from what MASCDB ships (area, perim, Dmax,
# eq_radius, ell_fit_a_r) over the three horizontal cameras.
#
#   2D feature   definition                      3D parent
#   ----------   ------------------------------  -----------------
#   Ar2          A/(pi/4 D_max^2)                area_ratio
#   eps2         1 - Ar2                         epsilon
#   phi2         pi d_A/perim                    sphericity
#   elong2       D_min/D_max  (across cameras)   elongation
#   flat2        ellipse b/a  (ell_fit_a_r)      flatness
#   csf2         flat2*D_mean/sqrt(D_max D_min)  CSF
#
# Not included:
#   perp2 = d_A/D_max  is exactly sqrt(Ar2). It is used in the scaffold
#     (as the 2D crosswise sphericity) but kept out of the search
#     vocabulary, so BIC is not charged twice for one feature.
#   circ = perim/(2 pi req) is 1/phi2 to within 6 % (they differ only
#     by the req-averaging convention). Same reason.
#   convex_hull_ratio (porosity): MASCDB ships no convex hull. A real
#     gap, since in 3D it was admissible in 14 of 20 folds.
#   I_ratio_ac, I_star_stl, I_star_dyn, W all need the 3D inertia
#     tensor or the mass; W additionally carries Ga. Not recoverable
#     from silhouettes.
#
# The across-camera spreads (a_spread, D_spread, asp_spread) have no
# Part 1 counterpart: they measure how the outline changes with viewing
# angle. They sit in a second tier so a run includes them explicitly.
VOCAB = ['Ar2', 'eps2', 'phi2', 'elong2', 'flat2', 'csf2']
VOCAB_TIER2 = ['a_spread', 'D_spread', 'asp_spread']



def _mesh_deq(d3):
    """Per-group volume-equivalent diameter of the mesh, in physical
    units [m]. Equals the frame's d_eq for every campaign whose mesh
    reproduces the measured volume; the rising aggregates are the
    exception and are read from their own campaign table."""
    deq = d3.groupby('group').d_eq.first()
    kb_path = os.path.join(P, 'results', '01_kobschall',
                           'kobschall_enriched.csv')
    if os.path.exists(kb_path):
        kb = pd.read_csv(kb_path)
        mesh = (kb['d_eq_mesh']*(kb['D']/kb['D_mesh']))
        mesh.index = 'Kobschall:' + kb['ID'].astype(str)
        mesh = mesh.groupby(level=0).first()
        deq.update(mesh)
    return deq

def build(path=None):
    d3 = H.load().drop(columns=['split'], errors='ignore')
    v = pd.concat([pd.read_csv(os.path.join(P, 'data_2D', f'{c}_2d.csv'))
                   for c in ('trail', 'kobschall', 'tatsii')],
                  ignore_index=True)
    v = v[v.view.isin(CAMS)]
    g = v.groupby('group')

    # Render units -> physical, from the particle volume. Use the mesh
    # volume, not the campaign's tabulated one: the silhouettes are
    # renders of the mesh. For the rising aggregates the two differ, and
    # the tabulated value would push D_ref 4.1 % past the measured D_max
    # (mesh value: within 1.7 %).
    deq_mesh = _mesh_deq(d3)
    k = ((np.pi/6*deq_mesh**3) / g.vol_3d.first())**(1/3)

    e = pd.DataFrame({
        'A_cam': g.f_area.mean(), 'D_ref': g.f_Dmax.max(),
        'D_min': g.f_Dmax.min(), 'D_mean': g.f_Dmax.mean(),
        'asp': g.f_asp_ratio.mean(), 'asp_min': g.f_asp_ratio.min(),
        'asp_max': g.f_asp_ratio.max(),
        'perim': g.f_perim.mean(), 'req': g.f_req.mean(),
        'A_min': g.f_area.min(), 'A_max': g.f_area.max(),
    })
    e['k'] = k.reindex(e.index)
    e = e.dropna(subset=['k'])

    # Scaffold inputs. d_A from the mean area (not the mean of
    # per-camera req), so that pi/4 d_A^2 == A_cam and conv == 1
    e['d_A'] = 2*np.sqrt(e.A_cam/np.pi)
    e['phi2'] = np.pi*e.d_A/e.perim          # <- 2D sphericity
    e['perp2'] = e.d_A/e.D_ref               # <- 2D crosswise sphericity
    # search vocabulary
    e['Ar2'] = e.A_cam/(np.pi/4*e.D_ref**2)        # <- area_ratio
    e['eps2'] = 1.0 - e.Ar2                        # <- epsilon
    e['elong2'] = e.D_min/e.D_ref                  # <- elongation
    e['flat2'] = e.asp                             # <- flatness
    e['csf2'] = e.asp*e.D_mean/np.sqrt(e.D_ref*e.D_min)   # <- CSF
    # tier 2: viewing-angle variation, no 3D counterpart
    e['asp_spread'] = e.asp_max/e.asp_min
    e['a_spread'] = e.A_max/e.A_min
    e['D_spread'] = e.D_ref/e.D_min

    rows = []
    for grp, q in e.iterrows():
        runs = d3[d3.group == grp]
        if not len(runs):
            continue
        A_cam = q.A_cam*q.k**2            # physical reference area
        D_ref = q.D_ref*q.k               # physical length scale
        A_p = runs.area_ratio.values*np.pi/4*runs.D.values**2
        t = runs[['group', 'family', 'campaign', 'nu', 'v', 'D',
                  'Cd', 'Re', 'X', 'd_eq', 'CSF', 'sphericity',
                  'crosswise_sph']].copy()
        # measured target, in the instrument's convention
        t['Cd_obs'] = runs.Cd.values*A_p/A_cam
        t['Re_obs'] = runs.Re.values*D_ref/runs.D.values
        t['X_obs'] = t.Cd_obs*t.Re_obs**2
        t['A_obs'] = A_cam
        t['D_obs'] = D_ref
        # 3D truths, kept for diagnostics only - never an input
        t['deq_over_Dref'] = runs.d_eq.values/D_ref
        for c in ('d_A', 'phi2', 'perp2'):
            t[c] = q[c]
        t['d_A_phys'] = q.d_A*q.k
        t['conv2'] = (np.pi/4*q.d_A**2)/q.A_cam     # must be 1.0
        for c in VOCAB + VOCAB_TIER2:
            t[c] = q[c]
        rows.append(t)
    f = pd.concat(rows, ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    # path is a parameter so a rebuild under another viewing geometry
    # does not overwrite the main frame
    f.to_csv(path or os.path.join(OUT, 'p3_frame.csv'), index=False)
    return f


def main():
    f = build()
    print(f'Arm B frame: {len(f)} runs, {f.group.nunique()} particles, '
          f'{f.family.nunique()} families')
    print(f'\n{"campaign":12s} {"runs":>5s} {"parts":>6s} '
          f'{"Re_obs":>18s} {"Cd_obs":>16s}')
    for c, s in f.groupby('campaign'):
        print(f'  {c:10s} {len(s):5d} {s.group.nunique():6d} '
              f'{s.Re_obs.min():8.2f}-{s.Re_obs.max():8.1f} '
              f'{s.Cd_obs.min():7.3f}-{s.Cd_obs.max():7.2f}')
    par = {'Ar2':'area_ratio','eps2':'epsilon','phi2':'sphericity',
           'elong2':'elongation','flat2':'flatness','csf2':'CSF'}
    print(f'\nvocabulary ({len(VOCAB)}) - each a 2D counterpart:')
    for c in VOCAB:
        print(f'  {c:9s} {f[c].min():8.4f} .. {f[c].max():9.4f}'
              f'   <- {par[c]}')
    print(f'tier 2 ({len(VOCAB_TIER2)}) - no 3D counterpart:')
    for c in VOCAB_TIER2:
        print(f'  {c:9s} {f[c].min():8.4f} .. {f[c].max():9.4f}')
    print('\nscaffold inputs (fixed, not searched):')
    for c, parent in (('phi2','sphericity'), ('perp2','crosswise_sph'),
                      ('d_A','d_eq'), ('conv2','conv (must be 1)')):
        print(f'  {c:9s} {f[c].min():8.4f} .. {f[c].max():9.4f}'
              f'   <- {parent}')

    print(f'\n-> {OUT}/p3_frame.csv')


if __name__ == '__main__':
    main()
