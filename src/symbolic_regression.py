#!/usr/bin/env python3
"""Builds the enriched TRAIL table data/training_data_enriched<TAG>.csv from
the laboratory spreadsheet and the mesh descriptors, and holds the PySR
model factory the searches use.

    python src/symbolic_regression.py

Conventions:
- epsilon = 1 - "Area ratio" from the spreadsheet (mesh frontal value
  where missing).
- CSF is the mesh Corey factor S/sqrt(L*I); rows without it are an error.
- I_star is derived from the mesh inertia tensor, referenced to D_phys;
  the spreadsheet I* is kept as I_star_excel.
- nu = v D/Re, inverting the Re definition the table was built with.
- rho_f from the terminal force balance, eq. (1):
  (rho_s - rho_f) g V = 1/2 rho_f C_D v^2 A_p
  => rho_f = rho_s g V / (0.5 C_D v^2 A_p + g V).
"""

import json
import os

import numpy as np
import pandas as pd

from shape_descriptors import compute_galileo

RHO_S = 1174.0          # 3D-printed analog density [kg/m^3]
G = 9.81

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_XLSX = os.path.join(PROJECT, 'data', 'Drag_coeff_new.xlsx')
DESC_DIR = os.path.join(PROJECT, 'data', 'shape_descriptors')
# The enriched table is a cache read by template_search.load_frames():
# changes to enrich() reach Part 1 only after it is rebuilt. Each
# convention variant writes its own, keyed by P1_TAG.
_ENR_TAG = os.environ.get('P1_TAG', '')
ENRICHED_CSV = os.path.join(PROJECT, 'data',
                            f'training_data_enriched{_ENR_TAG}.csv')

# feature sets of the raw searches run_formula1 and run_formula2
FEATURES_F1 = ['Re', 'unsteadiness', 'epsilon', 'CSF']  # Formula 1: Cd
FEATURES_F2 = ['Ga', 'unsteadiness', 'epsilon', 'CSF']  # Formula 2: Best


# Geometry-name matching (spreadsheet row -> descriptor JSON)

def format_ar(ar_value):
    """0.04→'004', 0.1→'01', 0.2→'02', 0.5→'05', 0.75→'075', 1→'1', 2→'2'.
    Strings (Cr77, hashes) pass through unchanged."""
    if ar_value is None or (isinstance(ar_value, float) and np.isnan(ar_value)):
        return None
    if isinstance(ar_value, str):
        return ar_value
    s = f"{float(ar_value):.2f}"
    if s.startswith('0.'):
        s = s.replace('0.', '0', 1)
    s = s.rstrip('0').rstrip('.')
    return s if s else '0'


def format_perforation(perf):
    """CR/CCR hole indices → '1'..'12'; 'Hex'/'BBP' unchanged;
    '0.1D_Hex' → '01D_Hex' (same 0.-collapse rule as aspect ratios)."""
    if perf is None or (isinstance(perf, float) and np.isnan(perf)):
        return None
    if isinstance(perf, str):
        return perf.replace('0.', '0')
    return str(int(perf))


def build_geometry_name(row):
    """Return the shape_descriptors JSON basename for a row, or None if
    the geometry has no STL (CD_P) / is excluded (CCP_f)."""
    p = str(row['Particle'])

    if p in ('CD_P', 'CCP_f'):
        return None                     # no STL / excluded
    if p.startswith('mct_snowflake'):
        return p.replace('_closed', '')  # STLs lack the _closed suffix
    if p in ('Wang_S', 'Wang_BBP', 'CCP_a') or p.startswith('phasefield'):
        return p                        # full name already in column
    if p == 'CD':
        # Canonical 20 mm STL per aspect ratio; dimensionless descriptors
        # are scale-invariant, dimensional ones are rescaled by measured D.
        return f"CD_{format_ar(row['Aspect_ratio'])}_20"
    if p == 'CCR':
        # STLs are CCR_1..CCR_11 — the aspect-ratio field (2) is not used.
        return f"CCR_{format_perforation(row['Perforation'])}"

    parts = [p]
    ar = format_ar(row['Aspect_ratio'])
    if ar is not None:
        parts.append(ar)
    perf = format_perforation(row['Perforation'])
    if perf is not None:
        parts.append(perf)
    return '_'.join(parts)


def load_training_data(xlsx_path=DATA_XLSX):
    df = pd.read_excel(xlsx_path)
    # CCP_f excluded; CD_P has no mesh, so every remaining row has full
    # mesh descriptors
    df = df[~df['Particle'].isin(['CCP_f', 'CD_P'])].copy()
    df['geometry_name'] = df.apply(build_geometry_name, axis=1)
    return df


def load_descriptors(desc_dir=DESC_DIR):
    out = {}
    for f in sorted(os.listdir(desc_dir)):
        if f.endswith('.json'):
            with open(os.path.join(desc_dir, f)) as fh:
                out[f[:-5]] = json.load(fh)
    return out


def enrich(df=None, save=True):
    """Merge STL descriptors and compute all derived physical quantities.

    Returns the enriched DataFrame (one row per experimental run).
    """
    if df is None:
        df = load_training_data()
    descs = load_descriptors()

    # merge mesh descriptors, renaming the columns that clash
    missing = sorted({n for n in df['geometry_name'].dropna()
                      if n not in descs})
    if missing:
        print(f"WARNING: no JSON for geometries: {missing}")
    desc_df = pd.DataFrame.from_dict(descs, orient='index')
    desc_df.index.name = 'geometry_name'
    desc_df = desc_df.rename(columns={'I_star': 'I_star_stl',
                                      'epsilon': 'epsilon_stl_mean',
                                      'area_ratio': 'area_ratio_stl_mean',
                                      'crosswise_sph': 'crosswise_sph_mean'})
    # face-on crosswise sphericity from the mesh, kept as _facewise;
    # the value used is overwritten below from the experimental A_p
    desc_df['crosswise_sph_facewise'] = (np.pi / 4.0 * desc_df['d_eq']**2
                                         / desc_df['A_p_max'])
    desc_df['crosswise_sph'] = desc_df['crosswise_sph_facewise']
    df = df.merge(desc_df, on='geometry_name', how='left')
    # CD_P (no STL) are perforated circular discs → Plate-like
    df['category'] = df['category'].fillna('Plate-like')
    # taxonomy overrides where the mesh folder layout differs: capped
    # columns are column-like, CCP_a is a rosette
    df.loc[df['Particle'] == 'CC', 'category'] = 'Column-like'
    df.loc[df['Particle'] == 'CCP_a', 'category'] = 'Rosettes'

    # spreadsheet Projected_area is in mm^2, everything else SI
    v = df['Average_fall_v'].astype(float)          # [m/s]
    D = df['Diameter'].astype(float)                # measured D_max [m]
    Re = df['Re'].astype(float)
    Cd = df['Cd'].astype(float)
    Vol = df['Volume (m3)'].astype(float)           # [m^3]

    # The spreadsheet C_D is referenced to Area ratio * pi/4 D^2, not to
    # the measured Projected_area. rho_f is back-solved from C_D and A_p
    # below and must fall on the three fluids used: with Area ratio it
    # does (within-level sd 1.51 kg/m^3, 3 levels); with Projected_area
    # it does not (3.10 kg/m^3 and a spurious 4th level). Projected_area
    # is the attitude-dependent area during fall, smaller than the
    # face-on one and more so with unsteadiness (Stable 0.998, Zigzag
    # 0.957).
    #
    # TRAIL_AP=area_ratio  default, used in the paper
    # TRAIL_AP=measured    Projected_area where it exists, for comparison
    _ap_mode = os.environ.get('TRAIL_AP', 'area_ratio')
    _ar_derived = df['Area ratio'].astype(float) * np.pi / 4.0 * D**2
    if _ap_mode == 'area_ratio':
        A_p = _ar_derived
    else:
        A_p = df['Projected_area'].astype(float) * 1e-6   # mm^2 → m^2
        A_p = A_p.fillna(_ar_derived)
    df['A_p_m2'] = A_p

    # Fluid properties recovered from the table's own definitions
    df['nu'] = v * D / Re
    df['rho_f'] = RHO_S * G * Vol / (0.5 * Cd * v**2 * A_p + G * Vol)
    df['rho_tilde'] = RHO_S / df['rho_f']

    # The spreadsheet "Diameter" is D_max for most families but not for
    # CC (13.4 mm against D_max = 23.0). Volume is measured for every row
    # and convention-free, so the print scale is calibrated from it.
    df['print_scale'] = (Vol / df['Volume'])**(1.0 / 3.0)
    df['D_phys'] = df['D_max'] * df['print_scale']
    dev = (D / df['D_phys'] - 1.0).abs()
    odd = df.loc[dev > 0.10, 'Particle'].unique()
    if len(odd):
        print(f"NOTE: Excel Diameter deviates >10% from volume-calibrated "
              f"D_max for: {sorted(odd)} — features use D_phys there.")

    # Re and area_ratio/epsilon stay in the camera convention (A_p and
    # Diameter from the same image, as in H-W); the 3D D_phys would
    # distort branched shapes whose 3D diagonal exceeds any projection
    df['area_ratio'] = df['Area ratio'].astype(float)
    df['area_ratio'] = df['area_ratio'].fillna(df['area_ratio_frontal'])
    df['epsilon'] = 1.0 - df['area_ratio']
    # CSF must be the mesh Corey factor for every row; Aspect_ratio
    # (t/D) is a different quantity and is not a fallback
    if df['CSF'].isna().any():
        raise ValueError(f"{df['CSF'].isna().sum()} rows lack mesh CSF "
                         "(S/sqrt(L*I)) — fix the geometry merge; do "
                         "NOT fall back to Aspect_ratio (t/D).")
    # I* = rho~ I*_mesh (d_eq/D_phys)^5. Matches the spreadsheet I* within
    # a few % where Diameter is D_max, and keeps per-row noise in the
    # measured D out of a 5th power (the spreadsheet I* is wrong for
    # CC and mct_949)
    df['I_star_excel'] = df['I*'].astype(float)
    df['I_star'] = (df['rho_tilde'] * df['I_star_stl']
                    * (df['d_eq'] * df['print_scale'] / df['D_phys'])**5)
    df['Best_computed'] = Cd * Re**2
    df['Ga'] = compute_galileo(Vol, A_p, D, RHO_S, df['rho_f'], df['nu'])

    # Bagheri form factor d_eq^3/(L I S): scale-invariant, so computed
    # at mesh scale before d_eq is rescaled
    df['deq3_LIS'] = df['d_eq']**3 / (df['L'] * df['I_dim'] * df['S'])

    # rescale dimensional mesh quantities to the printed size
    for col in ('d_eq', 'd_n'):
        df[col] = df[col] * df['print_scale']

    # inputs of the published correlations (see drag_correlations):
    # Re on d_eq and d_A, Archimedes number, and the factor converting a
    # C_D referenced to pi/4 d_eq^2 into one referenced to A_p
    df['d_A'] = np.sqrt(4.0 * A_p / np.pi)
    # Condo-Colcha diameter ratio (volume-equivalent / area-equivalent),
    # which drives k_N; d_eq is already at printed scale here
    df['diameter_ratio'] = df['d_eq'] / df['d_A']
    df['Re_deq'] = Re * df['d_eq'] / D          # = v*d_eq_phys/nu
    df['Re_dA'] = Re * df['d_A'] / D
    df['Ar'] = ((df['rho_tilde'] - 1.0) * G * df['d_eq']**3
                / df['nu']**2)
    df['cd_deq_to_exp'] = (np.pi / 4.0 * df['d_eq']**2) / A_p
    # Phi_perp on the same projected area C_D is referenced to, so the
    # scaffold and the conversion factor agree on the area (held out,
    # 1.19 pp better in drag in 20 of 20 folds than the mesh face-on value)
    df['crosswise_sph'] = df['cd_deq_to_exp']

    # Binary falling-regime label from the verified motion descriptions
    steady = ('Stable', 'Stable-turn', 'Near stable')
    df['is_steady'] = df['Motiontype_verified_by_JS'].isin(steady)
    # I* Ga^1.4 separates steady from unsteady fallers at 84.6% accuracy
    # (threshold ~10)
    df['unsteadiness'] = df['I_star'] * df['Ga']**1.4

    # Place recovered fluid properties right after the fall speed
    cols = [c for c in df.columns if c not in ('nu', 'rho_f', 'rho_tilde')]
    at = cols.index('Average_fall_v') + 1
    df = df[cols[:at] + ['nu', 'rho_f', 'rho_tilde'] + cols[at:]]

    if save:
        df.to_csv(ENRICHED_CSV, index=False)
        print(f"Enriched dataset saved: {ENRICHED_CSV} "
              f"({len(df)} rows, {df['geometry_name'].notna().sum()} with STL)")
    return df


def make_pysr_model(niterations=200, maxsize=30, parsimony=0.003,
                    populations=30, timeout_in_seconds=3600,
                    deterministic=False, **extra):
    """PySR model with the operator set and constraints all searches use.

    The default search is multithreaded, so two runs with the same
    settings differ; deterministic=True runs serially with a fixed seed
    (reproducible, about 20x slower).
    """
    from pysr import PySRRegressor

    kwargs = dict(
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["sqrt", "log", "exp", "inv(x) = 1/x"],
        extra_sympy_mappings={"inv": lambda x: 1 / x},
        niterations=niterations,
        maxsize=maxsize,
        populations=populations,
        parsimony=parsimony,
        nested_constraints={
            "exp": {"exp": 0, "log": 0},
            "log": {"log": 0, "exp": 0},
        },
        timeout_in_seconds=timeout_in_seconds,
        progress=True,
        temp_equation_file=True,
    )
    if deterministic:
        kwargs.update(random_state=42, deterministic=True,
                      parallelism='serial')
    kwargs.update(extra)
    return PySRRegressor(**kwargs)


def run_formula1(df, features=FEATURES_F1, log_target=False, **pysr_kwargs):
    """Unconstrained search for C_D = f(features)."""
    data = df.dropna(subset=features + ['Cd'])
    X = data[features].values
    y = np.log10(data['Cd'].values) if log_target else data['Cd'].values
    model = make_pysr_model(**pysr_kwargs)
    model.fit(X, y, variable_names=features)
    return model, data


def run_residual(df, base_name, features=FEATURES_F1, mode='ratio',
                 **pysr_kwargs):
    """PySR search for a correction to the published correlation `base_name`.

    mode='ratio': target log10(C_D/C_D,base), a multiplicative shape factor
    as in Ganser's K2; C_D = C_D,base 10^formula stays positive and the
    compact-shape limit is formula -> 0. mode='additive': target
    C_D - C_D,base.
    """
    from drag_correlations import CORRELATIONS

    corr = CORRELATIONS[base_name]
    feat_cols = corr['features']
    needed = sorted(set(feat_cols + features + ['Cd']))
    data = df.dropna(subset=[c for c in needed if c in df.columns]).copy()
    pred = corr['func'](*[data[c] for c in feat_cols])
    if corr.get('cd_ref') == 'd_eq':      # convert to experimental Cd
        pred = pred * data['cd_deq_to_exp']
    data[f'Cd_{base_name}'] = pred

    if mode == 'ratio':
        y = np.log10(data['Cd'].values / data[f'Cd_{base_name}'].values)
    else:
        data[f'Cd_residual_{base_name}'] = (data['Cd']
                                            - data[f'Cd_{base_name}'])
        y = data[f'Cd_residual_{base_name}'].values

    X = data[features].values
    model = make_pysr_model(**pysr_kwargs)
    model.fit(X, y, variable_names=features)
    return model, data


def run_formula2(df, features=FEATURES_F2, **pysr_kwargs):
    """Unconstrained search for log10 X (Best number, eq. (2)).

    X spans about 6 decades; on the log the largest values do not dominate
    the loss. Fall speed follows by inverting Re(X).
    """
    data = df.dropna(subset=features + ['Best_computed'])
    X = data[features].values
    y = np.log10(data['Best_computed'].values)
    pysr_kwargs.setdefault('maxsize', 25)
    model = make_pysr_model(**pysr_kwargs)
    model.fit(X, y, variable_names=features)
    return model, data


if __name__ == '__main__':
    enrich()
