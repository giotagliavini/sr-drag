#!/usr/bin/env python3
"""PySR settings of all searches (Table S13), read from the model PySR
actually builds, since its defaults change between versions (tournament
n = 10, p = 0.86 in older releases; n = 15, p = 0.982 in 1.5.10).

    python src/p1_pysr_settings.py

Writes results/p1_hs/paper_tables/pysr_settings.csv.
"""
import inspect
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(HERE)

# P1_TAG isolates a rerun: reads and writes the tagged result folders
_TAG = os.environ.get('P1_TAG', '')
sys.path.insert(0, HERE)
import pysr                                              # noqa: E402
import symbolic_regression as sr                         # noqa: E402

OUT = os.path.join(P, 'results', 'p1_hs' + _TAG, 'paper_tables')

# the arguments every search passes (p1_hs.py, p1_slot.py,
# src_2D/revision/p2_search_1800.py); the iterations row lists the
# value per search
OURS = dict(niterations=1800, populations=48, maxsize=20, parsimony=0.01,
            timeout_in_seconds=3600)
ITERATIONS = (('search for delta', 1800),           # p1_hs.py --iterations 1800
              ('search on silhouettes', 1800),      # p2_search_1800.py
              ('slot search', 1800))                # p1_slot_1800.py

REPORTED = [
    ('populations', 'populations'),
    ('iterations', 'niterations'),
    ('maximum size', 'maxsize'),
    ('parsimony weight', 'parsimony'),
    ('time limit', 'timeout_in_seconds'),
    ('population size', 'population_size'),
    ('tournament size', 'tournament_selection_n'),
    ('tournament pressure', 'tournament_selection_p'),
    ('crowding scale', 'adaptive_parsimony_scaling'),
    ('cycles per iteration', 'ncycles_per_iteration'),
    ('crossover probability', 'crossover_probability'),
    ('frequency in tournament', 'use_frequency_in_tournament'),
    ('frequency in acceptance', 'use_frequency'),
    ('annealing', 'annealing'),
]


def main():
    m = sr.make_pysr_model(**OURS)
    sig = inspect.signature(pysr.PySRRegressor.__init__).parameters
    rows = []
    for label, attr in REPORTED:
        value = getattr(m, attr)
        if attr == 'niterations':
            got = {lab: sr.make_pysr_model(**{**OURS, 'niterations': n})
                   .niterations for lab, n in ITERATIONS}
            value = '; '.join(f'{n}, {lab}' for lab, n in got.items())
        default = sig[attr].default if attr in sig else None
        rows.append(dict(
            quantity=label, parameter=attr, value=value,
            # 'this work' = passed explicitly in OURS; the rest is PySR's
            source='this work' if attr in OURS else 'PySR default'))
    t = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    t.to_csv(os.path.join(OUT, 'pysr_settings.csv'), index=False)
    print(f'PySR {pysr.__version__}')
    print(t.to_string(index=False))
    print(f'\n-> {OUT}/pysr_settings.csv')


if __name__ == '__main__':
    main()
