import os

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(ROOT, 'results', 'revision_2026-10-27_v5',
                 'heldout_errors.csv')

# Table 3, "all runs" columns: mean and SD over the 20 repetitions of the
# held-out MAPE, as printed (one decimal)
TABLE2 = {
    'SR-3D, search procedure': (15.7, 2.1, 10.3, 1.6),
    'SR-3D': (15.3, 1.7, 10.1, 1.5),
    'H-S': (19.8, 1.7, 16.1, 2.6),
    'M-W': (22.7, 4.2, 13.8, 2.7),
    'H-W': (25.4, 3.7, 16.4, 3.2),
    'C-C': (25.9, 4.1, 14.2, 1.9),
    'B-B': (32.8, 8.5, 15.9, 2.5),
    'K-P': (47.7, 6.2, 29.6, 4.9),
    'C-G': (66.4, 4.1, 137.1, 19.3),
}


@pytest.fixture(scope='module')
def errors():
    t = pd.read_csv(F)
    return t[t.dataset == 'all']


@pytest.mark.parametrize('name', TABLE2)
def test_all_runs(errors, name):
    t = errors[errors.formulation == name]
    got = []
    for met in ('mape_cd', 'mape_vt'):
        x = t[t.metric == met].value
        assert len(x) == 20
        got += [round(x.mean(), 1), round(x.std(ddof=1), 1)]
    assert tuple(got) == TABLE2[name]


def test_tatsii_note():
    # Table 3 note: Tatsii et al. on the held-out fiber runs
    t = pd.read_csv(F)
    t = t[(t.formulation == 'Tatsii (2024)') & (t.dataset == 'Tatsii fibers')]
    cd = t[t.metric == 'mape_cd'].value.mean()
    vt = t[t.metric == 'mape_vt'].value.mean()
    assert (round(cd, 1), round(vt, 1)) == (11.6, 10.1)
