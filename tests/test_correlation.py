import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sr3d  # noqa: E402

# For a sphere Phi = Phi_perp = CSF = p = 1 and eps = 0, so eq. (18) reduces
# to 24/Re + 3/sqrt(Re) + 0.42*10**(a - b), with 10**(-0.1156) = 0.766302.
CN_SPHERE = 0.42*0.766302
SPHERE = dict(Phi=1.0, Phi_perp=1.0, CSF=1.0, p=1.0, eps=0.0)


@pytest.mark.parametrize('Re, expected', [
    (1.0, 24.0 + 3.0 + CN_SPHERE),
    (100.0, 0.24 + 0.3 + CN_SPHERE),
    (1e4, 0.0024 + 0.03 + CN_SPHERE),
])
def test_sphere(Re, expected):
    assert sr3d.cd(Re, **SPHERE) == pytest.approx(expected, rel=1e-5)


def test_correction_range():
    # eq. (18) keeps delta between a - b (CSF = 1) and 1 - b (CSF -> 0)
    assert sr3d.delta(1.0) == pytest.approx(-0.1156, abs=1e-12)
    assert sr3d.delta(0.0) == pytest.approx(0.1498, abs=1e-12)


def test_weight():
    # a fiber (p = 100, eps = 0.95) gets the slender-body term, a thin
    # plate (p = 100, eps = 0.1) does not
    assert sr3d.w(100.0, 0.95) == pytest.approx(0.9965, abs=1e-4)
    assert sr3d.w(100.0, 0.10) < 1e-15
    # SR-2D: an edge-on plate seen alike by the three cameras is not a fiber
    assert sr3d.w(100.0, 0.95, d_spread=1.05) < 0.25


def test_vt_inverts_cd():
    d = dict(Phi=0.6, Phi_perp=0.8, CSF=0.3, p=4.0, eps=0.4)
    nu, D = 1e-5, 2e-3
    for Re0 in (2.0, 50.0, 3000.0):
        X = sr3d.cd(Re0, **d)*Re0**2
        assert sr3d.vt(X, nu, D, **d) == pytest.approx(Re0*nu/D, rel=1e-8)


def test_2d_circle_equals_sphere():
    # a circular silhouette, alike from every camera, is the 2D sphere
    re = np.array([1.0, 100.0, 1e4])
    c2 = sr3d.cd_2d(re, Phi2=1.0, Phi_perp2=1.0, CSF2=1.0, p2=1.0,
                    eps2=0.0, d_spread=1.0)
    assert c2 == pytest.approx(sr3d.cd(re, **SPHERE), rel=1e-12)
