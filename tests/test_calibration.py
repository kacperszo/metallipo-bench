"""Experiment D calibration methods."""
import numpy as np
import pytest

from src.models.calibration import calibrate, tanimoto, variance_components


def test_offset_and_knn_k1_agree():
    yh_rest, yh_a, y_a = np.array([1.0, 2.0]), np.array([0.5]), np.array([1.5])
    sim = np.array([[0.2], [0.9]])
    off = calibrate("offset", 1, yh_rest, yh_a, y_a, sim)
    knn = calibrate("res_knn", 1, yh_rest, yh_a, y_a, sim)
    assert np.allclose(off, yh_rest + 1.0) and np.allclose(knn, off)


def test_knn_weights_by_similarity():
    p = calibrate("res_knn", 2, np.array([0.0]), np.array([0.0, 0.0]), np.array([1.0, 3.0]),
                  np.array([[1.0, 0.0]]))
    assert p[0] == pytest.approx(1.0)
    p0 = calibrate("res_knn", 2, np.array([0.0]), np.array([0.0, 0.0]), np.array([1.0, 3.0]),
                   np.array([[0.0, 0.0]]))
    assert p0[0] == pytest.approx(2.0)  # no similarity: plain mean


def test_eb_shrinks_between_none_and_offset():
    yh, ya = np.array([0.0]), np.array([2.0])
    p = calibrate("eb", 1, yh, np.array([0.0]), ya, None, eb_w=0.25)
    assert p[0] == pytest.approx(0.5)


def test_variance_components_recover_simulation():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(400), 6)
    r = rng.normal(0, 0.8, 400)[g] + rng.normal(0, 0.5, len(g))
    tau2, sigma2 = variance_components(r, g)
    assert tau2 == pytest.approx(0.64, rel=0.15) and sigma2 == pytest.approx(0.25, rel=0.1)


def test_tanimoto():
    a = np.array([[1, 1, 0, 0]], bool)
    b = np.array([[1, 0, 0, 0], [0, 0, 1, 1]], bool)
    assert np.allclose(tanimoto(a, b), [[0.5, 0.0]])
