"""Tests for the 0.0.7 products and factories. NumPy is the reference for every number."""
import numpy as np
import pytest

import yatricespy as yt


@pytest.fixture(params=[(yt.Matrix, yt.Vec, 1e-12), (yt.Matrixf, yt.Vecf, 1e-4)],
                ids=["Matrix", "Matrixf"])
def MVT(request):
    return request.param


def test_matvec_matches_numpy(MVT):
    M, V, tol = MVT
    A = M.random(13, 40, seed=1, low=-1, high=1)
    x = V.random(40, 2)
    expected = np.asarray(A) @ np.asarray(x)
    np.testing.assert_allclose(np.asarray(yt.matvec(A, x)), expected, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(A @ x), expected, rtol=tol, atol=tol)


def test_matvec_transposed_matches_numpy(MVT):
    M, V, tol = MVT
    A = M.random(13, 40, seed=1)
    x = V.random(13, 2)
    np.testing.assert_allclose(np.asarray(yt.matvec_transposed(A, x)),
                               np.asarray(A).T @ np.asarray(x), rtol=tol, atol=tol)


def test_matmul_matches_numpy_and_naive(MVT):
    M, _, tol = MVT
    A = M.random(37, 70, seed=3, low=-1, high=1)
    B = M.random(70, 301, seed=4, low=-1, high=1)
    expected = np.asarray(A) @ np.asarray(B)
    np.testing.assert_allclose(np.asarray(A @ B), expected, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(yt.matmul(A, B)), expected, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(yt.matmul_naive(A, B)), expected, rtol=tol, atol=tol)


def test_shape_errors(MVT):
    M, V, _ = MVT
    A = M(2, 3)
    with pytest.raises(yt.ShapeMismatchError):
        A @ A
    with pytest.raises(yt.ShapeMismatchError):
        A @ V([1, 2])
    with pytest.raises(yt.NotSquareError):
        yt.matrix_power(A, 2)


def test_gemv_in_place(MVT):
    M, V, _ = MVT
    A = M([[1, 2, 3], [4, 5, 6]])
    x = V([1, 0, -1])
    y = V([1, 1])
    yt.gemv(2.0, A, x, 3.0, y)
    assert y.tolist() == [-1.0, -1.0]
    y_nan = V([float("nan"), float("nan")])
    yt.gemv(1.0, A, x, 0.0, y_nan)
    assert y_nan.tolist() == [-2.0, -2.0]


def test_outer_gram_power(MVT):
    M, V, tol = MVT
    u, v = V([1, 2]), V([3, 4, 5])
    assert yt.outer(u, v) == M([[3, 4, 5], [6, 8, 10]])
    A = M.random(20, 9, seed=5)
    np.testing.assert_allclose(np.asarray(yt.gram(A)), np.asarray(A).T @ np.asarray(A),
                               rtol=tol, atol=tol)
    F = M([[1, 1], [1, 0]])
    assert yt.matrix_power(F, 10) == M([[89, 55], [55, 34]])
    assert yt.matrix_power(F, 0) == M.identity(2)


def test_factories_and_equality(MVT):
    M, V, _ = MVT
    assert M.identity(2) == M([[1, 0], [0, 1]])
    assert M.zeros(1, 2) == M([[0, 0]])
    assert M.ones(2, 1) == M([[1], [1]])
    assert M.full(1, 1, 7) == M([[7]])
    assert M.diag(V([2, 3])) == M([[2, 0], [0, 3]])
    assert M.random(3, 4, 9).flatten() == V.random(12, 9)
    assert M([[1, 2]]) != M([[1, 3]])
    assert M(2, 3) != M(3, 2)


def test_min_max_propagate_nan(MVT):
    M, V, _ = MVT
    assert np.isnan(V([1, float("nan"), -3]).min())
    assert np.isnan(M([[1, 2], [float("nan"), 4]]).max())
