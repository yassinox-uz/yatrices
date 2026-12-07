"""Tests for the capabilities added after 0.0.6: Python parity, slicing, scalar
arithmetic, constructors, element-wise functions, softmax and views.
NumPy is the reference for every number."""
import math

import numpy as np
import pytest

import yatricespy as yt


@pytest.fixture(params=[yt.Vec, yt.Vecf], ids=["Vec", "Vecf"])
def V(request):
    return request.param


def close(a, b, V):
    tol = 1e-12 if V is yt.Vec else 1e-5
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=tol, atol=tol)


def test_parity_statistics(V):
    v = V([3, -1, 4, -1, 5])
    a = np.array([3, -1, 4, -1, 5], dtype=float)
    assert v.argmin() == np.argmin(a) and v.argmax() == np.argmax(a)
    assert v.prod() == np.prod(a)
    assert math.isclose(v.variance(), a.var(ddof=1), rel_tol=1e-6)
    assert math.isclose(v.variance(sample=False), a.var(), rel_tol=1e-6)
    assert math.isclose(v.stddev(), a.std(ddof=1), rel_tol=1e-6)
    assert v.count_nonzero() == 5 and V([0, 1e-9, 2]).count_nonzero(tol=1e-6) == 1
    assert not v.has_nan() and V([1, math.nan]).has_nan()


def test_parity_geometry(V):
    x, y = V([1, 2, 3]), V([4, 6, 3])
    a, b = np.array([1, 2, 3.0]), np.array([4, 6, 3.0])
    assert math.isclose(yt.distance(x, y), np.linalg.norm(a - b), rel_tol=1e-6)
    assert yt.distance1(x, y) == np.abs(a - b).sum()
    assert yt.distance_inf(x, y) == np.abs(a - b).max()
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    assert math.isclose(yt.cosine_similarity(x, y), cos, rel_tol=1e-6)
    assert close(yt.lincomb(2, x, -1, y), 2 * a - b, V)
    assert close(yt.lerp(x, y, 0.25), 0.75 * a + 0.25 * b, V)
    assert close(x.normalised(), a / np.linalg.norm(a), V)
    x.normalise()
    assert math.isclose(x.norm2(), 1, rel_tol=1e-6)
    with pytest.raises(yt.ZeroVectorError):
        V(3).normalised()


def test_equality(V):
    assert V([1, 2]) == V([1, 2])
    assert V([1, 2]) != V([1, 3])
    assert V([1, 2]) != V([1, 2, 3])


def test_buffer_shares_memory(V):
    v = V([1, 2, 3])
    a = np.asarray(v)
    assert a.dtype == (np.float64 if V is yt.Vec else np.float32)
    a[0] = 10
    assert v[0] == 10
    v[2] = 30
    assert a[2] == 30
    assert np.asarray(V([])).shape == (0,)


def test_matrix_buffer_and_rows():
    A = yt.Matrix([[1, 2, 3], [4, 5, 6]])
    a = np.asarray(A)
    assert a.shape == (2, 3) and a[1, 2] == 6
    a[0, 0] = 7
    assert A[0, 0] == 7
    r = A.row(1)
    r.scale(10)
    assert A.tolist() == [[7, 2, 3], [40, 50, 60]]
    assert np.asarray(r).tolist() == [40, 50, 60]
    A.row(0).assign(yt.Vec([0, 0, 0]))
    A.row(0).__iadd__(A.row(1))
    assert A.row(0).tolist() == [40, 50, 60]
    assert A.col(1).tolist() == [50, 50]
    assert A.row(-1).tolist() == [40, 50, 60]
    with pytest.raises(yt.IndexError):
        A.row(2)


def test_view_keeps_owner_alive(V):
    w = V([1, 2, 3, 4]).view(1, 3)
    assert w.tolist() == [2, 3]
    w[0] = 9
    assert w.to_vec().tolist() == [9, 3]
    with pytest.raises(yt.InvalidArgumentError):
        V([1, 2]).view(0, 3)


def test_slicing(V):
    v = V([10, 11, 12, 13, 14, 15])
    a = np.array([10, 11, 12, 13, 14, 15], dtype=float)
    for s in (slice(1, 4), slice(None, None, 2), slice(-3, None), slice(None, None, -1),
              slice(5, 0, -2), slice(4, 2), slice(-100, 100)):
        assert v[s].tolist() == a[s].tolist(), s
    v[1:3] = 0
    assert v.tolist() == [10, 0, 0, 13, 14, 15]
    v[::2] = [1, 2, 3]
    assert v.tolist() == [1, 0, 2, 13, 3, 15]
    v[-2:] = V([7, 8])
    assert v.tolist() == [1, 0, 2, 13, 7, 8]
    with pytest.raises(yt.SizeMismatchError):
        v[0:2] = [1, 2, 3]
    assert v.head(2).tolist() == [1, 0] and v.tail(1).tolist() == [8]
    assert v.reversed().tolist() == [8, 7, 13, 2, 0, 1]
    v.reverse()
    assert v.tolist() == [8, 7, 13, 2, 0, 1]


def test_scalar_arithmetic(V):
    v = V([1, 2, 3])
    assert (v + 1).tolist() == [2, 3, 4]
    assert (1 + v).tolist() == [2, 3, 4]
    assert (v - 1).tolist() == [0, 1, 2]
    assert (10 - v).tolist() == [9, 8, 7]
    v += 2
    v -= 1
    assert v.tolist() == [2, 3, 4]
    assert (v ** 2).tolist() == [4, 9, 16]
    assert abs(V([-1, 2])).tolist() == [1, 2]


def test_constructors(V):
    assert V.zeros(2).tolist() == [0, 0]
    assert V.full(2, 3.5).tolist() == [3.5, 3.5]
    assert V.arange(4).tolist() == np.arange(4).tolist()
    assert V.arange(1, 2, 0.25).tolist() == np.arange(1, 2, 0.25).tolist()
    assert V.arange(5, 0, -2).tolist() == np.arange(5, 0, -2).tolist()
    with pytest.raises(yt.InvalidArgumentError):
        V.arange(0, 1, 0)
    r = V.random(500, seed=7)
    assert r == V.random(500, seed=7)
    assert 0 <= r.min() and r.max() < 1
    assert yt.concat(V([1]), V([2, 3])).tolist() == [1, 2, 3]


def test_astype():
    v = yt.Vec([0.1, 2])
    f = v.astype("float32")
    assert isinstance(f, yt.Vecf)
    assert isinstance(f.astype(np.float64), yt.Vec)
    assert isinstance(v.astype(float), yt.Vec)
    assert math.isclose(f[0], 0.1, rel_tol=1e-6)
    with pytest.raises(yt.InvalidArgumentError):
        v.astype("int32")


def test_elementwise(V):
    a = np.array([-2.0, 0.5, 3.0])
    v = V(a)
    assert close(yt.abs(v), np.abs(a), V)
    assert close(yt.square(v), a * a, V)
    assert close(yt.sqrt(yt.abs(v)), np.sqrt(np.abs(a)), V)
    assert close(yt.exp(v), np.exp(a), V)
    assert close(yt.log(yt.abs(v)), np.log(np.abs(a)), V)
    assert close(yt.pow(yt.abs(v), 1.5), np.abs(a) ** 1.5, V)
    assert close(yt.clip(v, 0, 1), np.clip(a, 0, 1), V)
    assert yt.sign(v).tolist() == np.sign(a).tolist()
    with pytest.raises(yt.InvalidArgumentError):
        yt.clip(v, 1, 0)


def test_softmax_family(V):
    a = np.array([1.0, 2.0, 3.0])
    p = np.exp(a) / np.exp(a).sum()
    assert close(yt.softmax(V(a)), p, V)
    assert close(yt.log_softmax(V(a)), np.log(p), V)
    assert math.isclose(yt.logsumexp(V(a)), np.log(np.exp(a).sum()), rel_tol=1e-6)
    assert math.isclose(yt.logsumexp(V([1000, 1000])), 1000 + math.log(2), rel_tol=1e-6)
    assert yt.softmax(V([1000, 1000])).tolist() == [0.5, 0.5]
    assert yt.sigmoid(V([-1000, 0, 1000])).tolist() == [0, 0.5, 1]
