"""Tests for the features update: Mask, ordering, comparisons, fancy indexing, Matrix slicing,
element-wise maths on matrices, pickling, NumPy interop and CSV files. Checked against NumPy."""

import copy
import math
import pickle

import numpy as np
import pytest

import yatricespy as yt


# ---- Vec: ordering ----------------------------------------------------------------------

def test_sort_and_argsort():
    v = yt.Vec([3, 1, 2])
    assert yt.sort(v).tolist() == [1, 2, 3]
    assert yt.sort(v, descending=True).tolist() == [3, 2, 1]
    assert v.tolist() == [3, 1, 2]          # yt.sort makes a copy
    v.sort()
    assert v.tolist() == [1, 2, 3]          # v.sort() works in place
    assert yt.argsort(yt.Vec([3, 1, 2])) == [1, 2, 0]
    w = yt.Vec([2.0, float("nan"), -1.0])
    s = yt.sort(w)
    assert s[0] == -1 and s[1] == 2 and math.isnan(s[2])


def test_cumulative_and_unique():
    x = np.array([1.0, 3.0, 3.0, -2.0, 5.0])
    v = yt.Vec(x)
    np.testing.assert_allclose(yt.cumsum(v), np.cumsum(x))
    np.testing.assert_allclose(v.cumprod(), np.cumprod(x))
    np.testing.assert_allclose(yt.diff(v), np.diff(x))
    np.testing.assert_allclose(yt.unique(v), np.unique(x))
    assert yt.median(v) == np.median(x)
    for q in (0, 10, 25, 50, 90, 100):
        assert yt.percentile(v, q) == pytest.approx(np.percentile(x, q))
    with pytest.raises(yt.EmptyVectorError):
        yt.median(yt.Vec([]))
    with pytest.raises(yt.InvalidArgumentError):
        yt.percentile(v, 150)


# ---- Vec: masks and fancy indexing -----------------------------------------------------

def test_comparisons_give_masks():
    v = yt.Vec([1, 5, 3])
    m = v > 2
    assert isinstance(m, yt.Mask)
    assert m.tolist() == [False, True, True]
    assert (v <= 3).tolist() == [True, False, True]
    assert (2 < v).tolist() == [False, True, True]      # Python turns it into v > 2
    assert (v < yt.Vec([2, 2, 2])).tolist() == [True, False, False]
    assert m.count() == 2 and m.any() and not m.all()
    assert ((v > 2) & (v < 4)).tolist() == [False, False, True]
    assert ((v < 2) | (v > 4)).tolist() == [True, True, False]
    assert (~m).tolist() == [True, False, False]
    assert v == yt.Vec([1, 5, 3])                       # == still gives one bool
    assert yt.equal(v, 5.0).tolist() == [False, True, False]
    np.testing.assert_array_equal(np.asarray(m), np.array([False, True, True]))


def test_mask_and_list_indexing():
    v = yt.Vec([10, 20, 30, 40])
    assert v[v > 15].tolist() == [20, 30, 40]
    assert v[[0, 2, -1]].tolist() == [10, 30, 40]
    assert v[[True, False, True, False]].tolist() == [10, 30]
    v[v > 25] = 0
    assert v.tolist() == [10, 20, 0, 0]
    v[[0, 1]] = yt.Vec([1, 2])
    assert v.tolist() == [1, 2, 0, 0]
    v[[3]] = 9
    assert v.tolist() == [1, 2, 0, 9]
    assert v[::-1].tolist() == [9, 0, 2, 1]
    with pytest.raises(yt.IndexError):
        v[[7]]
    assert yt.where(v > 1, v, 0.0).tolist() == [0, 2, 0, 9]
    assert yt.take(v, [3, 0]).tolist() == [9, 1]
    assert yt.find(v, 2.0) == 1 and yt.find(v, 5.0) == -1
    assert 9 in v and 5 not in v


def test_no_resizing_from_python():
    # Resizing could free memory that a NumPy array or a view still uses (roadmap E7).
    for name in ("insert", "erase", "push_back", "resize", "append"):
        assert not hasattr(yt.Vec, name) and not hasattr(yt.Vecf, name)
    for name in ("insert_row", "insert_col", "append_row", "append_col", "erase_row", "erase_col"):
        assert not hasattr(yt.Matrix, name) and not hasattr(yt.Matrixf, name)


@pytest.mark.parametrize("V", [yt.Vec, yt.Vecf])
def test_changed_copies_of_a_vector(V):
    v = V([1, 2, 3])
    shared = np.asarray(v)
    for i in (0, 1, 3, -1, 100, -100):
        expected = [1.0, 2.0, 3.0]
        expected.insert(i, 9.0)
        assert v.inserted(i, 9).tolist() == expected
    assert v.inserted(1, 7, 8).tolist() == [1, 7, 8, 2, 3]
    assert v.inserted(1, [7, 8]) == v.inserted(1, V([7, 8])) == v.inserted(1, np.array([7.0, 8.0]))
    assert v.inserted(1) == v
    assert v.appended(4).tolist() == [1, 2, 3, 4]
    assert v.appended(4, [5, 6]).tolist() == [1, 2, 3, 4, 5, 6]
    assert V([]).appended(1).tolist() == [1]
    assert v.erased(0).tolist() == [2, 3] and v.erased(-1).tolist() == [1, 2]
    assert v.erased(0, 2).tolist() == [3] and v.erased(2, 1) == v and v.erased(1, 99).tolist() == [1]
    with pytest.raises(yt.IndexError):
        v.erased(3)
    assert isinstance(v.inserted(0, 1), V)
    assert v.tolist() == [1, 2, 3] and shared.tolist() == [1, 2, 3]
    assert np.shares_memory(shared, np.asarray(v))


@pytest.mark.parametrize("M", [yt.Matrix, yt.Matrixf])
def test_changed_copies_of_a_matrix(M):
    a = np.arange(6.0).reshape(2, 3)
    A = M(a)
    for i in (0, 1, 2, -1):
        np.testing.assert_array_equal(A.inserted_row(i, [7, 8, 9]), np.insert(a, i, [7, 8, 9], axis=0))
    for j in (0, 1, 3, -1):
        np.testing.assert_array_equal(A.inserted_col(j, [7, 8]), np.insert(a, j, [7, 8], axis=1))
    for i in (0, 1, -1):
        np.testing.assert_array_equal(A.erased_row(i), np.delete(a, i, axis=0))
    for j in (0, 1, 2, -1):
        np.testing.assert_array_equal(A.erased_col(j), np.delete(a, j, axis=1))
    np.testing.assert_array_equal(A.appended_row(np.array([7.0, 8.0, 9.0])), np.vstack([a, [7, 8, 9]]))
    np.testing.assert_array_equal(A.appended_col(1), np.hstack([a, np.ones((2, 1))]))
    assert M(0, 0).appended_row([1, 2]).tolist() == [[1, 2]]
    assert A.erased_row(0).erased_row(0).shape == (0, 3)
    with pytest.raises(yt.SizeMismatchError):
        A.appended_row([1, 2])
    with pytest.raises(yt.SizeMismatchError):
        A.inserted_col(0, [1, 2, 3])
    with pytest.raises(yt.IndexError):
        A.inserted_row(3, [7, 8, 9])
    with pytest.raises(yt.IndexError):
        A.erased_col(3)
    np.testing.assert_array_equal(A, a)


@pytest.mark.parametrize("n", [1, 2, 3, 10, 101, 1000])
def test_percentile_matches_numpy(n):
    x = np.round(np.random.default_rng(n).normal(size=n), 1)     # rounding makes repeated values
    v = yt.Vec(x)
    for q in (0, 1, 25, 37.5, 50, 99, 100):
        assert yt.percentile(v, q) == pytest.approx(np.percentile(x, q), abs=1e-12)
    np.testing.assert_array_equal(v, x)                          # v itself is not reordered
    x[n // 2] = np.nan
    assert math.isnan(yt.median(yt.Vec(x)))


# ---- Vec: operators and functions -------------------------------------------------------

def test_more_operators():
    a = yt.Vec([6.0, -7.0, 9.0])
    b = yt.Vec([3.0, 2.0, 4.0])
    x, y = np.asarray(a).copy(), np.asarray(b).copy()
    np.testing.assert_allclose(a * b, x * y)
    np.testing.assert_allclose(a / b, x / y)
    np.testing.assert_allclose(12 / b, 12 / y)
    np.testing.assert_allclose(a // b, x // y)
    np.testing.assert_allclose(a // 4, x // 4)
    np.testing.assert_allclose(a % b, x % y)
    np.testing.assert_allclose(a % 4, x % 4)
    c = a.copy()
    c *= b
    np.testing.assert_allclose(c, x * y)
    c /= b
    np.testing.assert_allclose(c, x)
    np.testing.assert_allclose(round(yt.Vec([1.234, 5.678]), 1), [1.2, 5.7])
    assert f"{yt.Vec([1, 2.5]):.2f}" == "[1.00, 2.50]"


def test_new_functions_match_numpy():
    x = np.linspace(-2, 2, 9)
    v = yt.Vec(x)
    for ours, theirs in [(yt.sin, np.sin), (yt.cos, np.cos), (yt.tan, np.tan),
                         (yt.tanh, np.tanh), (yt.floor, np.floor), (yt.ceil, np.ceil)]:
        np.testing.assert_allclose(ours(v), theirs(x))
    np.testing.assert_allclose(yt.relu(v), np.maximum(x, 0))
    np.testing.assert_allclose(yt.maximum(v, 0.5), np.maximum(x, 0.5))
    np.testing.assert_allclose(yt.minimum(v, yt.Vec(-x)), np.minimum(x, -x))
    assert yt.isnan(yt.Vec([1, float("nan")])).tolist() == [False, True]


# ---- Matrix: slicing and iteration ------------------------------------------------------

def test_matrix_slicing_matches_numpy():
    X = np.arange(12, dtype=float).reshape(3, 4)
    A = yt.Matrix(X)
    assert A[1, 2] == X[1, 2]
    np.testing.assert_array_equal(A[1], X[1])
    np.testing.assert_array_equal(A[-1], X[-1])
    np.testing.assert_array_equal(A[:, 0], X[:, 0])
    np.testing.assert_array_equal(A[1, 1:3], X[1, 1:3])
    np.testing.assert_array_equal(A[0:2, 1:4], X[0:2, 1:4])
    np.testing.assert_array_equal(A[::-1, ::2], X[::-1, ::2])
    np.testing.assert_array_equal(A[1:], X[1:])
    np.testing.assert_array_equal(A[A > 6], X[X > 6])
    row = A[0]
    row[0] = 99                      # A[i] is a view, like NumPy
    assert A[0, 0] == 99


def test_list_is_not_a_matrix_index():
    A = yt.Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    with pytest.raises(TypeError):
        A[[0, 2]]
    with pytest.raises(TypeError):
        A[[0, 1]] = 9
    with pytest.raises(TypeError):
        (A > 2)[[0, 2]]
    assert A[0, 2] == 3 and A[-1, -1] == 9
    assert (A > 2)[0, 2] is True
    assert A[0:2, 1].tolist() == [2, 5]


def test_matrix_setitem():
    A = yt.Matrix.zeros(3, 3)
    A[:, 0] = 1
    A[0, :] = yt.Vec([5, 6, 7])
    A[1:3, 1:3] = [[1, 2], [3, 4]]
    A[2] = 8
    assert A.tolist() == [[5, 6, 7], [1, 1, 2], [8, 8, 8]]
    A[A > 6] = 0
    assert A.tolist() == [[5, 6, 0], [1, 1, 2], [0, 0, 0]]
    with pytest.raises(yt.SizeMismatchError):
        A[0, :] = yt.Vec([1, 2])
    with pytest.raises(TypeError):
        A[[0, 1], 0]


def test_matrix_iteration_and_contains():
    A = yt.Matrix([[1, 2], [3, 4]])
    assert [r.tolist() for r in A] == [[1, 2], [3, 4]]
    assert 4 in A and 5 not in A


# ---- Matrix: new methods and functions --------------------------------------------------

def test_matrix_pieces():
    A = yt.Matrix([[1, 2, 3], [4, 5, 6]])
    assert A.block(0, 1, 2, 2).tolist() == [[2, 3], [5, 6]]
    B = A.copy()
    B.set_row(0, yt.Vec([0, 0, 0]))
    B.set_col(-1, yt.Vec([9, 9]))
    assert B.tolist() == [[0, 0, 9], [4, 5, 9]]
    H = yt.hstack([A, A])
    V = yt.vstack([A, A])
    np.testing.assert_array_equal(H, np.hstack([np.asarray(A)] * 2))
    np.testing.assert_array_equal(V, np.vstack([np.asarray(A)] * 2))
    left, right = yt.hsplit(A, 1)
    assert left.shape == (2, 1) and right.shape == (2, 2)
    with pytest.raises(yt.ShapeMismatchError):
        yt.hstack([A, yt.Matrix(3, 1)])


def test_matrix_axis_statistics_match_numpy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 5))
    A = yt.Matrix(X)
    np.testing.assert_allclose(A.min_rows(), X.min(axis=1))
    np.testing.assert_allclose(A.max_cols(), X.max(axis=0))
    assert A.argmin_cols() == list(X.argmin(axis=0))
    assert A.argmax_rows() == list(X.argmax(axis=1))
    assert A.argmax() == np.unravel_index(X.argmax(), X.shape)
    np.testing.assert_allclose(A.var_cols(), X.var(axis=0, ddof=1))
    np.testing.assert_allclose(A.std_rows(sample=False), X.std(axis=1))
    np.testing.assert_allclose(yt.norm_fro(A), np.linalg.norm(X))
    np.testing.assert_allclose(yt.norm1(A), np.linalg.norm(X, 1))
    np.testing.assert_allclose(yt.norm_inf(A), np.linalg.norm(X, np.inf))
    np.testing.assert_allclose(yt.row_norms(A), np.linalg.norm(X, axis=1))
    np.testing.assert_allclose(yt.col_norms(A), np.linalg.norm(X, axis=0))


def test_matrix_elementwise_matches_numpy():
    X = np.array([[-1.5, 0.0, 2.0], [3.0, -4.0, 0.5]])
    A = yt.Matrix(X)
    np.testing.assert_allclose(yt.abs(A), np.abs(X))
    np.testing.assert_allclose(yt.exp(A), np.exp(X))
    np.testing.assert_allclose(yt.relu(A), np.maximum(X, 0))
    np.testing.assert_allclose(yt.clip(A, -1, 1), np.clip(X, -1, 1))
    np.testing.assert_allclose(yt.sigmoid(A), 1 / (1 + np.exp(-X)))
    np.testing.assert_allclose(A * A, X * X)
    np.testing.assert_allclose(A + 1, X + 1)
    np.testing.assert_allclose(1 - A, 1 - X)
    np.testing.assert_allclose(2 / yt.Matrix([[1, 4]]), [[2, 0.5]])
    S = yt.softmax_rows(A)
    E = np.exp(X - X.max(axis=1, keepdims=True))
    np.testing.assert_allclose(S, E / E.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(yt.Vec([1, 2]) @ yt.Matrix([[1, 2], [3, 4]]), [7, 10])
    B = A.copy()
    B += 1
    B -= 1
    np.testing.assert_allclose(B, X)


# ---- Pickle, copy, NumPy, CSV, version ---------------------------------------------------

@pytest.mark.parametrize("obj", [
    yt.Vec([1, 2, 3]), yt.Vecf([1, 2]), yt.Matrix([[1, 2], [3, 4]]), yt.Matrixf(2, 3, 1.5),
    yt.Mask([True, False]), yt.Vec([]),
])
def test_pickle_round_trip(obj):
    back = pickle.loads(pickle.dumps(obj))
    assert type(back) is type(obj)
    assert back == obj
    assert copy.deepcopy(obj) == obj


def test_numpy_array_protocol():
    v = yt.Vec([1, 2, 3])
    a = np.asarray(v)
    a[0] = 10                         # shares memory
    assert v[0] == 10
    b = np.array(v, dtype=np.float32)
    assert b.dtype == np.float32
    c = v.__array__(copy=True)
    c[1] = -1
    assert v[1] == 2
    del v
    assert a.tolist() == [10, 2, 3]   # the array keeps the vector alive
    A = yt.Matrix([[1, 2], [3, 4]])
    assert np.asarray(A).shape == (2, 2)


def test_csv_round_trip(tmp_path):
    v = yt.Vec([1.5, -2.25, 1 / 3])
    A = yt.Matrix([[1, 2, 3], [0.1, -5, 1e-7]])
    yt.save_csv(v, str(tmp_path / "v.csv"))
    yt.save_csv(A, str(tmp_path / "A.csv"))
    assert yt.load_vec_csv(str(tmp_path / "v.csv")) == v
    assert yt.load_matrix_csv(str(tmp_path / "A.csv")) == A
    np.testing.assert_allclose(np.loadtxt(tmp_path / "A.csv", delimiter=","), A)
    with pytest.raises(yt.FileError):
        yt.load_vec_csv(str(tmp_path / "missing.csv"))
    with pytest.raises(OSError):
        yt.load_vec_csv(str(tmp_path / "missing.csv"))


def test_version():
    assert yt.__version__ == yt.version()
    assert yt.__version__.count(".") == 2
