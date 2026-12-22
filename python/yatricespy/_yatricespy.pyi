"""yatricespy 0.0.8: Python front end of YatricesEngine (type stub).

Using it, the NumPy way
-----------------------
    import yatricespy as yt          # like: import numpy as np

    x = yt.Vec([1, 2, 3])            # like: np.array([1, 2, 3])
    y = yt.Vec([4, 5, 6])
    x + y                            # Vec([5, 7, 9])
    2 * x                            # Vec([2, 4, 6])
    x @ y                            # 32.0, the dot product
    x.norm2()                        # length, like np.linalg.norm(x)

    A = yt.Matrix([[1, 2, 3], [4, 5, 6]])
    A.shape                          # (2, 3)
    A[1, 2]                          # 6.0
    A.T                              # transpose, like A.T in NumPy
    A.mean_cols()                    # like A.mean(axis=0)

    x[x > 1]                         # Vec([2, 3]), chosen with a Mask
    A[:, 1]                          # Vec([2, 5]), a column
    x.inserted(1, 9)                 # Vec([1, 9, 2, 3]), a new vector, like np.insert
"""

import builtins
from collections.abc import Callable, Iterable, Iterator
from typing import ClassVar, Self, overload

class _VecBase:
    """Methods shared by Vec (float64) and Vecf (float32). Not meant to be used directly."""
    dtype: ClassVar[str]
    """Name of the number type: "float64" for Vec and Matrix, "float32" for Vecf and Matrixf."""
    alignment: ClassVar[int]
    """Memory alignment of the data, in bytes, chosen by the engine so that its loops can run fast."""
    @staticmethod
    def default_tolerance() -> float:
        """Tolerance that allclose uses when you give none. It depends on the number type (float32 needs a looser one than float64)."""
    def size(self) -> int:
        """Number of elements. Example: Vec([1, 2, 3]).size() is 3."""
    def empty(self) -> bool:
        """True when the vector has no elements."""
    def __len__(self) -> int:
        """Same as size(), so len(v) works."""
    def __getitem__(self, i: int) -> float:
        """v[i] reads element i. Negative indices count from the end, so v[-1] is the last. Raises IndexError (yt.IndexError) when i is out of range."""
    def __setitem__(self, i: int, value: float) -> None:
        """v[i] = value writes element i, with the same index rules as reading."""
    def __iter__(self) -> Iterator[float]:
        """Lets you loop over the vector (for x in v) and build lists (list(v))."""
    def tolist(self) -> list[float]:
        """Copy the elements into a plain Python list of floats. Example: Vec([1, 2]).tolist() is [1.0, 2.0]."""
    def fill(self, value: float) -> None:
        """Set every element to value, in place. Returns nothing."""
    def scale(self, alpha: float) -> None:
        """Multiply every element by alpha, in place. Example: v = Vec([1, 2]); v.scale(3) makes v equal to [3, 6]."""
    def norm1(self) -> float:
        """Sum of the absolute values, |x1| + |x2| + ... Example: Vec([3, -4]).norm1() is 7."""
    def norm2(self) -> float:
        """Euclidean length, sqrt(x1^2 + x2^2 + ...), computed so that it does not overflow. Example: Vec([3, -4]).norm2() is 5. Like np.linalg.norm(x)."""
    def norm_inf(self) -> float:
        """Largest absolute value. Example: Vec([3, -4]).norm_inf() is 4."""
    def sum(self) -> float:
        """Sum of the elements, added in pairs to keep rounding errors small."""
    def mean(self) -> float:
        """Average of the elements. Raises EmptyVectorError when the vector is empty."""
    def min(self) -> float:
        """Smallest element. Raises EmptyVectorError when the vector is empty."""
    def max(self) -> float:
        """Largest element. Raises EmptyVectorError when the vector is empty."""
    def all_finite(self) -> bool:
        """False if any element is NaN or infinite, True otherwise."""
    def argmin(self) -> int:
        """Index of the smallest element; the first NaN wins. Example: Vec([3, -1, 4]).argmin() is 1. Raises EmptyVectorError when empty."""
    def argmax(self) -> int:
        """Index of the largest element; the first NaN wins. Example: Vec([3, -1, 4]).argmax() is 2. Raises EmptyVectorError when empty."""
    def prod(self) -> float:
        """Product of the elements. Example: Vec([2, 3, 4]).prod() is 24. The product of no elements is 1."""
    def variance(self, sample: bool = True) -> float:
        """Average squared distance to the mean. sample=True divides by n - 1 (like np.var(x, ddof=1)), sample=False divides by n (like np.var(x))."""
    def stddev(self, sample: bool = True) -> float:
        """Standard deviation, the square root of variance(sample)."""
    def count_nonzero(self, tol: float = 0.0) -> int:
        """How many elements have |x| > tol. Example: Vec([0, 1e-9, 2]).count_nonzero(tol=1e-6) is 1."""
    def has_nan(self) -> bool:
        """True if any element is NaN."""
    def normalise(self) -> None:
        """Divide every element by norm2(), in place, so the length becomes 1. Raises ZeroVectorError on a vector of zeros."""
    def reverse(self) -> None:
        """Reverse the order of the elements, in place."""
    def __eq__(self, other: object) -> bool:
        """True when both vectors have the same size and exactly the same elements. Unlike NumPy, the answer is one bool, not one per element. Use allclose for computed numbers."""
    def __ne__(self, other: object) -> bool:
        """The opposite of ==."""
    # ---- added in the features update ----
    def __lt__(self, other: object) -> Mask:
        """One answer per element: v < w or v < 3. Gives a Mask. Same for <=, > and >=."""
    def __le__(self, other: object) -> Mask: ...
    def __gt__(self, other: object) -> Mask: ...
    def __ge__(self, other: object) -> Mask: ...
    def __contains__(self, x: float) -> bool:
        """3 in v: True if some element equals 3 exactly."""
    def __round__(self, ndigits: int | None = None) -> Self:
        """round(v, 2): every element rounded to 2 digits."""
    def __format__(self, spec: str) -> str:
        """f"{v:.2f}" formats every element with .2f."""
    def __floordiv__(self, other: object) -> Self:
        """v // w or v // 3: floor of the division, like Python's //."""
    def __mod__(self, other: object) -> Self:
        """v % w or v % 3: remainder with the sign of the divisor, like Python's %."""
    def __rtruediv__(self, k: float) -> Self:
        """12 / v: 12 / v[i] for every i."""
    def __array__(self, dtype: object = None, copy: bool | None = None) -> object:
        """A NumPy array sharing this vector's memory: np.asarray(v)."""
    def inserted(self, i: int, *values: float | Iterable[float]) -> Self:
        """A new vector with the value(s) before position i; v is unchanged. Example: Vec([1, 2]).inserted(1, 9) is Vec([1, 9, 2])."""
    def appended(self, *values: float | Iterable[float]) -> Self:
        """A new vector with the value(s) at the end; v is unchanged."""
    @overload
    def erased(self, i: int) -> Self: ...
    @overload
    def erased(self, start: int, stop: int) -> Self:
        """A new vector without element i, or without v[start:stop]; v is unchanged."""
    def sort(self, descending: bool = False) -> None:
        """Sort in place. NaN goes last."""
    def argsort(self, descending: bool = False) -> list[int]:
        """Positions that would sort the vector. Equal values keep their order."""
    def cumsum(self) -> Self:
        """Running sum."""
    def cumprod(self) -> Self:
        """Running product."""

class Vec(_VecBase):
    """Fixed-size vector of float64 values (C++ Vec<double>), like NumPy's default array. Build one from a list, Vec([1, 2, 3]), from a size, Vec(3), or from a size and a value, Vec(3, 7.0). Cannot be mixed with Vecf."""
    @overload
    def __init__(self, n: int) -> None:
        """A vector of n zeros. Example: Vec(3) is [0, 0, 0]."""
    @overload
    def __init__(self, n: int, value: float) -> None:
        """A vector of n copies of value. Example: Vec(3, 7.0) is [7, 7, 7]."""
    @overload
    def __init__(self, values: Iterable[float]) -> None:
        """A copy of a list, or of any sequence of numbers (a 1-D NumPy array works too). Example: Vec([1, 2, 3])."""
    def copy(self) -> Vec:
        """An independent copy: changing one vector does not change the other."""
    @overload
    def __getitem__(self, i: int) -> float:
        """v[i] reads element i. Negative indices count from the end."""
    @overload
    def __getitem__(self, s: slice) -> Vec:
        """v[a:b:c] copies a slice into a new vector, with Python's rules: v[1:4], v[::2], v[::-1]."""
    @overload
    def __setitem__(self, i: int, value: float) -> None:
        """v[i] = value writes element i."""
    @overload
    def __setitem__(self, s: slice, value: float | Vec | Iterable[float]) -> None:
        """v[a:b] = 0 fills the slice; v[a:b] = values copies values in (same length as the slice, otherwise SizeMismatchError)."""
    def normalised(self) -> Vec:
        """A copy of the vector with length 1. Raises ZeroVectorError on a vector of zeros."""
    def head(self, n: int) -> Vec:
        """The first n elements, as a new vector. Raises InvalidArgumentError when n > size."""
    def tail(self, n: int) -> Vec:
        """The last n elements, as a new vector. Raises InvalidArgumentError when n > size."""
    def reversed(self) -> Vec:
        """A new vector with the elements in reverse order."""
    @overload
    def view(self) -> VecView:
        """A view onto the whole vector: no copy is made, and writing through the view changes the vector."""
    @overload
    def view(self, start: int, stop: int) -> VecView:
        """A view onto elements start to stop - 1: no copy is made, and writing through the view changes the vector."""
    def astype(self, dtype: str | type) -> Vec | Vecf:
        """A converted copy: "float32" (or np.float32) gives a Vecf, "float64" (or float, np.float64) gives a Vec."""
    @staticmethod
    def zeros(n: int) -> Vec:
        """n zeros."""
    @staticmethod
    def ones(n: int) -> Vec:
        """n ones."""
    @staticmethod
    def full(n: int, value: float) -> Vec:
        """n copies of value."""
    @staticmethod
    def unit(n: int, k: int) -> Vec:
        """n zeros with a 1 at index k (the k-th basis vector). Raises IndexError when k >= n."""
    @staticmethod
    def linspace(a: float, b: float, n: int) -> Vec:
        """n evenly spaced numbers from a to b, both ends included. Like np.linspace(a, b, n)."""
    @overload
    @staticmethod
    def arange(stop: float) -> Vec:
        """0, 1, 2, ... up to but not including stop. Like np.arange(stop)."""
    @overload
    @staticmethod
    def arange(start: float, stop: float, step: float = 1.0) -> Vec:
        """start, start + step, ... up to but not including stop. Raises InvalidArgumentError when step is 0."""
    @staticmethod
    def random(n: int, seed: int, low: float = 0.0, high: float = 1.0) -> Vec:
        """n uniform random numbers in [low, high). The same seed gives the same numbers on the same compiler."""
    def __abs__(self) -> Vec:
        """abs(v): the absolute value of every element."""
    def __pow__(self, p: float) -> Vec:
        """v ** p: every element to the power p."""
    def __radd__(self, k: float) -> Vec:
        """k + v: k added to every element."""
    def __rsub__(self, k: float) -> Vec:
        """k - v: every element subtracted from k."""
    def axpy(self, alpha: float, x: Vec) -> None:
        """In place: self += alpha * x (the BLAS name 'a x plus y'). Both vectors must have the same size, otherwise SizeMismatchError. Example: v = Vec([1, 1]); v.axpy(2, Vec([1, 2])) makes v equal to [3, 5]."""
    def dot(self, other: Vec) -> float:
        """Dot product: the sum of self[i] * other[i]. Example: Vec([1, 2, 3]).dot(Vec([4, 5, 6])) is 32. Raises SizeMismatchError when the sizes differ."""
    def __matmul__(self, other: Vec) -> float:
        """x @ y, the same as x.dot(y)."""
    @overload
    def __add__(self, other: Vec) -> Vec: ...
    @overload
    def __add__(self, other: float) -> Vec:
        """v + k: k added to every element."""
    def __add__(self, other: Vec | float) -> Vec:
        """x + y, element by element, as a new vector. Raises SizeMismatchError when the sizes differ."""
    @overload
    def __sub__(self, other: Vec) -> Vec: ...
    @overload
    def __sub__(self, other: float) -> Vec:
        """v - k: k subtracted from every element."""
    def __sub__(self, other: Vec | float) -> Vec:
        """x - y, element by element, as a new vector. Raises SizeMismatchError when the sizes differ."""
    def __neg__(self) -> Vec:
        """-x, a new vector with every sign flipped."""
    def __pos__(self) -> Vec:
        """+x, an independent copy of x."""
    def __mul__(self, k: float) -> Vec:
        """x * k, a new vector with every element multiplied by the number k."""
    def __rmul__(self, k: float) -> Vec:
        """k * x, the same as x * k (so 2 * x works)."""
    def __truediv__(self, k: float) -> Vec:
        """x / k, a new vector with every element divided by the number k."""
    def __iadd__(self, other: Vec | float) -> Vec:
        """x += y, in place. Keeps the same object and returns it."""
    def __isub__(self, other: Vec | float) -> Vec:
        """x -= y, in place. Keeps the same object and returns it."""
    def __imul__(self, k: float) -> Vec:
        """x *= k, in place. Keeps the same object and returns it."""
    def __itruediv__(self, k: float) -> Vec:
        """x /= k, in place. Keeps the same object and returns it."""

class Vecf(_VecBase):
    """Fixed-size vector of float32 values (C++ Vec<float>): half the memory of Vec, fewer digits. Cannot be mixed with Vec."""
    @overload
    def __init__(self, n: int) -> None:
        """A vector of n zeros. Example: Vec(3) is [0, 0, 0]."""
    @overload
    def __init__(self, n: int, value: float) -> None:
        """A vector of n copies of value. Example: Vec(3, 7.0) is [7, 7, 7]."""
    @overload
    def __init__(self, values: Iterable[float]) -> None:
        """A copy of a list, or of any sequence of numbers (a 1-D NumPy array works too). Example: Vec([1, 2, 3])."""
    def copy(self) -> Vecf:
        """An independent copy: changing one vector does not change the other."""
    @overload
    def __getitem__(self, i: int) -> float:
        """v[i] reads element i. Negative indices count from the end."""
    @overload
    def __getitem__(self, s: slice) -> Vecf:
        """v[a:b:c] copies a slice into a new vector, with Python's rules: v[1:4], v[::2], v[::-1]."""
    @overload
    def __setitem__(self, i: int, value: float) -> None:
        """v[i] = value writes element i."""
    @overload
    def __setitem__(self, s: slice, value: float | Vecf | Iterable[float]) -> None:
        """v[a:b] = 0 fills the slice; v[a:b] = values copies values in (same length as the slice, otherwise SizeMismatchError)."""
    def normalised(self) -> Vecf:
        """A copy of the vector with length 1. Raises ZeroVectorError on a vector of zeros."""
    def head(self, n: int) -> Vecf:
        """The first n elements, as a new vector. Raises InvalidArgumentError when n > size."""
    def tail(self, n: int) -> Vecf:
        """The last n elements, as a new vector. Raises InvalidArgumentError when n > size."""
    def reversed(self) -> Vecf:
        """A new vector with the elements in reverse order."""
    @overload
    def view(self) -> VecViewf:
        """A view onto the whole vector: no copy is made, and writing through the view changes the vector."""
    @overload
    def view(self, start: int, stop: int) -> VecViewf:
        """A view onto elements start to stop - 1: no copy is made, and writing through the view changes the vector."""
    def astype(self, dtype: str | type) -> Vec | Vecf:
        """A converted copy: "float32" (or np.float32) gives a Vecf, "float64" (or float, np.float64) gives a Vec."""
    @staticmethod
    def zeros(n: int) -> Vecf:
        """n zeros."""
    @staticmethod
    def ones(n: int) -> Vecf:
        """n ones."""
    @staticmethod
    def full(n: int, value: float) -> Vecf:
        """n copies of value."""
    @staticmethod
    def unit(n: int, k: int) -> Vecf:
        """n zeros with a 1 at index k (the k-th basis vector). Raises IndexError when k >= n."""
    @staticmethod
    def linspace(a: float, b: float, n: int) -> Vecf:
        """n evenly spaced numbers from a to b, both ends included. Like np.linspace(a, b, n)."""
    @overload
    @staticmethod
    def arange(stop: float) -> Vecf:
        """0, 1, 2, ... up to but not including stop. Like np.arange(stop)."""
    @overload
    @staticmethod
    def arange(start: float, stop: float, step: float = 1.0) -> Vecf:
        """start, start + step, ... up to but not including stop. Raises InvalidArgumentError when step is 0."""
    @staticmethod
    def random(n: int, seed: int, low: float = 0.0, high: float = 1.0) -> Vecf:
        """n uniform random numbers in [low, high). The same seed gives the same numbers on the same compiler."""
    def __abs__(self) -> Vecf:
        """abs(v): the absolute value of every element."""
    def __pow__(self, p: float) -> Vecf:
        """v ** p: every element to the power p."""
    def __radd__(self, k: float) -> Vecf:
        """k + v: k added to every element."""
    def __rsub__(self, k: float) -> Vecf:
        """k - v: every element subtracted from k."""
    def axpy(self, alpha: float, x: Vecf) -> None:
        """In place: self += alpha * x (the BLAS name 'a x plus y'). Both vectors must have the same size, otherwise SizeMismatchError. Example: v = Vec([1, 1]); v.axpy(2, Vec([1, 2])) makes v equal to [3, 5]."""
    def dot(self, other: Vecf) -> float:
        """Dot product: the sum of self[i] * other[i]. Example: Vec([1, 2, 3]).dot(Vec([4, 5, 6])) is 32. Raises SizeMismatchError when the sizes differ."""
    def __matmul__(self, other: Vecf) -> float:
        """x @ y, the same as x.dot(y)."""
    @overload
    def __add__(self, other: Vecf) -> Vecf: ...
    @overload
    def __add__(self, other: float) -> Vecf:
        """v + k: k added to every element."""
    def __add__(self, other: Vecf | float) -> Vecf:
        """x + y, element by element, as a new vector. Raises SizeMismatchError when the sizes differ."""
    @overload
    def __sub__(self, other: Vecf) -> Vecf: ...
    @overload
    def __sub__(self, other: float) -> Vecf:
        """v - k: k subtracted from every element."""
    def __sub__(self, other: Vecf | float) -> Vecf:
        """x - y, element by element, as a new vector. Raises SizeMismatchError when the sizes differ."""
    def __neg__(self) -> Vecf:
        """-x, a new vector with every sign flipped."""
    def __pos__(self) -> Vecf:
        """+x, an independent copy of x."""
    def __mul__(self, k: float) -> Vecf:
        """x * k, a new vector with every element multiplied by the number k."""
    def __rmul__(self, k: float) -> Vecf:
        """k * x, the same as x * k (so 2 * x works)."""
    def __truediv__(self, k: float) -> Vecf:
        """x / k, a new vector with every element divided by the number k."""
    def __iadd__(self, other: Vecf | float) -> Vecf:
        """x += y, in place. Keeps the same object and returns it."""
    def __isub__(self, other: Vecf | float) -> Vecf:
        """x -= y, in place. Keeps the same object and returns it."""
    def __imul__(self, k: float) -> Vecf:
        """x *= k, in place. Keeps the same object and returns it."""
    def __itruediv__(self, k: float) -> Vecf:
        """x /= k, in place. Keeps the same object and returns it."""

class VecView:
    """A window onto float64 numbers that live in a Vec or in a row of a matrix (C++ VecView). It owns nothing: writing through it changes the original, and it keeps the original alive. np.asarray(view) shares its memory too."""
    def size(self) -> int:
        """Number of elements in the window."""
    def empty(self) -> bool:
        """True when the window has no elements."""
    def __len__(self) -> int:
        """Same as size()."""
    def __getitem__(self, i: int) -> float:
        """w[i] reads element i of the window, which is element start + i of the original."""
    def __setitem__(self, i: int, value: float) -> None:
        """w[i] = value writes into the original."""
    def __iter__(self) -> Iterator[float]:
        """Loop over the window."""
    def tolist(self) -> list[float]:
        """Copy the window into a plain Python list."""
    def to_vec(self) -> Vec:
        """An independent copy of the window, as a Vec."""
    def sum(self) -> float:
        """Sum of the elements in the window."""
    def norm2(self) -> float:
        """Euclidean length of the window."""
    def dot(self, other: VecView | Vec) -> float:
        """Dot product with a view or a vector of the same size."""
    def fill(self, value: float) -> None:
        """Set every element of the window to value."""
    def scale(self, alpha: float) -> None:
        """Multiply every element of the window by alpha."""
    def assign(self, source: VecView | Vec) -> None:
        """Copy the values of source into the window. Sizes must match, otherwise SizeMismatchError. Overlapping windows are handled."""
    def axpy(self, alpha: float, x: VecView | Vec) -> None:
        """window += alpha * x, in place. Overlapping windows are handled."""
    def __iadd__(self, other: VecView | Vec) -> VecView:
        """w += x, element by element, written into the original."""
    def __isub__(self, other: VecView | Vec) -> VecView:
        """w -= x, element by element, written into the original."""

class VecViewf:
    """A window onto float32 numbers that live in a Vecf or in a row of a matrix (C++ VecView). It owns nothing: writing through it changes the original, and it keeps the original alive. np.asarray(view) shares its memory too."""
    def size(self) -> int:
        """Number of elements in the window."""
    def empty(self) -> bool:
        """True when the window has no elements."""
    def __len__(self) -> int:
        """Same as size()."""
    def __getitem__(self, i: int) -> float:
        """w[i] reads element i of the window, which is element start + i of the original."""
    def __setitem__(self, i: int, value: float) -> None:
        """w[i] = value writes into the original."""
    def __iter__(self) -> Iterator[float]:
        """Loop over the window."""
    def tolist(self) -> list[float]:
        """Copy the window into a plain Python list."""
    def to_vec(self) -> Vecf:
        """An independent copy of the window, as a Vecf."""
    def sum(self) -> float:
        """Sum of the elements in the window."""
    def norm2(self) -> float:
        """Euclidean length of the window."""
    def dot(self, other: VecViewf | Vecf) -> float:
        """Dot product with a view or a vector of the same size."""
    def fill(self, value: float) -> None:
        """Set every element of the window to value."""
    def scale(self, alpha: float) -> None:
        """Multiply every element of the window by alpha."""
    def assign(self, source: VecViewf | Vecf) -> None:
        """Copy the values of source into the window. Sizes must match, otherwise SizeMismatchError. Overlapping windows are handled."""
    def axpy(self, alpha: float, x: VecViewf | Vecf) -> None:
        """window += alpha * x, in place. Overlapping windows are handled."""
    def __iadd__(self, other: VecViewf | Vecf) -> VecViewf:
        """w += x, element by element, written into the original."""
    def __isub__(self, other: VecViewf | Vecf) -> VecViewf:
        """w -= x, element by element, written into the original."""

class _MatrixBase:
    """Methods shared by Matrix (float64) and Matrixf (float32). Not meant to be used directly."""
    dtype: ClassVar[str]
    """Name of the number type: "float64" for Vec and Matrix, "float32" for Vecf and Matrixf."""
    alignment: ClassVar[int]
    """Memory alignment of the data, in bytes, chosen by the engine so that its loops can run fast."""
    @staticmethod
    def default_tolerance() -> float:
        """Tolerance that allclose uses when you give none. It depends on the number type (float32 needs a looser one than float64)."""
    @property
    def shape(self) -> tuple[int, int]:
        """(rows, cols), like NumPy's shape. Example: Matrix([[1, 2, 3], [4, 5, 6]]).shape is (2, 3)."""
    def rows(self) -> int:
        """Number of rows."""
    def cols(self) -> int:
        """Number of columns."""
    def size(self) -> int:
        """Number of elements, rows * cols."""
    def empty(self) -> bool:
        """True when the matrix has no elements."""
    def is_square(self) -> bool:
        """True when rows == cols."""
    def __len__(self) -> int:
        """Number of rows, so len(A) works (like NumPy)."""
    def __getitem__(self, ij: tuple[int, int]) -> float:
        """A[i, j] reads one element: row i, column j. Negative indices count from the end, so A[-1, -1] is the bottom-right element. Raises IndexError when out of range."""
    def __setitem__(self, ij: tuple[int, int], value: float) -> None:
        """A[i, j] = value writes one element, with the same index rules as reading."""
    def tolist(self) -> list[list[float]]:
        """Copy into a plain Python list of rows. Example: Matrix([[1, 2], [3, 4]]).tolist() is [[1.0, 2.0], [3.0, 4.0]]."""
    def reshape(self, rows: int, cols: int) -> None:
        """Change the shape in place, keeping the number of elements: rows * cols must not change, otherwise ShapeMismatchError. Example: a 2 x 3 matrix can become 3 x 2 or 1 x 6."""
    def fill(self, value: float) -> None:
        """Set every element to value, in place."""
    def scale(self, alpha: float) -> None:
        """Multiply every element by alpha, in place."""
    def transpose_in_place(self) -> None:
        """Swap rows and columns without making a copy. Square matrices only, otherwise NotSquareError."""
    def trace(self) -> float:
        """Sum of the main diagonal. Square matrices only, otherwise NotSquareError. Example: for [[2, 1], [1, 3]] the trace is 2 + 3 = 5."""
    def swap_rows(self, i: int, j: int) -> None:
        """Exchange rows i and j, in place (elementary row operation 1)."""
    def scale_row(self, i: int, alpha: float) -> None:
        """Multiply row i by alpha, in place (elementary row operation 2)."""
    def add_row_multiple(self, target: int, source: int, alpha: float) -> None:
        """row[target] += alpha * row[source], in place (elementary row operation 3, the one used in Gaussian elimination). Example: add_row_multiple(1, 0, -0.5) subtracts half of row 0 from row 1."""
    def sum(self) -> float:
        """Sum of every element."""
    def mean(self) -> float:
        """Average of every element. Raises EmptyMatrixError when the matrix is empty."""
    def min(self) -> float:
        """Smallest element. Raises EmptyMatrixError when the matrix is empty."""
    def max(self) -> float:
        """Largest element. Raises EmptyMatrixError when the matrix is empty."""
    def max_abs(self) -> float:
        """Largest absolute value. Raises EmptyMatrixError when the matrix is empty."""
    def all_finite(self) -> bool:
        """False if any element is NaN or infinite, True otherwise."""
    # ---- added in the features update ----
    def __getitem__(self, key: object) -> object:
        """A[i] (row view), A[i, j] (number), A[i, a:b] and A[a:b, j] (Vec copies), A[a:b, c:d] (Matrix copy), A[mask] (Vec)."""
    def __setitem__(self, key: object, value: object) -> None:
        """Same keys as A[...]; the value is a number (repeated), a Vec, a Matrix or a list."""
    def __iter__(self) -> Iterator[object]:
        """for row in A: each row is a view."""
    def __contains__(self, x: float) -> bool: ...
    def __lt__(self, other: object) -> Mask:
        """One answer per element, as a 2-D Mask. Same for <=, > and >=."""
    def __le__(self, other: object) -> Mask: ...
    def __gt__(self, other: object) -> Mask: ...
    def __ge__(self, other: object) -> Mask: ...
    def __round__(self, ndigits: int | None = None) -> Self: ...
    def __format__(self, spec: str) -> str: ...
    def __array__(self, dtype: object = None, copy: bool | None = None) -> object:
        """A NumPy array sharing this matrix's memory."""
    def block(self, i: int, j: int, h: int, w: int) -> Self:
        """A copy of the h x w block whose top-left corner is (i, j)."""
    def set_block(self, i: int, j: int, B: Self) -> None: ...
    def set_row(self, i: int, values: object) -> None: ...
    def set_col(self, j: int, values: object) -> None: ...
    def inserted_row(self, i: int, row: object) -> Self:
        """A new matrix with this row before row i; A is unchanged. A single number fills the row."""
    def inserted_col(self, j: int, col: object) -> Self:
        """A new matrix with this column before column j; A is unchanged. A single number fills the column."""
    def appended_row(self, row: object) -> Self:
        """A new matrix with this row at the bottom; A is unchanged."""
    def appended_col(self, col: object) -> Self:
        """A new matrix with this column on the right; A is unchanged."""
    def erased_row(self, i: int) -> Self:
        """A new matrix without row i; A is unchanged."""
    def erased_col(self, j: int) -> Self:
        """A new matrix without column j; A is unchanged."""
    def min_rows(self) -> object: ...
    def min_cols(self) -> object: ...
    def max_rows(self) -> object: ...
    def max_cols(self) -> object: ...
    def argmin_rows(self) -> list[int]: ...
    def argmin_cols(self) -> list[int]: ...
    def argmax_rows(self) -> list[int]: ...
    def argmax_cols(self) -> list[int]: ...
    def var_rows(self, sample: bool = True) -> object: ...
    def var_cols(self, sample: bool = True) -> object: ...
    def std_rows(self, sample: bool = True) -> object: ...
    def std_cols(self, sample: bool = True) -> object: ...
    def argmin(self) -> tuple[int, int]:
        """(row, column) of the smallest element."""
    def argmax(self) -> tuple[int, int]:
        """(row, column) of the largest element."""

class Matrix(_MatrixBase):
    """Dense row-major matrix of float64 values (C++ Matrix<double>). Build one from a list of rows, Matrix([[1, 2], [3, 4]]), from a shape, Matrix(2, 3), or from a shape and a value, Matrix(2, 3, 7.0). Works with Vec, not Vecf."""
    @overload
    def __init__(self, rows: int, cols: int) -> None:
        """A rows x cols matrix of zeros. Example: Matrix(2, 3)."""
    @overload
    def __init__(self, rows: int, cols: int, value: float) -> None:
        """A rows x cols matrix filled with value. Example: Matrix(2, 3, 7.0)."""
    @overload
    def __init__(self, values: Iterable[Iterable[float]]) -> None:
        """A copy of a list of rows (a 2-D NumPy array works too). Every row must have the same length, otherwise RaggedRowsError. Example: Matrix([[1, 2], [3, 4]])."""
    def copy(self) -> Matrix:
        """An independent copy: changing one matrix does not change the other."""
    def row(self, i: int) -> VecView:
        """A view onto row i: no copy is made, and writing through it changes the matrix. Negative i counts from the end."""
    def col(self, j: int) -> Vec:
        """A copy of column j, as a vector. It is a copy because the numbers of a column are not next to each other in memory."""
    def flatten(self) -> Vec:
        """Every element, row after row, as one vector. Example: [[1, 2], [3, 4]] becomes Vec([1, 2, 3, 4])."""
    def apply(self, f: Callable[[float], float]) -> Matrix:
        """Replace every element x by f(x), in place, where f is any Python function taking a float and returning a float. Returns the matrix itself, so calls can be chained. Example: A.apply(abs)."""
    def transposed(self) -> Matrix:
        """A new matrix with rows and columns swapped. The original is unchanged."""
    @property
    def T(self) -> Matrix:
        """Same as transposed(), like NumPy's .T."""
    def diagonal(self, k: int = 0) -> Vec:
        """Diagonal k as a vector: 0 is the main diagonal, k > 0 is above it, k < 0 is below it. Example: for [[1, 2], [3, 4]], diagonal() is [1, 4] and diagonal(1) is [2]."""
    def set_diagonal(self, d: Vec, k: int = 0) -> None:
        """Overwrite diagonal k with the values of the vector d. The size of d must equal the length of that diagonal, otherwise WrongSizeError."""
    def sum_rows(self) -> Vec:
        """One sum per row, as a vector of size rows. Like A.sum(axis=1) in NumPy."""
    def sum_cols(self) -> Vec:
        """One sum per column, as a vector of size cols. Like A.sum(axis=0) in NumPy."""
    def mean_rows(self) -> Vec:
        """One mean per row, as a vector of size rows. Like A.mean(axis=1) in NumPy."""
    def mean_cols(self) -> Vec:
        """One mean per column, as a vector of size cols. Like A.mean(axis=0) in NumPy."""
    def __add__(self, other: Matrix) -> Matrix:
        """A + B, element by element, as a new matrix. Both must have the same shape, otherwise ShapeMismatchError."""
    def __sub__(self, other: Matrix) -> Matrix:
        """A - B, element by element, as a new matrix. Both must have the same shape, otherwise ShapeMismatchError."""
    def __neg__(self) -> Matrix:
        """-A, a new matrix with every sign flipped."""
    def __pos__(self) -> Matrix:
        """+A, an independent copy of A."""
    def __mul__(self, k: float) -> Matrix:
        """A * k, a new matrix with every element multiplied by the number k. This is not the matrix product."""
    def __rmul__(self, k: float) -> Matrix:
        """k * A, the same as A * k (so 2 * A works)."""
    def __truediv__(self, k: float) -> Matrix:
        """A / k, a new matrix with every element divided by the number k."""
    def __iadd__(self, other: Matrix) -> Matrix:
        """A += B, in place. Keeps the same object and returns it."""
    def __isub__(self, other: Matrix) -> Matrix:
        """A -= B, in place. Keeps the same object and returns it."""
    def __imul__(self, k: float) -> Matrix:
        """A *= k, in place. Keeps the same object and returns it."""
    def __itruediv__(self, k: float) -> Matrix:
        """A /= k, in place. Keeps the same object and returns it."""
    @overload
    def __matmul__(self, other: Matrix) -> Matrix:
        """A @ B, the matrix product, as a new matrix. A.cols() must equal B.rows(), otherwise ShapeMismatchError."""
    @overload
    def __matmul__(self, other: Vec) -> Vec:
        """A @ x, the matrix-vector product. x needs one entry per column of A, otherwise ShapeMismatchError."""
    def __eq__(self, other: object) -> bool:
        """True when both matrices have the same shape and exactly the same elements. Use allclose to compare computed results."""
    def __ne__(self, other: object) -> bool:
        """The opposite of ==."""
    @staticmethod
    def zeros(rows: int, cols: int) -> Matrix:
        """A rows x cols matrix of zeros."""
    @staticmethod
    def ones(rows: int, cols: int) -> Matrix:
        """A rows x cols matrix of ones."""
    @staticmethod
    def full(rows: int, cols: int, value: float) -> Matrix:
        """A rows x cols matrix filled with value."""
    @staticmethod
    def identity(n: int) -> Matrix:
        """The n x n identity matrix: ones on the main diagonal, zeros elsewhere. I @ A == A."""
    @staticmethod
    def diag(d: Vec) -> Matrix:
        """A square matrix with d on the main diagonal and zeros elsewhere."""
    @staticmethod
    def random(rows: int, cols: int, seed: int, low: float = 0.0, high: float = 1.0) -> Matrix:
        """Uniform random numbers in [low, high). The same seed gives the same matrix, and random(m, n, s).flatten() equals Vec.random(m * n, s)."""

class Matrixf(_MatrixBase):
    """Dense row-major matrix of float32 values (C++ Matrix<float>). Works with Vecf, not Vec."""
    @overload
    def __init__(self, rows: int, cols: int) -> None:
        """A rows x cols matrix of zeros. Example: Matrix(2, 3)."""
    @overload
    def __init__(self, rows: int, cols: int, value: float) -> None:
        """A rows x cols matrix filled with value. Example: Matrix(2, 3, 7.0)."""
    @overload
    def __init__(self, values: Iterable[Iterable[float]]) -> None:
        """A copy of a list of rows (a 2-D NumPy array works too). Every row must have the same length, otherwise RaggedRowsError. Example: Matrix([[1, 2], [3, 4]])."""
    def copy(self) -> Matrixf:
        """An independent copy: changing one matrix does not change the other."""
    def row(self, i: int) -> VecViewf:
        """A view onto row i: no copy is made, and writing through it changes the matrix. Negative i counts from the end."""
    def col(self, j: int) -> Vecf:
        """A copy of column j, as a vector. It is a copy because the numbers of a column are not next to each other in memory."""
    def flatten(self) -> Vecf:
        """Every element, row after row, as one vector. Example: [[1, 2], [3, 4]] becomes Vec([1, 2, 3, 4])."""
    def apply(self, f: Callable[[float], float]) -> Matrixf:
        """Replace every element x by f(x), in place, where f is any Python function taking a float and returning a float. Returns the matrix itself, so calls can be chained. Example: A.apply(abs)."""
    def transposed(self) -> Matrixf:
        """A new matrix with rows and columns swapped. The original is unchanged."""
    @property
    def T(self) -> Matrixf:
        """Same as transposed(), like NumPy's .T."""
    def diagonal(self, k: int = 0) -> Vecf:
        """Diagonal k as a vector: 0 is the main diagonal, k > 0 is above it, k < 0 is below it. Example: for [[1, 2], [3, 4]], diagonal() is [1, 4] and diagonal(1) is [2]."""
    def set_diagonal(self, d: Vecf, k: int = 0) -> None:
        """Overwrite diagonal k with the values of the vector d. The size of d must equal the length of that diagonal, otherwise WrongSizeError."""
    def sum_rows(self) -> Vecf:
        """One sum per row, as a vector of size rows. Like A.sum(axis=1) in NumPy."""
    def sum_cols(self) -> Vecf:
        """One sum per column, as a vector of size cols. Like A.sum(axis=0) in NumPy."""
    def mean_rows(self) -> Vecf:
        """One mean per row, as a vector of size rows. Like A.mean(axis=1) in NumPy."""
    def mean_cols(self) -> Vecf:
        """One mean per column, as a vector of size cols. Like A.mean(axis=0) in NumPy."""
    def __add__(self, other: Matrixf) -> Matrixf:
        """A + B, element by element, as a new matrix. Both must have the same shape, otherwise ShapeMismatchError."""
    def __sub__(self, other: Matrixf) -> Matrixf:
        """A - B, element by element, as a new matrix. Both must have the same shape, otherwise ShapeMismatchError."""
    def __neg__(self) -> Matrixf:
        """-A, a new matrix with every sign flipped."""
    def __pos__(self) -> Matrixf:
        """+A, an independent copy of A."""
    def __mul__(self, k: float) -> Matrixf:
        """A * k, a new matrix with every element multiplied by the number k. This is not the matrix product."""
    def __rmul__(self, k: float) -> Matrixf:
        """k * A, the same as A * k (so 2 * A works)."""
    def __truediv__(self, k: float) -> Matrixf:
        """A / k, a new matrix with every element divided by the number k."""
    def __iadd__(self, other: Matrixf) -> Matrixf:
        """A += B, in place. Keeps the same object and returns it."""
    def __isub__(self, other: Matrixf) -> Matrixf:
        """A -= B, in place. Keeps the same object and returns it."""
    def __imul__(self, k: float) -> Matrixf:
        """A *= k, in place. Keeps the same object and returns it."""
    def __itruediv__(self, k: float) -> Matrixf:
        """A /= k, in place. Keeps the same object and returns it."""
    @overload
    def __matmul__(self, other: Matrixf) -> Matrixf:
        """A @ B, the matrix product, as a new matrix. A.cols() must equal B.rows(), otherwise ShapeMismatchError."""
    @overload
    def __matmul__(self, other: Vecf) -> Vecf:
        """A @ x, the matrix-vector product. x needs one entry per column of A, otherwise ShapeMismatchError."""
    def __eq__(self, other: object) -> bool:
        """True when both matrices have the same shape and exactly the same elements. Use allclose to compare computed results."""
    def __ne__(self, other: object) -> bool:
        """The opposite of ==."""
    @staticmethod
    def zeros(rows: int, cols: int) -> Matrixf:
        """A rows x cols matrix of zeros."""
    @staticmethod
    def ones(rows: int, cols: int) -> Matrixf:
        """A rows x cols matrix of ones."""
    @staticmethod
    def full(rows: int, cols: int, value: float) -> Matrixf:
        """A rows x cols matrix filled with value."""
    @staticmethod
    def identity(n: int) -> Matrixf:
        """The n x n identity matrix: ones on the main diagonal, zeros elsewhere. I @ A == A."""
    @staticmethod
    def diag(d: Vecf) -> Matrixf:
        """A square matrix with d on the main diagonal and zeros elsewhere."""
    @staticmethod
    def random(rows: int, cols: int, seed: int, low: float = 0.0, high: float = 1.0) -> Matrixf:
        """Uniform random numbers in [low, high). The same seed gives the same matrix, and random(m, n, s).flatten() equals Vecf.random(m * n, s)."""

@overload
def hadamard(x: Vec, y: Vec) -> Vec:
    """Element-wise product of two vectors: result[i] = x[i] * y[i]. Example: hadamard(Vec([1, 2, 3]), Vec([4, 5, 6])) is [4, 10, 18]. Raises SizeMismatchError when the sizes differ."""
@overload
def hadamard(x: Vecf, y: Vecf) -> Vecf:
    """Element-wise product of two vectors: result[i] = x[i] * y[i]. Example: hadamard(Vec([1, 2, 3]), Vec([4, 5, 6])) is [4, 10, 18]. Raises SizeMismatchError when the sizes differ."""
@overload
def cross(x: Vec, y: Vec) -> Vec:
    """Cross product of two vectors of size 3, a vector perpendicular to both. Example: cross(Vec([1, 0, 0]), Vec([0, 1, 0])) is [0, 0, 1]. Raises WrongSizeError when a size is not 3."""
@overload
def cross(x: Vecf, y: Vecf) -> Vecf:
    """Cross product of two vectors of size 3, a vector perpendicular to both. Example: cross(Vec([1, 0, 0]), Vec([0, 1, 0])) is [0, 0, 1]. Raises WrongSizeError when a size is not 3."""
@overload
def project(v: Vec, onto: Vec) -> Vec:
    """Projection of v onto the direction of onto: (v . onto / onto . onto) * onto. Raises ZeroVectorError when onto is all zeros."""
@overload
def project(v: Vecf, onto: Vecf) -> Vecf:
    """Projection of v onto the direction of onto: (v . onto / onto . onto) * onto. Raises ZeroVectorError when onto is all zeros."""
@overload
def hadamard(A: Matrix, B: Matrix) -> Matrix:
    """Element-wise product of two matrices: result[i, j] = A[i, j] * B[i, j]. This is not the matrix product. Raises ShapeMismatchError when the shapes differ."""
@overload
def hadamard(A: Matrixf, B: Matrixf) -> Matrixf:
    """Element-wise product of two matrices: result[i, j] = A[i, j] * B[i, j]. This is not the matrix product. Raises ShapeMismatchError when the shapes differ."""
@overload
def add_to_rows(A: Matrix, v: Vec) -> None:
    """Add the vector v to every row of A, in place (broadcasting). The size of v must equal the number of columns, otherwise SizeMismatchError."""
@overload
def add_to_rows(A: Matrixf, v: Vecf) -> None:
    """Add the vector v to every row of A, in place (broadcasting). The size of v must equal the number of columns, otherwise SizeMismatchError."""
@overload
def subtract_from_rows(A: Matrix, v: Vec) -> None:
    """Subtract the vector v from every row of A, in place (broadcasting). The size of v must equal the number of columns, otherwise SizeMismatchError."""
@overload
def subtract_from_rows(A: Matrixf, v: Vecf) -> None:
    """Subtract the vector v from every row of A, in place (broadcasting). The size of v must equal the number of columns, otherwise SizeMismatchError."""
@overload
def centre_columns(A: Matrix) -> Vec:
    """Make every column of A average 0, in place, by subtracting its mean. Returns the vector of column means. Example: the column [1, 2, 3] has mean 2 and becomes [-1, 0, 1]. First step of PCA."""
@overload
def centre_columns(A: Matrixf) -> Vecf:
    """Make every column of A average 0, in place, by subtracting its mean. Returns the vector of column means. Example: the column [1, 2, 3] has mean 2 and becomes [-1, 0, 1]. First step of PCA."""
@overload
def matvec(A: Matrix, x: Vec) -> Vec:
    """A @ x: one dot product per row of A. x needs one entry per column of A, otherwise ShapeMismatchError."""
@overload
def matvec(A: Matrixf, x: Vecf) -> Vecf:
    """A @ x: one dot product per row of A. x needs one entry per column of A, otherwise ShapeMismatchError."""
@overload
def matvec_transposed(A: Matrix, x: Vec) -> Vec:
    """A.T @ x without building A.T: a weighted sum of the rows of A. x needs one entry per row of A."""
@overload
def matvec_transposed(A: Matrixf, x: Vecf) -> Vecf:
    """A.T @ x without building A.T: a weighted sum of the rows of A. x needs one entry per row of A."""
@overload
def gemv(alpha: float, A: Matrix, x: Vec, beta: float, y: Vec) -> None:
    """y = alpha * A @ x + beta * y, in place (BLAS gemv). With beta = 0 the old y is ignored. x and y may be the same vector."""
@overload
def gemv(alpha: float, A: Matrixf, x: Vecf, beta: float, y: Vecf) -> None:
    """y = alpha * A @ x + beta * y, in place (BLAS gemv). With beta = 0 the old y is ignored. x and y may be the same vector."""
@overload
def matmul(A: Matrix, B: Matrix) -> Matrix:
    """A @ B, the matrix product, computed with a cache-blocked i-k-j loop."""
@overload
def matmul(A: Matrixf, B: Matrixf) -> Matrixf:
    """A @ B, the matrix product, computed with a cache-blocked i-k-j loop."""
@overload
def matmul_naive(A: Matrix, B: Matrix) -> Matrix:
    """A @ B with the textbook i-j-k triple loop. Same answer as matmul, much slower on large matrices: kept for comparison."""
@overload
def matmul_naive(A: Matrixf, B: Matrixf) -> Matrixf:
    """A @ B with the textbook i-j-k triple loop. Same answer as matmul, much slower on large matrices: kept for comparison."""
@overload
def outer(u: Vec, v: Vec) -> Matrix:
    """The outer product u v^T: a len(u) x len(v) matrix with entries u[i] * v[j]."""
@overload
def outer(u: Vecf, v: Vecf) -> Matrixf:
    """The outer product u v^T: a len(u) x len(v) matrix with entries u[i] * v[j]."""
@overload
def gram(A: Matrix) -> Matrix:
    """A.T @ A, the Gram matrix. It is symmetric, so only one triangle is computed: about half the work of A.T @ A."""
@overload
def gram(A: Matrixf) -> Matrixf:
    """A.T @ A, the Gram matrix. It is symmetric, so only one triangle is computed: about half the work of A.T @ A."""
@overload
def matrix_power(A: Matrix, k: int) -> Matrix:
    """A to the power k by repeated squaring (about 2 log2(k) products). matrix_power(A, 0) is the identity. A must be square, otherwise NotSquareError."""
@overload
def matrix_power(A: Matrixf, k: int) -> Matrixf:
    """A to the power k by repeated squaring (about 2 log2(k) products). matrix_power(A, 0) is the identity. A must be square, otherwise NotSquareError."""
@overload
def distance(x: Vec, y: Vec) -> float:
    """Euclidean distance between x and y, the length of x - y."""
@overload
def distance(x: Vecf, y: Vecf) -> float:
    """Euclidean distance between x and y, the length of x - y."""
@overload
def distance1(x: Vec, y: Vec) -> float:
    """Sum of |x[i] - y[i]| (the taxicab distance)."""
@overload
def distance1(x: Vecf, y: Vecf) -> float:
    """Sum of |x[i] - y[i]| (the taxicab distance)."""
@overload
def distance_inf(x: Vec, y: Vec) -> float:
    """Largest |x[i] - y[i]|."""
@overload
def distance_inf(x: Vecf, y: Vecf) -> float:
    """Largest |x[i] - y[i]|."""
@overload
def cosine_similarity(u: Vec, v: Vec) -> float:
    """Cosine of the angle between u and v, from -1 to 1. Raises ZeroVectorError if either is all zeros."""
@overload
def cosine_similarity(u: Vecf, v: Vecf) -> float:
    """Cosine of the angle between u and v, from -1 to 1. Raises ZeroVectorError if either is all zeros."""
@overload
def lincomb(alpha: float, u: Vec, beta: float, v: Vec) -> Vec:
    """alpha * u + beta * v, in one pass."""
@overload
def lincomb(alpha: float, u: Vecf, beta: float, v: Vecf) -> Vecf:
    """alpha * u + beta * v, in one pass."""
@overload
def lerp(u: Vec, v: Vec, t: float) -> Vec:
    """Linear interpolation (1 - t) * u + t * v: t = 0 gives u, t = 1 gives v."""
@overload
def lerp(u: Vecf, v: Vecf, t: float) -> Vecf:
    """Linear interpolation (1 - t) * u + t * v: t = 0 gives u, t = 1 gives v."""
@overload
def concat(a: Vec, b: Vec) -> Vec:
    """A new vector holding the elements of a, then those of b."""
@overload
def concat(a: Vecf, b: Vecf) -> Vecf:
    """A new vector holding the elements of a, then those of b."""
@overload
def abs(v: Vec) -> Vec:
    """|v[i]| for every i. Not in __all__, so it never hides Python's abs()."""
@overload
def abs(v: Vecf) -> Vecf:
    """|v[i]| for every i. Not in __all__, so it never hides Python's abs()."""
@overload
def sqrt(v: Vec) -> Vec:
    """Square root of every element (NaN for negatives)."""
@overload
def sqrt(v: Vecf) -> Vecf:
    """Square root of every element (NaN for negatives)."""
@overload
def exp(v: Vec) -> Vec:
    """e to the power of every element."""
@overload
def exp(v: Vecf) -> Vecf:
    """e to the power of every element."""
@overload
def log(v: Vec) -> Vec:
    """Natural logarithm of every element (-inf for 0, NaN for negatives)."""
@overload
def log(v: Vecf) -> Vecf:
    """Natural logarithm of every element (-inf for 0, NaN for negatives)."""
@overload
def square(v: Vec) -> Vec:
    """v[i] * v[i] for every i."""
@overload
def square(v: Vecf) -> Vecf:
    """v[i] * v[i] for every i."""
@overload
def pow(v: Vec, p: float) -> Vec:
    """v[i] to the power p for every i. Not in __all__, so it never hides Python's pow()."""
@overload
def pow(v: Vecf, p: float) -> Vecf:
    """v[i] to the power p for every i. Not in __all__, so it never hides Python's pow()."""
@overload
def clip(v: Vec, low: float, high: float) -> Vec:
    """Every element forced into [low, high]. Raises InvalidArgumentError when low > high."""
@overload
def clip(v: Vecf, low: float, high: float) -> Vecf:
    """Every element forced into [low, high]. Raises InvalidArgumentError when low > high."""
@overload
def sign(v: Vec) -> Vec:
    """-1, 0 or 1 for every element; NaN stays NaN."""
@overload
def sign(v: Vecf) -> Vecf:
    """-1, 0 or 1 for every element; NaN stays NaN."""
@overload
def logsumexp(v: Vec) -> float:
    """log(sum(exp(v))), computed as m + log(sum(exp(v - m))) with m = max(v), so it never overflows. -inf for an empty vector."""
@overload
def logsumexp(v: Vecf) -> float:
    """log(sum(exp(v))), computed as m + log(sum(exp(v - m))) with m = max(v), so it never overflows. -inf for an empty vector."""
@overload
def softmax(v: Vec) -> Vec:
    """exp(v[i]) / sum(exp(v)): positive numbers adding up to 1, computed without overflow."""
@overload
def softmax(v: Vecf) -> Vecf:
    """exp(v[i]) / sum(exp(v)): positive numbers adding up to 1, computed without overflow."""
@overload
def log_softmax(v: Vec) -> Vec:
    """log(softmax(v)), computed as v - logsumexp(v), which stays accurate for tiny probabilities."""
@overload
def log_softmax(v: Vecf) -> Vecf:
    """log(softmax(v)), computed as v - logsumexp(v), which stays accurate for tiny probabilities."""
@overload
def sigmoid(v: Vec) -> Vec:
    """1 / (1 + exp(-v[i])) for every i, computed without overflow for large negative v[i]."""
@overload
def sigmoid(v: Vecf) -> Vecf:
    """1 / (1 + exp(-v[i])) for every i, computed without overflow for large negative v[i]."""
def angle(x: Vec | Vecf, y: Vec | Vecf) -> float:
    """Angle between x and y in radians: arccos(x . y / (|x| |y|)). Example: angle(Vec([1, 0]), Vec([0, 1])) is pi / 2. Raises ZeroVectorError when a vector is all zeros."""
def allclose(x: Vec | Vecf | Matrix | Matrixf, y: Vec | Vecf | Matrix | Matrixf, rtol: float = ..., atol: float = ...) -> bool:
    """True when the two vectors (or the two matrices) have the same size (or shape) and every pair of elements is close, with relative tolerance rtol and absolute tolerance atol. Use it instead of == on floats. Like np.allclose."""
def approx_equal(a: float, b: float, rtol: float = ..., atol: float = ...) -> bool:
    """True when two plain numbers are approximately equal. Never compare floats with ==: 0.1 + 0.2 == 0.3 is False, but approx_equal(0.1 + 0.2, 0.3) is True."""

class YatricesError(Exception):
    """Base class of every error raised by the engine. Catch this to catch them all."""
class IndexError(YatricesError, builtins.IndexError):
    """An index is out of range (also a built-in IndexError). Use yt.IndexError, because 'from yatricespy import *' does not export it."""
class SizeMismatchError(YatricesError, ValueError):
    """Two vectors that must have the same size do not (also a ValueError)."""
class EmptyVectorError(YatricesError, ValueError):
    """mean, min or max of an empty vector (also a ValueError)."""
class WrongSizeError(YatricesError, ValueError):
    """A vector of the wrong size for the operation, for example cross needs size 3 (also a ValueError)."""
class ZeroVectorError(YatricesError, ValueError):
    """A vector of zeros where a direction is needed, in angle or project (also a ValueError)."""
class ShapeMismatchError(YatricesError, ValueError):
    """Two matrices whose shapes do not fit the operation, or a reshape that changes the element count (also a ValueError)."""
class NotSquareError(YatricesError, ValueError):
    """trace or transpose_in_place on a matrix that is not square (also a ValueError)."""
class RaggedRowsError(YatricesError, ValueError):
    """Rows of different lengths given to build a matrix (also a ValueError)."""
class EmptyMatrixError(YatricesError, ValueError):
    """mean, min, max or max_abs of an empty matrix (also a ValueError)."""
class AllocationSizeError(YatricesError, ValueError):
    """A size so large that it cannot exist in memory (also a ValueError)."""
class OutOfMemoryError(YatricesError, MemoryError):
    """The computer ran out of memory (also a MemoryError)."""
class InvalidArgumentError(YatricesError, ValueError):
    """An argument the operation cannot use: a step of 0, bounds in the wrong order (low > high), a slice or view end past the end of the vector."""


# ---- added in the features update ------------------------------------------------------

_V = Vec | Vecf
_M = Matrix | Matrixf
_Any = Vec | Vecf | Matrix | Matrixf

class Mask:
    """True/False answers, one per element of a Vec (1-D) or a Matrix (2-D). Comparisons give one: (v > 3). Combine with &, |, ^ and ~."""
    ndim: int
    shape: tuple[int, ...]
    @overload
    def __init__(self, values: list[bool]) -> None: ...
    @overload
    def __init__(self, rows: list[list[bool]]) -> None: ...
    def __len__(self) -> int: ...
    def size(self) -> int: ...
    def any(self) -> bool: ...
    def all(self) -> bool: ...
    def count(self) -> int:
        """How many answers are True."""
    def indices(self) -> list[int]:
        """Positions of the True answers."""
    def tolist(self) -> list[object]: ...
    def __iter__(self) -> Iterator[object]: ...
    def __getitem__(self, key: object) -> bool: ...
    def __and__(self, other: Mask) -> Mask: ...
    def __or__(self, other: Mask) -> Mask: ...
    def __xor__(self, other: Mask) -> Mask: ...
    def __invert__(self) -> Mask: ...

def sort(v: _V, descending: bool = False) -> _V:
    """A sorted copy (NaN last), like np.sort."""
def argsort(v: _V, descending: bool = False) -> list[int]: ...
def cumsum(v: _V) -> _V: ...
def cumprod(v: _V) -> _V: ...
def diff(v: _V) -> _V: ...
def unique(v: _V) -> _V: ...
def median(v: _V) -> float: ...
def percentile(v: _V, q: float) -> float:
    """q from 0 to 100, with linear interpolation (NumPy's default)."""
def less(x: _Any, y: object) -> Mask: ...
def less_equal(x: _Any, y: object) -> Mask: ...
def greater(x: _Any, y: object) -> Mask: ...
def greater_equal(x: _Any, y: object) -> Mask: ...
def equal(x: _Any, y: object) -> Mask:
    """Element-by-element ==, as a Mask (x == y gives one bool instead)."""
def not_equal(x: _Any, y: object) -> Mask: ...
def isnan(x: _Any) -> Mask: ...
def isfinite(x: _Any) -> Mask: ...
def where(mask: Mask, a: object, b: object) -> object:
    """a where the mask is True, b elsewhere. a and b can be vectors, matrices or numbers."""
def select(x: _Any, mask: Mask) -> _V:
    """The elements where the mask is True, like x[mask]."""
def take(v: _V, positions: list[int]) -> _V: ...
def find(v: _V, x: float) -> int:
    """First position of x, or -1."""
def count(v: _V, x: float) -> int: ...
def divide(x: _Any, y: _Any) -> _Any: ...
def maximum(x: _Any, y: object) -> _Any: ...
def minimum(x: _Any, y: object) -> _Any: ...
def floor_divide(x: _V, y: object) -> _V: ...
def mod(x: _V, y: object) -> _V: ...
def sin(x: _Any) -> _Any: ...
def cos(x: _Any) -> _Any: ...
def tan(x: _V) -> _V: ...
def tanh(x: _Any) -> _Any: ...
def floor(x: _Any) -> _Any: ...
def ceil(x: _Any) -> _Any: ...
def round(x: _Any, decimals: int = 0) -> _Any: ...
def relu(x: _Any) -> _Any:
    """max(x, 0) for every element."""
def hstack(parts: list[_M]) -> _M: ...
def vstack(parts: list[_M]) -> _M: ...
def hsplit(A: _M, j: int) -> tuple[_M, _M]: ...
def vsplit(A: _M, i: int) -> tuple[_M, _M]: ...
def softmax_rows(A: _M) -> _M: ...
def log_softmax_rows(A: _M) -> _M: ...
def normalise_rows(A: _M) -> None: ...
def normalise_cols(A: _M) -> None: ...
def norm_fro(A: _M) -> float: ...
def norm1(A: _M) -> float: ...
def norm_inf(A: _M) -> float: ...
def row_norms(A: _M) -> _V: ...
def col_norms(A: _M) -> _V: ...
def save_csv(x: _Any, path: str) -> None: ...
def load_vec_csv(path: str) -> Vec: ...
def load_matrix_csv(path: str) -> Matrix: ...
def version() -> str: ...
__version__: str

class FileError(YatricesError, OSError):
    """A file that cannot be opened, read or written, or holds something that is not a number (also an OSError)."""
