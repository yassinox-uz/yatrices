# yatricespy (Python library)

The Python front end of YatricesEngine. Every function runs in the C++ engine in `../cpp`; Python only passes the call along.

## Installing

From the project folder:

```bash
python -m pip install ".[test]"
python -m pytest
```

pip compiles the engine, so CMake and a C++20 compiler must be on your PATH.

**On Windows**, MSYS2's g++ (the UCRT64 one, `C:\msys64\ucrt64\bin`) works with a normal python.org Python; this has been tested with Python 3.14. The build links the compiler's runtime into the module, because Python does not search `PATH` for the DLLs that a module needs. The free [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) should work as well, but that route has not been tested.

Be careful which `python` you run: on a machine with MSYS2, typing `python` may start MSYS2's own Python, which has no pip. Check with `where python`, or write the full path to the interpreter you want:

```powershell
& "C:\Users\you\AppData\Local\Python\bin\python.exe" -m pip install ".[test]"
```

The dot at the end means "this folder": pip builds the package from your copy and never downloads Yatrices from PyPI. yatricespy isn't on PyPI yet; I'll publish it there later, and then `pip install yatricespy` will be enough.

After changing any C++ file, run the `pip install` line again to rebuild.

## Using it

It is wholeheartedly recommended to import the package as `import yatricespy as yt`. It's the same kind of acronym as `import numpy as np`, and all the examples here use it.

```python
import yatricespy as yt

x = yt.Vec([1, 2, 3])      # from a list
z = yt.Vec(3)              # [0, 0, 0]
s = yt.Vec(3, 7.0)         # [7, 7, 7]

x + x, x - x, -x, 2 * x, x / 2   # new vectors
x += x                           # in place, same object

x[0], x[-1]                # indexing, negative indices included
x[1] = 10.0
list(x), x.tolist()        # back to a plain list
```

There are two vector types, matching the C++ ones:

| Python | C++ | Values |
|---|---|---|
| `yt.Vec` (also `yt.Vecd`) | `Vec<double>` / `Vecd` | 64-bit floats, like NumPy's default |
| `yt.Vecf` | `Vec<float>` / `Vecf` | 32-bit floats: half the memory, fewer digits |

You can't mix them: `yt.Vec([1]) + yt.Vecf([1])` raises a `TypeError`.

A longer tour is in [`examples/vector_tour.py`](examples/vector_tour.py).

### Matrices

Since 0.0.4, the engine's `Matrix` is available from Python too.

```python
A = yt.Matrix([[1, 2, 3],
               [4, 5, 6]])   # from a list of rows
Z = yt.Matrix(2, 3)          # 2 x 3 zeros
C = yt.Matrix(2, 3, 7.0)     # 2 x 3 sevens

A.shape                      # (2, 3)
A[1, 2], A[-1, -1]           # one element, negative indices included
A[0, 0] = 10.0
A + C, A - C, -A, 2 * A, A / 2   # new matrices, element by element
A.T                          # the transpose, a new 3 x 2 matrix
A.tolist()                   # back to a list of rows
```

Every row must have the same length: `yt.Matrix([[1, 2], [3]])` raises `yt.RaggedRowsError`. A NumPy 2-D array works as the list of rows, too: `yt.Matrix(np.eye(3))`.

| Python | C++ | Values |
|---|---|---|
| `yt.Matrix` (also `yt.Matrixd`) | `Matrix<double>` / `Matrixd` | 64-bit floats |
| `yt.Matrixf` | `Matrix<float>` / `Matrixf` | 32-bit floats |

As with vectors, the two can't be mixed, and a `Matrix` only works with a `Vec` (a `Matrixf` with a `Vecf`).

`A @ B` and `A @ x` are the matrix products, since 0.0.7.

A longer tour is in [`examples/matrix_tour.py`](examples/matrix_tour.py).

### Masks, slices and files

New in 0.0.8:

```python
v = yt.Vec([5, 1, 4])
v > 2                        # Mask([True, False, True])
v[v > 2]                     # [5, 4]
v[v > 2] = 0                 # v is now [0, 1, 0]
yt.sort(v), v.argsort()      # a sorted copy; the positions that sort v
yt.median(v)                 # 0.0

A = yt.Matrix([[1, 2, 3], [4, 5, 6]])
A[0], A[:, 1]                # row 0 (a view) and column 1 (a copy)
A[0:2, 1:3]                  # a 2 x 2 matrix (a copy)
A[A > 4] = 0
yt.hstack([A, A]).shape      # (2, 6)

yt.save_csv(A, "a.csv")
yt.load_matrix_csv("a.csv") == A   # True
```

`==` compares two whole objects and gives one bool; `yt.equal(v, w)` gives one answer per element. A list is not a matrix index: `A[[0, 2]]` raises `TypeError`, and `A[0, 2]` is one element.

Nothing in Python resizes a `Vec` or a `Matrix` in place, because `np.asarray(v)` shares memory with `v`. These methods return a new object instead:

```python
v = yt.Vec([1, 2, 3])
v.inserted(1, 9)             # [1, 9, 2, 3]
v.appended(4, 5)             # [1, 2, 3, 4, 5]
v.erased(0)                  # [2, 3]
v = v.appended(4)            # keep the result by giving it the same name

A = yt.Matrix([[1, 2], [3, 4]])
A.inserted_row(1, [7, 8])    # [[1, 2], [7, 8], [3, 4]]
A.appended_col([7, 8])       # [[1, 2, 7], [3, 4, 8]]
A.erased_row(0)              # [[3, 4]]
```

Each call copies everything, so to build a long vector, fill a Python list first and make one `Vec` at the end.

More in [`examples/features_tour.py`](examples/features_tour.py); the type stub describes every function.

## Everything available

**Methods on `Vec` and `Vecf`**

| Method | Result |
|---|---|
| `size()`, `len(v)`, `empty()` | number of elements; whether there are none |
| `v[i]`, `v[i] = value` | read or write one element (`-1` is the last) |
| `tolist()`, `copy()` | a plain list; an independent copy |
| `fill(value)`, `scale(alpha)` | set every element; multiply every element (in place) |
| `axpy(alpha, x)` | `v += alpha * x` (in place) |
| `dot(other)`, `v @ other` | dot product |
| `norm1()`, `norm2()`, `norm_inf()` | sum of absolute values; length; largest absolute value |
| `sum()`, `mean()`, `min()`, `max()` | the usual reductions |
| `prod()`, `variance()`, `stddev()` | product; variance; standard deviation |
| `argmin()`, `argmax()` | position of the smallest or largest element |
| `count_nonzero()`, `has_nan()` | how many elements aren't 0; whether there is a NaN |
| `all_finite()` | `False` if anything is NaN or infinite |
| `normalise()`, `normalised()` | give the vector length 1, in place or as a copy |
| `v[a:b:c]`, `head(n)`, `tail(n)`, `reversed()` | copies of a part, or of the whole in reverse order |
| `reverse()`, `sort()` | in place |
| `argsort()`, `cumsum()`, `cumprod()` | positions that sort the vector; running sum; running product |
| `inserted(i, x)`, `appended(x)`, `erased(i)`, `erased(start, stop)` | a new, longer or shorter vector |
| `view()`, `view(start, stop)` | a `VecView`: a window that shares the memory |
| `astype("float32")` | convert to `Vecf` (or back to `Vec`) |
| `Vec.zeros`, `ones`, `full`, `unit`, `linspace`, `arange`, `random` | ready-made vectors |
| `Vec.dtype`, `Vec.default_tolerance()` | `"float64"`; the tolerance `allclose` uses by default |

**Methods on `Matrix` and `Matrixf`**

| Method | Result |
|---|---|
| `shape`, `rows()`, `cols()`, `size()`, `len(A)` | `(rows, cols)`; rows; columns; `rows * cols`; rows |
| `empty()`, `is_square()` | whether there are no elements; whether `rows == cols` |
| `A[i, j]`, `A[i, j] = value` | read or write one element (`-1` is the last row or column) |
| `tolist()`, `flatten()`, `copy()` | a list of rows; every element in a `Vec`, row after row; an independent copy |
| `reshape(rows, cols)` | change the shape in place, keeping the number of elements |
| `fill(value)`, `scale(alpha)`, `apply(f)` | set every element; multiply every element; replace each `x` by `f(x)` (all in place) |
| `transposed()`, `A.T` | a new matrix with rows and columns swapped |
| `transpose_in_place()` | the same without a copy (square matrices only) |
| `trace()` | sum of the main diagonal (square matrices only) |
| `diagonal(k=0)`, `set_diagonal(d, k=0)` | read or overwrite a diagonal: `0` is the main one, `k > 0` above, `k < 0` below |
| `swap_rows(i, j)`, `scale_row(i, alpha)`, `add_row_multiple(target, source, alpha)` | the three elementary row operations, in place |
| `sum()`, `mean()`, `min()`, `max()`, `max_abs()` | reductions over every element |
| `sum_rows()`, `sum_cols()`, `mean_rows()`, `mean_cols()` | one result per row or per column, as a vector |
| `argmin()`, `argmax()` | the `(row, column)` of the smallest or largest element |
| `min_rows()`, `max_rows()`, `argmin_rows()`, `argmax_rows()`, `var_rows()`, `std_rows()` | one result per row; the same names ending in `_cols` give one per column |
| `all_finite()` | `False` if anything is NaN or infinite |
| `row(i)`, `col(j)`, `set_row(i, v)`, `set_col(j, v)` | a view of a row; a copy of a column; overwrite one |
| `block(i, j, h, w)`, `set_block(i, j, B)` | copy or overwrite an `h` by `w` rectangle |
| `inserted_row(i, r)`, `appended_row(r)`, `erased_row(i)` | a new matrix with one row more or less |
| `inserted_col(j, c)`, `appended_col(c)`, `erased_col(j)` | the same for columns |
| `Matrix.zeros`, `ones`, `full`, `identity`, `diag`, `random` | ready-made matrices |
| `Matrix.dtype`, `Matrix.default_tolerance()` | `"float64"`; the tolerance `allclose` uses by default |

**Functions**

| Function | Result |
|---|---|
| `yt.hadamard(x, y)` | element-wise product (two vectors or two matrices) |
| `yt.cross(x, y)` | cross product (size 3 only) |
| `yt.angle(x, y)` | angle between two vectors, in radians |
| `yt.project(v, onto)` | projection of `v` onto the direction of `onto` |
| `yt.add_to_rows(A, v)`, `yt.subtract_from_rows(A, v)` | add or subtract `v` to every row of `A`, in place |
| `yt.centre_columns(A)` | make every column of `A` average 0, in place; returns the column means |
| `yt.allclose(x, y, rtol=..., atol=...)` | `True` if every pair of elements is close enough (vectors or matrices) |
| `yt.approx_equal(a, b, rtol=..., atol=...)` | the same test for two plain numbers |
| `yt.distance`, `yt.distance1`, `yt.distance_inf` | distance between two vectors, in each norm |
| `yt.cosine_similarity(u, v)` | cosine of the angle between two vectors |
| `yt.lincomb(alpha, u, beta, v)`, `yt.lerp(u, v, t)` | `alpha * u + beta * v`; the point a fraction `t` of the way from `u` to `v` |

**Products**

| Function | Result |
|---|---|
| `yt.matvec(A, x)`, `A @ x`; `yt.matmul(A, B)`, `A @ B` | matrix products |
| `yt.matvec_transposed(A, x)` | `A.T @ x` without building the transpose |
| `yt.gemv(alpha, A, x, beta, y)` | `y = alpha * A @ x + beta * y`, in place |
| `yt.matmul_naive(A, B)` | the textbook loop, for comparison |
| `yt.outer(u, v)`, `yt.gram(A)`, `yt.matrix_power(A, k)` | outer product; `A.T @ A`; `A` multiplied by itself `k` times |

**Element by element** (vectors and matrices, unless stated)

| Function | Result |
|---|---|
| `yt.abs`, `sqrt`, `exp`, `log`, `square`, `pow`, `clip`, `sign` | the usual maths |
| `yt.sin`, `cos`, `tan` (vectors only), `tanh`, `floor`, `ceil`, `round` | the same; `round` sends halves away from zero |
| `yt.sigmoid`, `relu` | activation functions |
| `yt.divide`, `maximum`, `minimum` | on two objects of the same shape |
| `yt.floor_divide`, `mod` | `//` and `%`, vectors only |
| `yt.less`, `less_equal`, `greater`, `greater_equal`, `equal`, `not_equal`, `isnan`, `isfinite` | a `Mask` |
| `yt.where(mask, a, b)`, `yt.select(x, mask)` | `a` where the mask is true and `b` elsewhere; the chosen elements |

**Ordering and searching** (vectors)

| Function | Result |
|---|---|
| `yt.sort`, `argsort`, `unique`, `median`, `percentile(v, q)` | NaN is sorted last |
| `yt.cumsum`, `cumprod`, `diff` | running sum, running product, differences between neighbours |
| `yt.take(v, positions)`, `yt.concat(a, b)` | the elements at these positions; two vectors joined |
| `yt.find(v, x)`, `yt.count(v, x)` | first position of `x`, or `-1`; how many times it appears |
| `yt.softmax`, `log_softmax`, `logsumexp` | computed without overflow |

**Whole matrices**

| Function | Result |
|---|---|
| `yt.hstack([A, B])`, `yt.vstack([A, B])` | matrices side by side, or on top of each other |
| `yt.hsplit(A, j)`, `yt.vsplit(A, i)` | cut a matrix in two, before column `j` or row `i` |
| `yt.softmax_rows`, `log_softmax_rows` | the same functions, on each row |
| `yt.normalise_rows`, `normalise_cols` | give each row or column length 1, in place |
| `yt.norm_fro`, `norm1`, `norm_inf`, `row_norms`, `col_norms` | matrix norms; the length of each row or column |

**Masks, files and version**

| Name | Result |
|---|---|
| `Mask` | `any()`, `all()`, `count()`, `indices()`, `tolist()`, `shape`, `&`, `\|`, `^`, `~` |
| `yt.save_csv(x, path)`, `yt.load_vec_csv(path)`, `yt.load_matrix_csv(path)` | text files that give back exactly the same numbers; `path` is a string |
| `yt.version()`, `yt.__version__` | the version of the engine |

## Errors

Every error from the engine arrives as its own Python class. Each one inherits from `yt.YatricesError` **and** from the matching built-in error, so either style of `except` works:

| Error | Also a | Raised when |
|---|---|---|
| `yt.IndexError` | `IndexError` | an index is out of range |
| `yt.SizeMismatchError` | `ValueError` | two vectors should have the same size but don't |
| `yt.EmptyVectorError` | `ValueError` | `mean`, `min` or `max` of an empty vector |
| `yt.WrongSizeError` | `ValueError` | `cross` on vectors that aren't of size 3 |
| `yt.ZeroVectorError` | `ValueError` | `angle` or `project` with a vector of zeros |
| `yt.ShapeMismatchError` | `ValueError` | two matrices whose shapes don't fit the operation, or a `reshape` that changes the element count |
| `yt.NotSquareError` | `ValueError` | `trace` or `transpose_in_place` on a matrix that isn't square |
| `yt.RaggedRowsError` | `ValueError` | building a matrix from rows of different lengths |
| `yt.EmptyMatrixError` | `ValueError` | `mean`, `min`, `max` or `max_abs` of an empty matrix |
| `yt.AllocationSizeError` | `ValueError` | a size far too large to exist |
| `yt.InvalidArgumentError` | `ValueError` | a value the operation cannot use (a step of 0, a percentile above 100) |
| `yt.FileError` | `OSError` | a CSV file that can't be opened, read or written |
| `yt.OutOfMemoryError` | `MemoryError` | the computer ran out of memory |

```python
try:
    yt.Vec([1, 2]) + yt.Vec([1, 2, 3])
except yt.SizeMismatchError as e:
    print(e)
# yatrices: operator+: cannot combine a vector of size 2 with one of size 3.
# Both operands must have the same size.
```

`from yatricespy import *` deliberately leaves out `IndexError`, so that it can't hide Python's own one. Write `yt.IndexError` instead.

## Speed method

The engine's loops can run in five ways (one plain loop, unrolled, many accumulators, OpenMP SIMD, or several threads for big arrays); see [the C++ guide](../cpp/README.md#choosing-a-speed-method). pip uses the one selected at the top of `cpp/src/internal.hpp`. To choose another one without editing that file:

```bash
python -m pip install . -Ccmake.define.YATRICES_SPEED=THREADS
```

## The C interface (optional)

pybind11 is the default way into Python and the one `pip` builds. Next to it, `capi/` holds a plain C interface to the engine, for C programs and for any language that can call C, Python's `ctypes` included. It is off by default; turn it on in CMake:

```bash
cmake -S . -B build -DYATRICES_BUILD_CAPI=ON
cmake --build build
```

This builds a shared library (`libyatrices_c.so`, `libyatrices_c.dylib` or `yatrices_c.dll`). Every function is described in [`capi/capi.h`](capi/capi.h): vectors and matrices of `double` are handed out as opaque pointers, every function that can fail returns a status code, and `yt_last_error()` gives the engine's full message. It does not have the additions of 0.0.7 and 0.0.8 yet.

```c
#include "capi.h"

double xs[] = {1, 2, 3}, ys[] = {4, 5, 6};
yt_vec *x, *y;
double d;
yt_vec_from(xs, 3, &x);
yt_vec_from(ys, 3, &y);
if (yt_vec_dot(x, y, &d) == YT_OK) printf("%g\n", d);   /* 32 */
yt_vec_free(x);
yt_vec_free(y);
```

The same from Python, without pybind11:

```python
import ctypes as C

lib = C.CDLL("build/python/capi/libyatrices_c.so")
v = C.c_void_p()
lib.yt_vec_from((C.c_double * 2)(3, -4), 2, C.byref(v))
n = C.c_double()
lib.yt_vec_norm2(v, C.byref(n))
print(n.value)   # 5.0
lib.yt_vec_free(v)
```

## Layout

```
python/
├── yatricespy/   the package users import (plus type hints, with a description of every name, for your editor)
├── bindings/     pybind11 code that exposes the engine as _yatricespy
├── capi/         optional plain C interface, for C and ctypes (off by default)
├── examples/     short scripts showing the library in use
└── tests/        pytest tests, checked against NumPy
```

If you add something to `bindings/bindings.cpp`, add it to `yatricespy/__init__.py` and `yatricespy/_yatricespy.pyi` too, or your editor won't know it exists.
