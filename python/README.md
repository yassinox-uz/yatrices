# yatricespy (Python library)

The Python front end of Yatrices: vectors, matrices, masks and matrix products. The work is done by the [C++ engine](../cpp/README.md); Python only passes the call along.

This page covers installing and using the package. What each function does, and when it raises, is in the reference pages below.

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

### Matrices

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

### Masks, slices and files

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

Longer tours: [vectors](examples/vector_tour.py), [matrices](examples/matrix_tour.py) and [the 0.0.8 features](examples/features_tour.py).

## Reference

| Page | What it covers |
|---|---|
| [Vec](docs/vec.md) | `Vec`, `Vecf`, and the views `VecView`, `VecViewf` |
| [Matrix](docs/matrix.md) | `Matrix`, `Matrixf` |
| [Mask](docs/mask.md) | true/false answers, and choosing elements with them |
| [Functions](docs/functions.md) | everything called as `yt.something(...)` |
| [NumPy, files and errors](docs/numpy_files_errors.md) | sharing memory with NumPy, pickle, CSV, the version, the errors |

## Types

| Python | C++ | Numbers |
|---|---|---|
| `yt.Vec`, also `yt.Vecd` | `Vec<double>` | 64-bit, about 16 digits |
| `yt.Vecf` | `Vec<float>` | 32-bit, about 7 digits, half the memory |
| `yt.Matrix`, also `yt.Matrixd` | `Matrix<double>` | 64-bit |
| `yt.Matrixf` | `Matrix<float>` | 32-bit |
| `yt.VecView`, `yt.VecViewf` | `VecView<T>` | a window onto one of the above |
| `yt.Mask` | `Mask` | `True` or `False` |

The 64-bit and 32-bit types never mix: `yt.Vec([1]) + yt.Vecf([1])` raises `TypeError`, and a `Matrix` only works with a `Vec`. Convert a vector with `v.astype("float32")`; there is no `astype` for matrices yet. Every reference page describes the 64-bit types; the 32-bit ones have the same methods.

## Rules that hold everywhere

- **Operators and functions return a new object.** Methods that change the object return `None`: `v.sort()`, `v.fill(0)`, `A.scale(2)`. `A.apply(f)` is the exception: it changes `A` and returns it.
- **Negative indices count from the end**, as in lists. They are refused by `block`, `set_block`, `view`, `hsplit`, `vsplit` and `unit`, which raise `TypeError`.
- **Nothing resizes in place.** `v.appended(4)` returns a new vector, and `v` is unchanged. The reason is that a NumPy array may be sharing the memory of `v`.
- **Printing rounds** to 15 significant digits (6 for the 32-bit types), so two vectors can look the same and still not be equal.

## What differs from NumPy

| You write | NumPy | yatricespy |
|---|---|---|
| `x == y` | one answer per element | **one** `bool`; use `yt.equal(x, y)` for a `Mask` |
| `if x > 2:` | an error when there are several elements | **always true** unless the mask is empty, see below |
| `v[a:b]`, `A[a:b, c:d]` | a view | a **copy** |
| `A[[0, 2]]` | rows 0 and 2 | `TypeError`: lists are not matrix indices |
| `A + v` | adds `v` to every row | `TypeError`; use `yt.add_to_rows(A, v)` (in place) |
| `v + [1, 2, 3]` | works | `TypeError`; write `v + yt.Vec([1, 2, 3])` |
| `v.variance()` | `np.var` divides by $n$ | divides by $n - 1$; pass `sample=False` for NumPy's answer |
| `yt.round(v)` | 0.5 gives 0 (nearest even) | 0.5 gives 1 (away from zero) |
| `A.sum_rows()` | `A.sum(axis=1)` | one sum per row |
| `A.size()`, `v.size()` | `A.size`, no brackets | a method, with brackets |

**The `if` trap.** Python asks a `Mask` for its length to decide whether it is "true", so any non-empty mask counts as true, even one full of `False`. Always say which question you are asking:

```python
v = yt.Vec([5, 1, 4])
print(bool(v > 100))        # True
print((v > 100).any())      # False
```

For the same reason `2 < v < 5` and `(v > 2) and (v < 5)` silently give the wrong mask. Write `(v > 2) & (v < 5)`, brackets included.

A second difference if you also use the engine from C++: `A * B` is element by element here, and the matrix product there.

## Errors

Every error from the engine is its own class, which inherits from `yt.YatricesError` and from the matching built-in error, so either style of `except` works. The [full list](docs/numpy_files_errors.md) is in the reference.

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
├── docs/         the reference pages
├── bindings/     pybind11 code that exposes the engine as _yatricespy
├── capi/         optional plain C interface, for C and ctypes (off by default)
├── examples/     short scripts showing the library in use
└── tests/        pytest tests, checked against NumPy
```

If you add something to `bindings/bindings.cpp`, add it to `yatricespy/__init__.py` and `yatricespy/_yatricespy.pyi` too, or your editor won't know it exists.
