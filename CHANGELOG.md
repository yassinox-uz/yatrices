# Changelog

All notable changes to Yatrices are recorded in this file, with the most recent first.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and version numbers follow [Semantic Versioning](https://semver.org/). Whilst the version number begins with `0.`, any part of the library may still change between releases.


## [Unreleased]

## [0.0.8] - 2026-12-22

The features update: the everyday tools that NumPy users expect. `Vec` can be sorted, searched, compared and indexed with masks or lists of positions; `Matrix` can be sliced in Python (`A[:, j]`, `A[a:b, c:d]`), stacked and split (with rows and columns inserted or erased), and has per-row and per-column statistics and element-wise maths. Objects can be pickled, saved to CSV and passed to NumPy with `np.asarray`. The engine gains a thread pool (roadmap E1) and a debug mode that checks every index (E4). Code that worked with 0.0.7 still works, except that a list is no longer accepted as a matrix index (see Fixed).

### Added

**YatricesEngine (C++20)**
- New class `Mask` (`yatrices/mask.hpp`): one true/false answer per element, 1-D for a `Vec` and 2-D for a `Matrix`, with `any`, `all`, `count`, `indices`, `&`, `|`, `^`, `~` and `==`.
- New header `yatrices/vec_tools.hpp`: `sort`, `sorted`, `argsort` (stable, NaN last), `cumsum`, `cumprod`, `diff`, `unique`, `median`, `percentile`; `less`, `less_equal`, `greater`, `greater_equal`, `equal`, `not_equal`, `isnan`, `isfinite` (each gives a `Mask`); `where`, `select`, `assign_where`, `take`, `put`, `find` (with `npos`), `contains`, `count`; `divide`, `maximum`, `minimum`, `floor_divide`, `mod` (Python's sign rule), `k / v`; `sin`, `cos`, `tan`, `tanh`, `floor`, `ceil`, `round(v, decimals)`, `relu`.
- `Vec::insert` (one value or a whole vector, also into itself), `Vec::erase` (one position or a range), and element-wise `v *= w`, `v /= w`.
- `Matrix::block`, `set_block`, `set_row`, `set_col`, `insert_row`, `insert_col`, `append_row`, `append_col`, `erase_row`, `erase_col`.
- `Matrix::min_rows`, `min_cols`, `max_rows`, `max_cols`, `argmin_rows`, `argmin_cols`, `argmax_rows`, `argmax_cols`, `var_rows`, `var_cols`, `std_rows`, `std_cols`, `argmin`, `argmax` (a (row, column) pair), and `A += k`, `A -= k`.
- New header `yatrices/matrix_tools.hpp`: `hstack`, `vstack`, `hsplit`, `vsplit`; element-wise `abs`, `sqrt`, `exp`, `log`, `square`, `pow`, `clip`, `sign`, `sigmoid`, `sin`, `cos`, `tanh`, `relu`, `floor`, `ceil`, `round`, `divide`, `maximum`, `minimum`, `A + k`, `k + A`, `A - k`, `k - A`, `k / A` (roadmap E6); `softmax_rows`, `log_softmax_rows`, `normalise_rows`, `normalise_cols`; `norm_fro`, `norm1`, `norm_inf`, `row_norms`, `col_norms`; the comparisons, `isnan`, `isfinite`, `where`, `select` and `assign_where` for matrices.
- New header `yatrices/io.hpp`: `save_csv`, `load_vec_csv`, `load_matrix_csv`, exact round trip; new error `FileError`.
- New header `yatrices/version.hpp`: `YATRICES_VERSION_MAJOR`, `_MINOR`, `_PATCH`, `YATRICES_VERSION`, and `yatrices::version()`, all taken from the CMake project version.
- `yatrices/yatrices.hpp` now includes every public header.

**yatricespy (Python)**
- `yt.Mask`, with the buffer protocol (`np.asarray(m)` gives a NumPy bool array).
- `v < w`, `v <= 3`, `A > 0`, ... give a `Mask`. `==` and `!=` still give one bool; use `yt.equal` and `yt.not_equal` for one answer per element.
- `v[mask]`, `v[[0, 2, -1]]`, `v[[True, False, ...]]`, and the same keys on the left of `=`.
- `Matrix` indexing: `A[i]` (a row view), `A[i, j]`, `A[i, a:b]`, `A[a:b, j]`, `A[a:b, c:d]` (with any step, negative too), `A[mask]`; all of them work for writing as well, with a number, a `Vec`, a `Matrix` or a list on the right. `for row in A` and `x in A`.
- Operators: `v * w` and `v / w` element by element, `k / v`, `v *= w`, `v /= w`, `//`, `%`, `round(v, 2)`, `f"{v:.2f}"`, `x in v`; `A * B` and `A / B` element by element, `A + k`, `k - A`, `k / A`, `A += k`, `A -= k`, `v @ A`.
- `pickle` and `copy.deepcopy` for `Vec`, `Vecf`, `Matrix`, `Matrixf` and `Mask`.
- `__array__`, so `np.array(v, dtype=np.float32)` and every NumPy function accept our objects; `np.asarray` still shares memory.
- `Vec.sort` (in place), `Vec.argsort`, `Vec.cumsum`, `Vec.cumprod`, and every C++ function listed above, with the matrix methods, except the ones that resize (see Notes).
- Changed copies, which return a new object and leave the original alone: `v.inserted(i, x)` (also several values, a list or a `Vec`), `v.appended(x)`, `v.erased(i)`, `v.erased(start, stop)`; `A.inserted_row(i, row)`, `A.inserted_col(j, col)`, `A.appended_row(row)`, `A.appended_col(col)`, `A.erased_row(i)`, `A.erased_col(j)`. They are written in C++ and allocate once: on a small vector `v.inserted` takes about 0.5 microseconds, against 7.6 for `np.insert`; on 1 000 000 numbers the two are level.
- `yt.save_csv`, `yt.load_vec_csv`, `yt.load_matrix_csv`, `yt.FileError` (also an `OSError`), `yt.version()`. `yt.__version__` now comes from the compiled module, so it can no longer drift from the C++ version.
- The type stub covers everything above.

**Build and continuous integration**
- New CMake option `YATRICES_DEBUG` (roadmap E4): `v[i]`, `VecView[i]`, `A(i, j)`, `row_data`, `swap_rows`, `scale_row` and `add_row_multiple` check their indices and throw `IndexError`. Off by default; release builds pay nothing.
- A new CI job runs the engine tests with `YATRICES_DEBUG=ON`, and the Linux jobs also run `example_features_tour`.

**Examples and tests**
- `cpp/examples/features_tour.cpp` and `python/examples/features_tour.py` go through everything new.
- 273 new C++ checks (791 in total) and `python/tests/test_features.py`, which compares the new functions with NumPy.

### Changed
- Threaded calls (`YATRICES_SPEED=THREADS`) use a pool of helper threads started once, instead of new `std::jthread`s on every call (roadmap E1). On a 2-core test machine a threaded `sum` of 100 000 numbers went from 41 to 26 microseconds.
- `python/README.md` and `cpp/README.md` now cover the public functions of 0.0.7 and 0.0.8, many of which were missing.
- `release_notes.md` holds the notes of this release (it still held those of 0.0.6).
- The version number is now 0.0.8 in `CMakeLists.txt`, `pyproject.toml`, `version.hpp` and `_yatricespy.pyi`; the rest reads it from CMake.

### Fixed
- `A[[0, 2]]` quietly returned `A[0, 2]`, and `A[[0, 1]] = 9` wrote to `A[0, 1]`: pybind11 converts any sequence of two numbers to a `std::pair`, lists included. A list now raises `TypeError`. Write `A[0, 2]` for one element, or use a slice or a `Mask`.
- Two operator declarations shared one line in `vector.hpp`.
- Broken links in `cpp/docs/README.md`, and links to a `docs/` folder that does not exist in the main README and the roadmap.

### Notes
- `Vec` `insert` and `erase`, and `Matrix` `insert_row`, `insert_col`, `append_row`, `append_col`, `erase_row` and `erase_col`, exist in C++ only (not in Python 😭). They can move the numbers to new memory whilst a NumPy array or a view still uses the old memory, which crashes Python. They will be bound once that can be detected (roadmap E7). In Python, use `inserted`, `appended`, `erased` and their row and column versions, which build a new object instead.
- `percentile` and `median` use `std::nth_element` rather than a full sort. On 1 000 000 numbers, `median` takes about 10 ms, like `np.median`; sorting first took 116 ms.
- `round` sends halves away from zero (`0.5` gives `1`), whereas NumPy rounds them to the nearest even number (`0.5` gives `0`).
- The C interface (`python/capi`) does not have the additions of 0.0.7 and 0.0.8 yet.
- With `YATRICES_SPEED=THREADS` on Linux, a process created by `fork()` after a threaded call hangs at its own first threaded call, because the pool's threads do not exist in the child. The default method is not affected, and neither is Windows.
- Verified on Linux (g++ 11.4, Python 3.10): all five speed methods pass the 791 C++ checks with `-Werror`, the debug build passes 794, a THREADS build passes the 791 under AddressSanitizer and UBSan, and the 124 Python tests pass against NumPy. The three example programs run.

### Special 🌟

- Henceforth, Yatrices is no longer an early days project. The little ray has spent its first weeks paddling about in the shallows, bumping into the odd rock (and the odd segfault). It has now found its fins, and it is off to deeper water. It is still a young ray, mind you, so do expect a splash or two. 🌊

## [0.0.7] - 2026-12-13

`Vec` can now grow, be sliced, take a plain number in `+` and `-`, be built from any range, apply the usual maths functions element by element, and compute `softmax` without overflow. A new non-owning `VecView` gives windows onto a `Vec` or a `Matrix` row. Matrices can now be multiplied (roadmap items 1 and 2), and the build works again from a fresh checkout. Python catches up with C++. Code that worked with 0.0.6 still works, except that `min` and `max` now return NaN when the data holds a NaN. 

### Added

**YatricesEngine (C++20)**
- Growth: `capacity`, `reserve`, `resize`, `push_back`, `pop_back`, `append`, `clear`, `shrink_to_fit`, and the free function `concat`. `push_back` doubles the capacity when it is full (starting at 8).
- Slices, as new vectors: `slice(first, last, step)`, `head`, `tail`, `reversed`, and `reverse` in place.
- Scalar arithmetic: `v + k`, `k + v`, `v - k`, `k - v`, `v += k`, `v -= k`.
- Constructors: from any pair of iterators (`Vec(first, last)`), `Vec::from_range` (a `std::vector`, a `std::list`, `std::views::iota`, ...), `zeros`, `full`, `arange`, and `random(n, seed, low, high)`; `to_std_vector` goes the other way.
- `cast<U>()` converts between `Vec<float>` and `Vec<double>`.
- Element-wise functions that run through the speed methods: `abs`, `sqrt`, `exp`, `log`, `square`, `pow`, `clip`, `sign`.
- Numerically stable `logsumexp`, `softmax`, `log_softmax` and `sigmoid`, with defined answers for empty vectors, infinities and NaN.
- `VecView<T>` and `VecView<const T>`: a pointer and a size that own nothing. `Vec::view()`, `Vec::view(first, last)` and `Matrix::row(i)` return one; a `Vec` converts to `VecView<const T>` on its own. Views have `sum`, `dot`, `norm2`, `fill`, `scale`, `assign`, `axpy`, `+=`, `-=`, `subview` and `to_vec`; overlapping views are handled.
- `Matrix::col(j)`, a copy of column `j`.
- `InvalidArgumentError`, for values an operation cannot use (a step of 0, `low > high`, a range end past the end).
- Products, in the new header `yatrices/products.hpp`: `matvec` (also `A * x`), `matvec_transposed` (computes $A^\top x$ without a transpose), `gemv` ($y \leftarrow \alpha Ax + \beta y$ in place), `matmul` (also `A * B`, cache-blocked and threaded by rows), `matmul_naive` (the textbook loop, kept as a reference), `outer`, `gram` ($A^\top A$, one triangle only) and `matrix_power` (repeated squaring).
- `Matrix::zeros`, `ones`, `full`, `identity`, `diag` and `random` (same draws as `Vec::random`, row after row).
- `Matrix` `==` and `!=`.
- `+` reuses the buffer of a temporary on its right as well as on its left, for `Vec` and `Matrix`.
- Example `example_matmul_bench`, which times `matmul_naive` against `matmul` (about 25 times faster at n = 1024).
- New compile-time setting `YATRICES_COL_TILE` (default 256), the column width of a `matmul` block.

**yatricespy (Python)**
- The `Vec` methods and functions that existed only in C++ are now bound: `argmin`, `argmax`, `prod`, `variance`, `stddev`, `normalise`, `normalised`, `count_nonzero`, `has_nan`, `distance`, `distance1`, `distance_inf`, `lerp`, `lincomb`, `cosine_similarity`, and `==` / `!=`.
- The buffer protocol on `Vec`, `Vecf`, `Matrix`, `Matrixf` and the views: `np.asarray(v)` shares memory with `v` instead of copying it.
- Slicing with Python's rules, for reading (`v[1:4]`, `v[::-1]`) and writing (`v[1:3] = 0`, `v[::2] = [1, 2, 3]`).
- `astype("float32")` and `astype("float64")` (NumPy types and `float` work too).
- Everything new in C++ listed above, except the growth methods (see Notes). `abs` and `pow` exist as `yt.abs` and `yt.pow` but stay out of `__all__`, so a star import never hides Python's own.
- New classes `VecView` and `VecViewf`, returned by `Vec.view()` and `Matrix.row()`; they keep their owner alive.
- `A @ B` and `A @ x`, `yt.matvec`, `yt.matvec_transposed`, `yt.gemv`, `yt.matmul`, `yt.matmul_naive`, `yt.outer`, `yt.gram`, `yt.matrix_power`; `Matrix.zeros`, `ones`, `full`, `identity`, `diag`, `random`; `==` and `!=` on matrices. All are in the type stub.

### Changed
- `Vec::min`, `Vec::max`, `Matrix::min` and `Matrix::max` return NaN when any element is NaN, as `argmin`/`argmax` and NumPy already did. They now run through the speed methods instead of `std::min_element`.
- `resize` and `append` grow the capacity geometrically (at least double, never below 8), like `push_back`, so growing one element at a time costs linear time in total instead of quadratic.
- The range constructor `Vec(first, last)` allocates once and writes in place for forward ranges.

### Fixed
- A fresh `cmake -S . -B build` failed: the examples had been moved into `cpp/include/examples/` while `cpp/CMakeLists.txt` still pointed at `cpp/examples/`. They are back in `cpp/examples/`.
- `Vec::arange` with an enormous number of steps converted an out-of-range float to `size_t`, which is undefined behaviour; it now throws `AllocationSizeError`.
- `Vec::random` accepted bounds whose difference overflows to infinity (`-max` to `max`); it now throws `InvalidArgumentError`.
- `Vec(first, last)` leaked its buffer if reading the range threw an exception; the constructor now delegates to `Vec()` so the destructor runs.
- Removed the empty file `examples/main.cpp`.

### Notes
- Growing a `Vec` can move its numbers to new memory, which leaves every view, pointer and NumPy array onto the old memory dangling. In C++ this is your responsibility, as with `std::vector`; Python gets no growth methods so that `np.asarray(v)` and views always stay valid.
- `exp`, `log`, `pow` and `sigmoid` call `std::exp` and friends, which compilers do not vectorise without fast-math. On 3 million doubles `yt.exp` is about 2 times slower than `np.exp`; `softmax` and `v + 1` are faster than their NumPy equivalents.
- `random` gives the same numbers for the same seed with the same standard library; GCC, Clang and MSVC may give different ones.
- Verified on Linux (g++ 13.3 with all five speed methods and `-Werror`, clang++, and g++ with AddressSanitizer and UBSan): 406 C++ checks and 76 Python tests pass.
- After the products and fixes, verified on Windows (MSYS2 UCRT64 g++ 16.2, all five speed methods with `-Wall -Wextra -Wshadow -Wconversion -Werror`, THREADS with tiny tiles and thresholds, and UBSan; Python 3.14): 518 C++ checks and 92 Python tests pass.

## [0.0.6] - 2026-12-01

Five speed methods for every `Vec` and `Matrix` loop, a filled-in C interface, and pybind11 on by default. The public C++ and Python APIs are unchanged: code that worked with 0.0.5 works with 0.0.6.

### Added

**YatricesEngine (C++20)**
- A choice of five speed methods at the top of `cpp/src/internal.hpp`, selected by one line (`#define YATRICES_SPEED ...`) or by CMake (`-DYATRICES_SPEED=THREADS`), which wins over the line:
  1. `SCALAR`: one plain loop and one running total, the reference for debugging;
  2. `UNROLL`: the loop body written out 4 times per turn, with 4 running totals;
  3. `ACCUMULATORS`: 128 bytes of running totals mapped onto SIMD registers (the default, and the 0.0.5 behaviour);
  4. `OMP_SIMD`: `#pragma omp simd` on every loop, with `-fopenmp-simd`, which needs no OpenMP runtime;
  5. `THREADS`: arrays of at least `YATRICES_THREAD_MIN` (65,536) elements are split between the CPU cores with `std::jthread`; each core runs method 3, and smaller arrays stay on one core.
- Exactly one method must be selected: an unknown value stops the build with a message saying where to choose.
- Three tuning knobs next to it: `YATRICES_THREAD_MIN`, `YATRICES_MAX_THREADS` (64) and `YATRICES_TILE` (32, the tile side used by the transposes).
- New CMake cache variable `YATRICES_SPEED` (`SCALAR`, `UNROLL`, `ACCUMULATORS`, `OMP_SIMD` or `THREADS`); CMake prints the method in use when it configures.

**C interface (`python/capi`)**
- `capi.h` and `capi.cpp` are no longer empty: about 100 `yt_` functions give C, `ctypes` and any language that can call C access to everything `Vecd` and `Matrixd` can do, through opaque `yt_vec*` and `yt_mat*` handles.
- Every function that can fail returns a `yt_status` code (`YT_ERR_INDEX`, `YT_ERR_SIZE_MISMATCH`, ...); `yt_last_error()` gives the engine's message, kept per thread. No C++ exception ever crosses into C.
- `yt_version()` and `yt_speed_method()` report the version and the speed method the library was built with.
- The row operations (`yt_mat_swap_rows`, `yt_mat_scale_row`, `yt_mat_add_row_multiple`) check their indices, unlike their unchecked C++ counterparts.
- Only the `yt_` functions are exported from the shared library (hidden visibility, `__declspec(dllexport)` on Windows); MinGW builds link the C++ runtime statically, as the Python module already did.

### Changed

**YatricesEngine (C++20)**
- Every kernel in `internal.hpp` is now built from two loop shapes, "do something at every index" (`for_each_index`) and "combine one value per index" (`reduce_index`, `sum_index`), which apply the selected method.
- Loops that used to be written by hand inside the classes now go through the kernels, so they benefit from the chosen method: `Vec::scale`, `/=`, `fill`, `prod`, `norm_inf`, `count_nonzero`, `has_nan`, `all_finite`, `linspace`, the fallback of `norm2`, `distance_inf`, the self-aliasing cases of `+=`, `-=` and `axpy`; `Matrix::scale`, `/=`, `fill`, `scale_row`, `max_abs`, `all_finite` and `-=` with itself.
- `norm_inf`, `max_abs` and `distance_inf` compare the bit patterns of `|x|` as unsigned integers, which keeps their answer (NaN wins, as before) but lets the compiler vectorise them: about 4 times faster on 3 million doubles.
- `all_finite` and `has_nan` count instead of stopping at the first bad value, which lets them vectorise; `all_finite` uses the fact that `x - x` is `0` only for finite `x`.
- With `THREADS`, `Matrix::transposed`, `transpose_in_place`, `sum_rows`, `sum_cols`, `add_to_rows`, `subtract_from_rows` and `centre_columns` split their rows, tiles or columns between threads. A kernel called from inside a thread never splits again.
- The engine now links `Threads::Threads`, and GCC and Clang builds get `-fopenmp-simd`.

**Build**
- `YATRICES_BUILD_PYTHON` is now `ON` by default: pybind11 is the default way into Python. If Python or pybind11 isn't found, the module is skipped with a warning explaining how to point CMake at pybind11, instead of stopping the build.
- `YATRICES_BUILD_CAPI` stays `OFF`; turn it on with `-DYATRICES_BUILD_CAPI=ON`.
- The version number is now 0.0.6 in `CMakeLists.txt`, `pyproject.toml`, `yatricespy.__version__` and `_yatricespy.pyi`.

**Documentation**
- `cpp/README.md` has a new section, "Choosing a speed method", with a table of the five methods and when to pick each, and an updated options table; its quick `g++` command now lists `matrix.cpp` and `-pthread`.
- `python/README.md` explains how to pass a speed method to pip (`-Ccmake.define.YATRICES_SPEED=THREADS`) and how to build and use the C interface, from C and from `ctypes`.
- The main README mentions both.

### Notes
- Verified on Linux (g++ 13.3): the 230 C++ checks and the 54 Python tests pass with each of the five methods, and a stress test on 3 million elements (sums, dot, norms with NaN and infinity, transposes, row and column sums) gives the same results with all five.
- Methods 2 to 5 add numbers in a different order from method 1, so a sum of floats can differ in its last digits between methods. This was already true of 0.0.5's method 3.
- `std::min_element` and `std::max_element` still serve `min` and `max`, and `argmin`, `argmax`, `allclose` and `==` keep their early exit, so their behaviour with NaN is unchanged.

## [0.0.5] - 2026-11-21

A documentation release for yatricespy. No behaviour changes: the compiled module and the C++ engine are exactly as in 0.0.4.

### Added

**yatricespy (Python)**
- `_yatricespy.pyi` now describes every class, method, property, operator, module function and error, with a worked example wherever one helps, so that your editor shows the explanation when you hover over a name.
- The same file opens with the version and a short NumPy-style guide to using the package (`import yatricespy as yt`, `Vec`, `Matrix`, `@`, `.T`).

### Changed
- The version number is now 0.0.5 in `CMakeLists.txt`, `pyproject.toml` and `yatricespy.__version__`.
- `python/README.md` says that the type hints carry these descriptions.

### Notes
- The descriptions were checked against `bindings/bindings.cpp` and `cpp/src`, which led to three corrections: `set_diagonal` raises `WrongSizeError`, and `add_to_rows` and `subtract_from_rows` raise `SizeMismatchError`.

## [0.0.4] - 2026-11-21

`Matrix` reaches Python. Everything the C++ `Matrix` could do in 0.0.3 can now be done from yatricespy.

### Added

**yatricespy (Python)**
- `yt.Matrix` (float64, also `yt.Matrixd`) and `yt.Matrixf` (float32), bound to `Matrix<double>` and `Matrix<float>`.
  - Constructors for zeros (`Matrix(2, 3)`), a constant (`Matrix(2, 3, 7.0)`) and a list of rows (`Matrix([[1, 2], [3, 4]])`, which also accepts a 2-D NumPy array).
  - `shape`, `rows`, `cols`, `size`, `len`, `empty` and `is_square`.
  - `A[i, j]` for reading and writing, with negative indices; row and column indices are checked separately and the error names the axis.
  - `tolist`, `flatten`, `reshape`, `copy`, `copy.copy` and `copy.deepcopy`.
  - `repr` and `str` with aligned columns, for example `Matrix([[1, 2],\n        [3, 4]])`.
  - Arithmetic, entry by entry: `+`, `-`, unary `-` and `+`, `*` and `/` by a scalar, and `+=`, `-=`, `*=`, `/=` in place. Also `fill`, `scale` and `apply(f)`.
  - `transposed()`, the NumPy-style property `A.T`, and `transpose_in_place()`.
  - `trace`, `diagonal(k)` and `set_diagonal(d, k)`.
  - The three row operations `swap_rows`, `scale_row` and `add_row_multiple`, with checked indices.
  - Reductions: `sum`, `mean`, `min`, `max`, `max_abs`, `all_finite`, `sum_rows`, `sum_cols`, `mean_rows` and `mean_cols`.
  - `dtype`, `alignment` and `default_tolerance()`, as on `Vec`.
- New module functions `yt.add_to_rows`, `yt.subtract_from_rows` and `yt.centre_columns`; `yt.hadamard` and `yt.allclose` now accept two matrices as well as two vectors.
- The four matrix errors as Python classes: `yt.ShapeMismatchError`, `yt.NotSquareError`, `yt.RaggedRowsError` and `yt.EmptyMatrixError`. Each inherits from `yt.YatricesError` and from `ValueError`.
- Type hints for all of the above in `_yatricespy.pyi`.
- `python/examples/matrix_tour.py` and `python/tests/test_matrix.py` (29 tests against NumPy, run for both `Matrix` and `Matrixf`).

### Changed
- The version number is now 0.0.4 in `CMakeLists.txt`, `pyproject.toml` and `yatricespy.__version__`.
- The main README, `python/README.md` and `TESTING.md` describe the Python `Matrix`; `TESTING.md` no longer claims that the C++ tests are empty.

### Notes
- Verified on Linux (g++ 11.4, Python 3.10): 54 Python tests pass (25 for `Vec`, 29 for `Matrix`) and both Python examples run.
- `A @ B` and `A @ x` are still missing; the matrix products are the first item of `ROADMAP.md`.

## [0.0.3] - 2026-11-20

The whole project moves from C++17 to C++20. The public API is unchanged: code that compiled against 0.0.2 compiles against 0.0.3 with a C++20 compiler.

### Changed

**YatricesEngine (C++20)**
- The required standard is now C++20, in `CMakeLists.txt` (`CMAKE_CXX_STANDARD 20`) and in `cpp/CMakeLists.txt` (`cxx_std_20`, which propagates to anything that links against the engine). Supported compilers: GCC 10, Clang 15 and Visual Studio 2019 16.10, or newer.
- A new concept, `Scalar`, replaces the `static_assert` inside `Vec` and `Matrix`. Every class template and free function that takes a `Vec<T>` or a `Matrix<T>` is now written `template <Scalar T>`, so `Vec<int>` is rejected at the point of use with "constraints not satisfied" instead of an error from deep inside the class.
- `apply` is constrained with `std::invocable<T>`; `default_tolerance` with `std::floating_point`; `approx_equal` with a `requires` clause in place of its `static_assert`.
- `non_deduced_t<T>` is now an alias for the standard `std::type_identity_t<T>`; the hand-written `non_deduced` struct is gone.
- The alignment hint in `cpp/src/internal.hpp` uses the portable `std::assume_aligned<64>` rather than the GCC/Clang built-in, so MSVC now receives it too.
- The version number is now 0.0.3 in `CMakeLists.txt`, `pyproject.toml` and `yatricespy.__version__`.

**Project**
- The READMEs, the badge, the SVG banners, the VS Code build task and the lessons (`run_lessons.py`, `README.txt`) now say C++20 and pass `-std=c++20` or `/std:c++20`.
- `cpp/README.md` gains a "Language standard" section listing the C++20 features the engine uses.

### Removed
- `operator!=` for `Vec`. C++20 rewrites `a != b` as `!(a == b)` automatically, so `!=` keeps working in C++ and in Python.

### Notes
- Verified on Linux (g++ 11.4, Python 3.10): 230 C++ checks, the three examples and the 25 Python tests pass; the `should_fail` lessons still fail to compile as intended.
- The PNG banners in `assets/github/images/` still read C++17; they must be re-exported from the updated SVGs.

## [0.0.2] - 2026-11-18

Matrices arrive in the C++ engine, the C++ tests become real, and the source code loses its comments. Python bindings for `Matrix` come in a later release.

### Added

**YatricesEngine (C++17)**
- `Matrix<T>` for `float` and `double`, with the aliases `Matrixf` and `Matrixd`. It follows the design of `Vec`.
  - Row-major storage in a single buffer aligned on a 64-byte boundary; each object occupies 24 bytes (a pointer, the number of rows and the number of columns).
  - Constructors for zeros, a constant, uninitialised memory and a nested list such as `{{1, 2}, {3, 4}}`.
  - A complete rule of five; a copy reuses the existing buffer whenever the element count matches.
  - Element access through `(i, j)` (unchecked) and `at(i, j)` (checked), along with `data()`, `row_data(i)`, `begin()` and `end()`.
  - Shape: `rows`, `cols`, `size`, `empty`, `is_square`, `reshape` and `flatten`.
  - Arithmetic, entry by entry: `+`, `-`, unary `-`, `*` and `/` by a scalar, with `+=`, `-=`, `*=` and `/=`; temporaries are reused, as with `Vec`. Also `fill`, `scale`, `apply` and `hadamard`.
  - `transposed()` (cache-blocked, about 5 to 8 times faster than the plain double loop on 1024 x 1024 and 2048 x 2048 matrices) and `transpose_in_place()`.
  - `trace`, `diagonal(k)` and `set_diagonal(d, k)`.
  - The three elementary row operations: `swap_rows`, `scale_row` and `add_row_multiple`.
  - Reductions: `sum`, `mean`, `min`, `max`, `max_abs`, `all_finite`, `sum_rows`, `sum_cols`, `mean_rows` and `mean_cols`. `sum_cols` adds whole rows rather than walking down columns, which makes it about 20 times faster on large matrices.
  - Broadcasting: `add_to_rows`, `subtract_from_rows` and `centre_columns`.
  - `allclose`, `to_string` (columns aligned) and `operator<<`.
- New `Vec` features: `ones`, `unit` and `linspace`; `apply`; `argmin` and `argmax`; `prod`, `variance` and `stddev`; `normalise` and `normalised`; `count_nonzero` and `has_nan`; the free functions `lincomb`, `lerp`, `distance`, `distance1`, `distance_inf` and `cosine_similarity`; exact `==` and `!=`.
- New error types: `ShapeMismatchError`, `NotSquareError`, `RaggedRowsError` and `EmptyMatrixError`. `IndexError` can now name the axis (row or column) and `AllocationSizeError` reports a matrix whose `rows * cols` overflows.
- An example program, `example_matrix_ops`, and the first real engine tests (230 checks) in `cpp/tests/test_main.cpp`.

### Changed
- The version number is now 0.0.2 everywhere it appears: `CMakeLists.txt`, `pyproject.toml`, `yatricespy.__version__` and the README badge.
- The main README now describes the state of 0.0.2 (Matrix in C++, real C++ tests, what is still missing) and announces the planned PyPI and vcpkg releases.
- `cpp/README.md` lists the `Matrix` type, the new `Vec` functions, the new errors and the `matrix_ops` example; `python/README.md` explains that yatricespy is not on PyPI yet.
- The aligned allocator and the fast loops moved from `vector.cpp` into the private header `cpp/src/internal.hpp`, so that `Vec` and `Matrix` share them.

### Removed
- Every comment in the source code: all `.cpp`, `.hpp` and `.h` files of YatricesEngine, the pybind11 bindings and the C API, plus the comments in the CMake files and the Python package, tests and examples. The code is meant to read on its own; explanations live in the READMEs. A copy of the commented files is kept on my computer, outside the repository. The stubs in `after/` keep their comments, since they are nothing but comments.

### Planned
- yatricespy will be published on [PyPI](https://pypi.org/), so that `pip install yatricespy` works without cloning the repository.
- YatricesEngine will be published on [vcpkg](https://vcpkg.io/), so that C++ projects can depend on it directly.

### Fixed
- `Vec::operator+=` and `Vec::operator-=` passed the same pointer twice to a kernel whose arguments are marked `__restrict__`. That is undefined behaviour, even though the results happened to be correct. They now use a dedicated in-place kernel.

## [0.0.1] - 2026-11-16

The first release. It provides a vector type in C++, which is also available from Python. Matrices are the next step; the order of work is set out in `ROADMAP.md`.

### Added

**YatricesEngine (C++17)**
- `Vec<T>` for `float` and `double`, with the aliases `Vecf` and `Vecd`.
  - Each object occupies 16 bytes (a pointer and a size), and its buffer is aligned on a 64-byte boundary.
  - Constructors for `n` zeros, `n` copies of a value, `n` uninitialised elements (via the `uninitialised` tag), and an initialiser list such as `{1.0, 2.0, 3.0}`.
  - A complete rule of five: copies reuse the existing buffer where the sizes match, and moves never copy.
  - Element access through `[]` (unchecked) and `at()` (checked).
- Arithmetic: `+`, `-`, unary `-`, and `*` and `/` by a scalar, together with `+=`, `-=`, `*=` and `/=`.
  - Temporaries are reused, so that `x + y + z` allocates memory only once.
  - `2 * v` is accepted even when `v` holds doubles.
- Kernels: `fill`, `scale`, `axpy` and `dot`.
- Products: `hadamard`, and `cross` for three-dimensional vectors only.
- Norms: `norm1`, `norm2` (protected against overflow) and `norm_inf`.
- Reductions: `sum`, `mean`, `min` and `max`.
- Geometry: `angle` and `project`.
- Floating-point helpers: `approx_equal`, `allclose`, `default_tolerance` and `all_finite`.
- Printing through `to_string` and `operator<<`. Values are rounded only on output, never in storage.
- Error types: `IndexError`, `SizeMismatchError`, `EmptyVectorError`, `WrongSizeError`, `ZeroVectorError`, `AllocationSizeError` and `OutOfMemoryError`.
- A single umbrella header, `yatrices/yatrices.hpp`, which includes the entire engine.
- Two example programs: `example_vector_ops` and `example_float_sum`.

**yatricespy (Python 3.10+)**
- Python bindings for the whole of the engine, built with scikit-build-core and pybind11.
  - `Vec` (double precision, also available as `Vecd`) and `Vecf` (single precision), each of which may be constructed from a size, from a size and a value, or from any sequence of numbers.
  - Element access by index, including negative indices, together with iteration, `len()`, `tolist()` and copying.
  - All arithmetic operators: `+`, `-`, unary `-` and `+`, multiplication and division by a scalar, and the in-place forms `+=`, `-=`, `*=` and `/=`, which modify the existing object rather than creating a new one.
  - The `@` operator as a shorthand for the dot product, in keeping with NumPy.
  - Every method of the C++ vector: `fill`, `scale`, `axpy`, `dot`, `norm1`, `norm2`, `norm_inf`, `sum`, `mean`, `min`, `max` and `all_finite`.
  - The free functions `hadamard`, `cross`, `angle`, `project`, `allclose` and `approx_equal`.
- Each engine error is raised in Python as an exception class of its own. Every class derives both from `YatricesError` and from the corresponding built-in exception (`IndexError`, `ValueError` or `MemoryError`), so that existing `except` clauses behave as expected.
- Type hints (`_yatricespy.pyi` and `py.typed`), enabling editors to offer autocompletion and to check calls.
- A suite of 25 tests, in which every numerical result is verified against NumPy, and an example script, `python/examples/vector_tour.py`.

**Project**
- A CMake build, with options to build only the parts required (tests, examples, Python module, C API).
- A README for each library, together with `TESTING.md` and `ROADMAP.md`, which sets out the next ten algorithms and the order in which they depend upon one another.
- The logo and three banners.
- The C++ tests and the C API are placeholders for the time being.

### Notes
- Verified on Windows (MSYS2 g++, Python 3.14) and on Linux (g++, Python 3.13).

[Unreleased]: https://github.com/yassinox12834/yatrices/compare/v0.0.8...HEAD
[0.0.8]: https://github.com/yassinox12834/yatrices/compare/v0.0.7...v0.0.8
[0.0.7]: https://github.com/yassinox12834/yatrices/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/yassinox12834/yatrices/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/yassinox12834/yatrices/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/yassinox12834/yatrices/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/yassinox12834/yatrices/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/yassinox12834/yatrices/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/yassinox12834/yatrices/releases/tag/v0.0.1
