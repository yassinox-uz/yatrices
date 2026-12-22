# YatricesEngine (C++ library)

The C++ core of Yatrices. Pure C++20, and it knows nothing about Python.

## Language standard

Since 0.0.3 the engine needs C++20 (formerly C++ 17) (GCC 10, Clang 15 or Visual Studio 2019 16.10, or newer). It uses:

- the `Scalar` concept, which restricts `Vec<T>`, `Matrix<T>` and every function taking them to `float` and `double`; using `Vec<int>` now fails with a short "constraints not satisfied" message;
- `std::invocable` on `apply`, `std::floating_point` on `default_tolerance` and `approx_equal`;
- `std::type_identity_t` for `non_deduced_t`, which is kept as an alias;
- rewritten comparisons: only `operator==` is written, and the compiler derives `!=` from it;
- `std::assume_aligned`, so the 64-byte alignment hint now reaches MSVC as well as GCC and Clang.

## Building

YatricesEngine isn't on [vcpkg](https://vcpkg.io/) yet; I'll publish it there later. For now, build it from source:

From the project folder:

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

On Windows with MSYS2, make sure CMake is using `C:/msys64/ucrt64/bin/g++.exe`. If the build folder was configured with another compiler, delete `build/` and run:

```bash
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/g++.exe
```

Useful options:

| Option | Default | What it does |
|---|---|---|
| `YATRICES_BUILD_TESTS` | `ON` | builds the C++ tests |
| `YATRICES_BUILD_EXAMPLES` | `ON` | builds the example programs |
| `YATRICES_BUILD_PYTHON` | `ON` | builds the Python module with pybind11; skipped with a warning if Python or pybind11 isn't found |
| `YATRICES_BUILD_CAPI` | `OFF` | builds the plain C interface (`yatrices_c`), for C, `ctypes` and other languages |
| `YATRICES_DEBUG` | `OFF` | checks the indices of `v[i]`, `A(i, j)` and the row operations (see [Debug mode](#debug-mode)) |
| `YATRICES_SPEED` | empty | the speed method (see below); empty means the one selected in `src/internal.hpp` |

pybind11 is the default route into Python. To build the module with plain CMake, give CMake pybind11's location:

```bash
python -m pip install pybind11
cmake -S . -B build -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
```

To build the C interface as well, add `-DYATRICES_BUILD_CAPI=ON`; for a C++-only build without the warning, add `-DYATRICES_BUILD_PYTHON=OFF`.

## Choosing a speed method

Every loop of `Vec` and `Matrix` (sums, dot products, `+`, `*`, norms, transposes, row sums, ...) goes through the kernels in [`src/internal.hpp`](src/internal.hpp), and those kernels can walk through memory in five different ways. You must keep exactly one selected; the build stops with a clear message otherwise.

| # | Method | How it works | Pick it when |
|---|---|---|---|
| 1 | `SCALAR` | one plain loop, one running total | you're debugging or reading the code; it's the reference |
| 2 | `UNROLL` | the loop body written 4 times per turn, 4 running totals | an older or simpler CPU, or a compiler that vectorises badly |
| 3 | `ACCUMULATORS` | 128 bytes of running totals that the compiler maps onto SIMD registers | most cases; this is the default, and the 0.0.5 behaviour |
| 4 | `OMP_SIMD` | `#pragma omp simd` tells the compiler to vectorise each loop | GCC or Clang, mid-sized arrays that fit in the cache |
| 5 | `THREADS` | arrays of 65,536 elements or more are split between the CPU cores; each core runs method 3 | big vectors and matrices on a machine with several cores |

There are two ways to choose. Either edit the line at the very top of `src/internal.hpp`:

```cpp
#define YATRICES_SPEED YATRICES_SPEED_ACCUMULATORS   // <- your choice goes here
```

or leave the file alone and tell CMake, which wins over that line:

```bash
cmake -S . -B build -DYATRICES_SPEED=THREADS
```

The same file has three tuning knobs, also overridable with `-D` on the compiler line: `YATRICES_THREAD_MIN` (smallest array worth splitting, 65536), `YATRICES_MAX_THREADS` (64) and `YATRICES_TILE` (side of the tiles used by `transposed`, 32).

A few things to know:

- every method gives the same answers up to rounding: methods 2 to 5 add numbers in a different order from method 1, so sums of floats can differ in the last digits;
- `THREADS` does nothing for small arrays, because waking a thread costs more than adding a few thousand numbers; the helper threads start at the first threaded call and are reused after that;
- on Linux, a process created by `fork()` after a threaded call hangs at its own first threaded call;
- with MSVC, `OMP_SIMD` needs `/openmp:experimental`, which CMake adds only when you choose it with `-DYATRICES_SPEED=OMP_SIMD`;
- the C interface reports the method in use: `yt_speed_method()`.

## Using it

One include gives you the whole engine:

```cpp
#include <iostream>
#include "yatrices/yatrices.hpp"

using namespace yatrices;

int main() {
    Vecd x{1, 2, 3};
    Vecd y{4, 5, 6};

    std::cout << x + y << "\n";        // [5, 7, 9]
    std::cout << 2 * x << "\n";        // [2, 4, 6]
    std::cout << x.dot(y) << "\n";     // 32
    std::cout << cross(x, y) << "\n";  // [-3, 6, -3]

    try {
        Vecd bad = x + Vecd{1, 2};     // sizes 3 and 2
    } catch (const SizeMismatchError& e) {
        std::cout << e.what() << "\n"; // says what went wrong and how to fix it
    }
}
```

To use it in your own CMake project, put this folder next to yours and add:

```cmake
add_subdirectory(path/to/yatrices yatrices)
target_link_libraries(your_program PRIVATE Yatrices::Engine)
```

For a quick test without CMake, compile the engine's `.cpp` files along with your own:

```bash
g++ -std=c++20 -O2 -pthread -Icpp/include my_program.cpp cpp/src/*.cpp -o my_program
```

## Everything available

**`Vec<T>`**, for `T` = `float` (`Vecf`) or `double` (`Vecd`):

| Group | What's there |
|---|---|
| Construction | `Vecd(n)` zeros, `Vecd(n, value)`, `Vecd(n, uninitialised)` (not zeroed, for speed), `Vecd{1, 2, 3}` |
| Access | `v[i]` (unchecked, fast), `v.at(i)` (checked), `size()`, `empty()`, `data()`, `begin()`, `end()` |
| In place | `fill`, `scale`, `axpy`, `+=`, `-=`, `*=`, `/=` |
| Arithmetic | `x + y`, `x - y`, `-x`, `2 * x`, `x * 2`, `x / 2` |
| Products | `x.dot(y)`, `hadamard(x, y)`, `cross(x, y)` (size 3 only) |
| Norms | `norm1()`, `norm2()` (overflow-safe), `norm_inf()` |
| Reductions | `sum()`, `mean()`, `min()`, `max()` |
| Geometry | `angle(x, y)`, `project(v, onto)` |
| Floats | `approx_equal(a, b)`, `allclose(x, y)`, `default_tolerance<T>()`, `all_finite()` |
| Printing | `to_string(v)`, `std::cout << v` |
| Since 0.0.2 | `ones`, `unit`, `linspace`, `apply`, `argmin`, `argmax`, `prod`, `variance`, `stddev`, `normalise`, `normalised`, `count_nonzero`, `has_nan`, `==`, `!=`, and the free functions `lincomb`, `lerp`, `distance`, `distance1`, `distance_inf`, `cosine_similarity` |
| Growth | `capacity`, `reserve`, `resize`, `push_back`, `pop_back`, `append`, `clear`, `shrink_to_fit`, `insert`, `erase`, `concat(a, b)` |
| Slices, as copies | `slice(first, last, step)`, `head(n)`, `tail(n)`, `reversed()`; `reverse()` in place |
| Views | `v.view()`, `v.view(first, last)` and `A.row(i)` give a `VecView<T>`, a window that owns nothing |
| Factories | `zeros`, `ones`, `full`, `unit`, `linspace`, `arange`, `random(n, seed, low, high)`, `from_range`, `Vecd(first, last)` |
| Conversions | `cast<float>()`, `to_std_vector()` |
| Scalars | `v + k`, `k - v`, `k / v`, `v += k`, `v -= k`; element by element, `v *= w` and `v /= w` |
| Maths | `abs`, `sqrt`, `exp`, `log`, `square`, `pow`, `clip`, `sign`, `sigmoid`, `softmax`, `log_softmax`, `logsumexp` |

A `VecView<T>` has `sum`, `dot`, `norm2`, `fill`, `scale`, `assign`, `axpy`, `+=`, `-=`, `subview` and `to_vec`.

**`Matrix<T>`** (new in 0.0.2), for `T` = `float` (`Matrixf`) or `double` (`Matrixd`), stored row by row:

| Group | What's there |
|---|---|
| Construction | zeros, a constant, uninitialised, `Matrixd{{1, 2}, {3, 4}}` |
| Access | `m(i, j)` (unchecked), `m.at(i, j)` (checked), `data()`, `row_data(i)`, `begin()`, `end()` |
| Shape | `rows`, `cols`, `size`, `empty`, `is_square`, `reshape`, `flatten` |
| Arithmetic | `+`, `-`, unary `-`, `*` and `/` by a scalar, the `+=` family, `fill`, `scale`, `apply`, `hadamard` |
| Structure | `transposed()`, `transpose_in_place()`, `trace`, `diagonal(k)`, `set_diagonal(d, k)` |
| Row operations | `swap_rows`, `scale_row`, `add_row_multiple` |
| Reductions | `sum`, `mean`, `min`, `max`, `max_abs`, `all_finite`, `sum_rows`, `sum_cols`, `mean_rows`, `mean_cols` |
| Broadcasting | `add_to_rows`, `subtract_from_rows`, `centre_columns` |
| Floats and printing | `allclose`, `to_string`, `std::cout << m` |
| Factories (0.0.7) | `Matrixd::zeros`, `ones`, `full`, `identity`, `diag`, `random`; `A == B`, `A != B` |
| Rows and columns | `A.row(i)` (a view), `A.col(j)` (a copy), `set_row`, `set_col`, `insert_row`, `insert_col`, `append_row`, `append_col`, `erase_row`, `erase_col` |
| Blocks | `block(i, j, h, w)` (a copy), `set_block(i, j, B)` |
| Statistics | `argmin`, `argmax` (a row and a column); `min_rows`, `min_cols`, `max_rows`, `max_cols`, `argmin_rows`, `argmin_cols`, `argmax_rows`, `argmax_cols`, `var_rows`, `var_cols`, `std_rows`, `std_cols` |
| Scalars | `A += k`, `A -= k` |

**Products** (0.0.7), in `yatrices/products.hpp`, explained in [docs/notions_0.0.7.md](docs/notions_0.0.7.md):

| Function | Computes |
|---|---|
| `matvec(A, x)`, `A * x` | $A\mathbf{x}$ |
| `matvec_transposed(A, x)` | $A^\top\mathbf{x}$ without building $A^\top$ |
| `gemv(alpha, A, x, beta, y)` | $\mathbf{y} \leftarrow \alpha A\mathbf{x} + \beta\mathbf{y}$, in place |
| `matmul(A, B)`, `A * B` | $AB$, cache-blocked |
| `matmul_naive(A, B)` | $AB$ with the textbook loop, for comparison |
| `outer(u, v)` | $\mathbf{u}\mathbf{v}^\top$ |
| `gram(A)` | $A^\top A$, one triangle computed |
| `matrix_power(A, k)` | $A^k$ by repeated squaring |

**New in 0.0.8**

| Header | What's there |
|---|---|
| `yatrices/mask.hpp` | `Mask`, one true/false answer per element, with `any`, `all`, `count`, `indices`, `set`, `flip`, `&`, `\|`, `^`, `~` |
| `yatrices/vec_tools.hpp` | order: `sort`, `sorted`, `argsort`, `unique`, `median`, `percentile`; running: `cumsum`, `cumprod`, `diff`; compare (gives a `Mask`): `less`, `less_equal`, `greater`, `greater_equal`, `equal`, `not_equal`, `isnan`, `isfinite`; pick: `where`, `select`, `assign_where`, `take`, `put`, `find`, `contains`, `count`; maths: `divide`, `maximum`, `minimum`, `floor_divide`, `mod`, `sin`, `cos`, `tan`, `tanh`, `floor`, `ceil`, `round`, `relu` |
| `yatrices/matrix_tools.hpp` | `hstack`, `vstack`, `hsplit`, `vsplit`; the element-wise maths, comparisons, `where`, `select` and `assign_where` of `Vec`, for matrices; `A + k`, `k - A`, `k / A`; `softmax_rows`, `log_softmax_rows`, `normalise_rows`, `normalise_cols`; `norm_fro`, `norm1`, `norm_inf`, `row_norms`, `col_norms` |
| `yatrices/io.hpp` | `save_csv`, `load_vec_csv`, `load_matrix_csv` |
| `yatrices/version.hpp` | `version()` and the `YATRICES_VERSION` macros |
| `yatrices/vector.hpp` | `insert`, `erase`, `v *= w`, `v /= w` |

`insert`, `erase`, `append_row` and the like can move the data, which leaves older views and pointers dangling, as with `std::vector`.

### Debug mode

`cmake -S . -B build -DYATRICES_DEBUG=ON` makes `v[i]`, `A(i, j)`, `row_data` and the row operations check their indices and throw `IndexError`. It is off by default, and release builds pay nothing.

### Errors

They are declared in `yatrices/errors.hpp`. Each one derives from the standard exception it refines, so catching `std::invalid_argument` still works:

| Error | Derives from | Thrown when |
|---|---|---|
| `IndexError` | `std::out_of_range` | `at(i)` past the end |
| `SizeMismatchError` | `std::invalid_argument` | two sizes that should match don't |
| `EmptyVectorError` | `std::invalid_argument` | `mean`, `min`, `max` of an empty vector |
| `WrongSizeError` | `std::invalid_argument` | `cross` on vectors that aren't of size 3 |
| `ZeroVectorError` | `std::invalid_argument` | `angle` or `project` with a vector of zeros |
| `AllocationSizeError` | `std::length_error` | a size whose byte count can't even be represented |
| `OutOfMemoryError` | `std::bad_alloc` | the computer ran out of memory |
| `ShapeMismatchError` | `std::invalid_argument` | two matrix shapes that should match don't |
| `NotSquareError` | `std::invalid_argument` | a square matrix was needed (`trace`, ...) |
| `RaggedRowsError` | `std::invalid_argument` | a nested list whose rows have different lengths |
| `EmptyMatrixError` | `std::invalid_argument` | a reduction on an empty matrix |
| `InvalidArgumentError` | `std::invalid_argument` | a value the operation cannot use (a step of 0, a percentile above 100) |
| `FileError` | `std::runtime_error` | a CSV file that can't be opened, read or written |

## Layout

```
cpp/
├── include/yatrices/   public headers (yatrices.hpp includes all of them)
├── src/                implementation, one .cpp per header
├── tests/              C++ tests, run with ctest
├── docs/               explanations of each update's concepts
└── examples/           small programs that use the library
```

The examples are the best place to start: [`examples/vector_ops.cpp`](examples/vector_ops.cpp) goes through everything a `Vec` can do, [`examples/matrix_ops.cpp`](examples/matrix_ops.cpp) does the same for `Matrix`, [`examples/features_tour.cpp`](examples/features_tour.cpp) shows what 0.0.8 added, [`examples/float_sum.cpp`](examples/float_sum.cpp) shows why adding up floats goes wrong, and [`examples/matmul_bench.cpp`](examples/matmul_bench.cpp) shows what a cache-friendly loop order is worth.
