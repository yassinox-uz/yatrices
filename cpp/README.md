# YatricesEngine (C++ library)

The C++ core of Yatrices: vectors, matrices, masks and matrix products in pure C++20. It knows nothing about Python; the Python package has [its own guide](../python/README.md).

This page covers building, using and configuring the engine. What each function does, and when it throws, is in the reference pages below.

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

## Building

YatricesEngine isn't on [vcpkg](https://vcpkg.io/) yet; I'll publish it there later. For now, build it from source:

Run these from the project folder:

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

The engine needs C++20: GCC 10, Clang 15, Visual Studio 2019 16.10, or newer.

## Reference

| Page | Header | What it covers |
|---|---|---|
| [Vec and VecView](docs/reference/vec.md) | `yatrices/vector.hpp` | the vector type, its views, arithmetic, norms, geometry, softmax |
| [Vector tools](docs/reference/vec_tools.md) | `yatrices/vec_tools.hpp` | sorting, searching, comparing, picking, more element-wise maths |
| [Matrix](docs/reference/matrix.md) | `yatrices/matrix.hpp` | the matrix type, rows, columns, blocks, reductions, broadcasting |
| [Matrix tools](docs/reference/matrix_tools.md) | `yatrices/matrix_tools.hpp` | stacking, element-wise maths, matrix norms, softmax by row |
| [Products](docs/reference/products.md) | `yatrices/products.hpp` | $A\mathbf{x}$, $AB$, `gemv`, outer product, Gram matrix, powers |
| [Mask](docs/reference/mask.md) | `yatrices/mask.hpp` | true/false answers, one per element |
| [Errors, CSV files, version, debug mode](docs/reference/errors_io_version.md) | `errors.hpp`, `io.hpp`, `version.hpp` | everything else |

`#include "yatrices/yatrices.hpp"` brings in every header. Everything lives in the namespace `yatrices`.

## Types

| Name | Is | Element |
|---|---|---|
| `Vecd`, `Vecf` | `Vec<double>`, `Vec<float>` | 8 bytes, 4 bytes |
| `Matrixd`, `Matrixf` | `Matrix<double>`, `Matrix<float>` | 8 bytes, 4 bytes |
| `VecView<T>`, `VecView<const T>` | a window onto numbers owned by a `Vec` or a `Matrix` | same as the owner |
| `Mask` | true/false answers | 1 byte |

`T` can only be `float` or `double`: the `Scalar` concept refuses anything else, so `Vec<int>` does not compile. The two types never mix by themselves; convert with `v.cast<float>()`. There is no `cast` for matrices yet.

## Conventions

- **Indices start at 0**, and a range `(first, last)` includes `first` but not `last`. Indices are `std::size_t`, so there are no negative ones.
- **New object or in place?** Functions that return a `Vec` or a `Matrix` leave their arguments alone. Functions that return `void`, and the `+=` family, change the object. Exceptions to the first half: `centre_columns(A)` changes `A` *and* returns the means, and `apply` changes the object and returns a reference to it.
- **Checked or not?** `v[i]` and `A(i, j)` never check the index in a normal build, because a check inside a loop costs time. `v.at(i)` and `A.at(i, j)` always check. Everything that compares two sizes checks them.
- **NaN** ("not a number", for example $0/0$) spreads through `sum`, `min`, `max` and the norms of `Vec`, as in NumPy. Some matrix norms do not follow that rule yet: see [the warning in Matrix tools](docs/reference/matrix_tools.md#norms).
- **Numbers as arguments** convert by themselves: `v * 2` and `less(v, 3)` work although `2` and `3` are `int`. This is what `non_deduced_t<T>` does in the headers; read it as `T`.

## Five traps

1. **Braces or brackets.** `Vecd{3}` is one element, the number 3. `Vecd(3)` is three zeros.
2. **`Mask(2, 3)` is not a 2 x 3 mask.** It is a 1-D mask of 2 entries, because the 3 is read as `true`. Write `Mask(2, 3, false)`.
3. **`A * B` is the matrix product** in C++. In Python, `A * B` is element by element and `A @ B` is the product. The element-wise product in C++ is `hadamard(A, B)`.
4. **There is no `v * w`** for two vectors in C++: write `v.dot(w)` or `hadamard(v, w)`. `v *= w` does exist, and it works element by element.
5. **Views go stale.** `push_back`, `insert`, `append_row` and friends can move the numbers to new memory. Any `VecView` or pointer made before that call must be made again, exactly as with `std::vector`.

```cpp
std::cout << Vecd{3} << " " << Vecd(3) << "\n";    // [3] [0, 0, 0]
std::cout << Mask(2, 3) << "\n";                   // [True, True]

Matrixd A{{1, 2}, {3, 4}};
std::cout << A * A << "\n";            // [[ 7, 10],
                                       //  [15, 22]]
std::cout << hadamard(A, A) << "\n";   // [[1,  4],
                                       //  [9, 16]]
```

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

## Debug mode

`cmake -S . -B build -DYATRICES_DEBUG=ON` makes `v[i]`, `A(i, j)`, `row_data` and the row operations check their indices and throw `IndexError`. It is off by default, and release builds pay nothing.

## Layout

```
cpp/
├── include/yatrices/   public headers (yatrices.hpp includes all of them)
├── src/                implementation, one .cpp per header
├── tests/              C++ tests, run with ctest
├── docs/               the reference pages and concept notes
└── examples/           small programs that use the library
```

The examples are the best place to start: [`examples/vector_ops.cpp`](examples/vector_ops.cpp) goes through everything a `Vec` can do, [`examples/matrix_ops.cpp`](examples/matrix_ops.cpp) does the same for `Matrix`, [`examples/features_tour.cpp`](examples/features_tour.cpp) shows what 0.0.8 added, [`examples/float_sum.cpp`](examples/float_sum.cpp) shows why adding up floats goes wrong, and [`examples/matmul_bench.cpp`](examples/matmul_bench.cpp) shows what a cache-friendly loop order is worth.

## Further reading

- [docs/notions_0.0.7.md](docs/notions_0.0.7.md): the fixes and optimisations of 0.0.7 and the matrix products, with every C++ notion they use.
- [ROADMAP.md](../ROADMAP.md): what comes next. A short tutorial per algorithm is planned.
