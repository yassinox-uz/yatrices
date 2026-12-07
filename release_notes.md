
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

