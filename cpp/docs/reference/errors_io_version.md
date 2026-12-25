# Errors, CSV files, version, debug mode

Headers: `yatrices/errors.hpp`, `yatrices/io.hpp`, `yatrices/version.hpp`. [Back to the index](../../README.md)

## Errors

Each error derives from a standard one, so both kinds of `catch` work. `what()` says which function failed, with which sizes, and usually how to fix it.

| Error | Derives from | Thrown when | Extra information |
|---|---|---|---|
| `IndexError` | `std::out_of_range` | an index is past the end | `index()`, `size()` |
| `SizeMismatchError` | `std::invalid_argument` | two vector sizes should match | `left()`, `right()` |
| `ShapeMismatchError` | `std::invalid_argument` | two matrix shapes do not fit | `left_rows()`, `left_cols()`, `right_rows()`, `right_cols()` |
| `WrongSizeError` | `std::invalid_argument` | one precise size was needed (`cross`, `set_row`, a sample variance) | |
| `NotSquareError` | `std::invalid_argument` | a square matrix was needed | |
| `RaggedRowsError` | `std::invalid_argument` | rows of different lengths in `Matrixd{{...}}` | |
| `EmptyVectorError` | `std::invalid_argument` | `mean`, `min`, `median`, `pop_back`, ... of an empty vector | |
| `EmptyMatrixError` | `std::invalid_argument` | the same for a matrix | |
| `ZeroVectorError` | `std::invalid_argument` | a vector of zeros has no direction (`angle`, `project`, `normalise`) | |
| `InvalidArgumentError` | `std::invalid_argument` | a value that makes no sense: a step of 0, `low > high`, a slice past the end | |
| `FileError` | `std::runtime_error` | a CSV file that cannot be opened, read or written | |
| `AllocationSizeError` | `std::length_error` | a size no computer could address, often a negative number turned into `std::size_t` | |
| `OutOfMemoryError` | `std::bad_alloc` | there is not enough memory | |

There is no common base class in C++ other than `std::exception`. (Python has one, `YatricesError`.)

```cpp
try {
    Vecd bad = Vecd{1, 2} + Vecd{1, 2, 3};
} catch (const SizeMismatchError& e) {
    std::cout << e.left() << " against " << e.right() << "\n";     // 2 against 3
}
```

## CSV files

| Call | Effect |
|---|---|
| `save_csv(v, path)` | write a vector, one number per line |
| `save_csv(A, path)` | write a matrix, one row per line, commas between the numbers |
| `load_vec_csv<T>(path)` | read a vector |
| `load_matrix_csv<T>(path)` | read a matrix |

Numbers are written with 17 significant digits for `double` and 9 for `float`, enough to read back **exactly** the same number. `save_csv` replaces the file if it exists.

When loading, blank lines are skipped. A header line, an empty cell between two commas, any other text, or rows of different lengths throw `FileError`, with the line number in the message. An empty file gives an empty vector or a 0 x 0 matrix.

```cpp
Matrixd A{{0.1, 2}, {3, 4}};
save_csv(A, "a.csv");
std::cout << (load_matrix_csv<double>("a.csv") == A) << "\n";     // 1
```

## Version

| Name | In 0.0.8 |
|---|---|
| `version()` | the text `"0.0.8"` |
| `version_major`, `version_minor`, `version_patch` | 0, 0, 8 (constants) |
| `YATRICES_VERSION` | 8, a macro usable in `#if`: major x 10000 + minor x 100 + patch |
| `YATRICES_VERSION_MAJOR`, `YATRICES_VERSION_MINOR`, `YATRICES_VERSION_PATCH` | the three numbers as macros |

```cpp
std::cout << version() << " " << YATRICES_VERSION << "\n";     // 0.0.8 8
```

## Debug mode

```bash
cmake -S . -B build -DYATRICES_DEBUG=ON
```

makes these check their indices and throw `IndexError`: `v[i]`, `VecView`'s `[i]`, `A(i, j)`, `row_data(i)`, `swap_rows`, `scale_row` and `add_row_multiple`. In a normal build the checks do not exist, so they cost nothing; an index past the end is then undefined behaviour, which means a wrong number or a crash. Turn debug mode on when a program gives strange results.

Without CMake, define `YATRICES_DEBUG` for your files **and** the engine's: the two must agree.
