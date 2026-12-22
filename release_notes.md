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
