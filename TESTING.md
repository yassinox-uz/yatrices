# Testing Yatrices

Every result gets checked against NumPy. If the two disagree, assume Yatrices is the one that's wrong until you've proved otherwise.

## Python tests (pytest)

```bash
python -m pip install ".[test]"   # rebuild after every C++ change
python -m pytest                  # runs everything in python/tests/
python -m pytest -k dot -v        # only the tests with "dot" in their name
```

On Windows with MSYS2 installed, check that `python` is the interpreter you mean (`where python`), or write its full path, for example `& "C:\Users\you\AppData\Local\Python\bin\python.exe" -m pytest`.

Expected result: `124 passed`.

The tests live in these files:

| File | What it checks |
|---|---|
| `python/tests/test_smoke.py` | the package imports at all |
| `python/tests/test_vec.py` | every part of `Vec` and `Vecf`: construction, indexing, arithmetic, products, norms, geometry, float comparisons and every error |
| `python/tests/test_matrix.py` | every part of `Matrix` and `Matrixf`: construction, indexing, arithmetic, transpose, diagonals, row operations, reductions, broadcasting and every error |
| `python/tests/test_vec_capabilities.py` | growth, slicing, views, the buffer protocol and the element-wise functions |
| `python/tests/test_products.py` | `matvec`, `gemv`, `matmul`, `outer`, `gram`, `matrix_power`, the factories and matrix `==`, against NumPy |
| `python/tests/test_features.py` | masks, sorting, matrix slicing and stacking, element-wise maths, `pickle`, NumPy interop, CSV files, changed copies (`inserted`, `erased_row`, ...), and the absence of in-place resizing |

Most tests run twice, once for the double type and once for the float one, thanks to the `V` fixture at the top of `test_vec.py` and the `M` and `MV` fixtures at the top of `test_matrix.py`.

## C++ tests (ctest)

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

`cpp/tests/test_main.cpp` holds the engine's own checks (791 of them in 0.0.8). The Python tests are a second safety net, since every Python call runs the C++ code underneath.

## Writing a test

1. Compute the result with Yatrices.
2. Compute the same thing with NumPy.
3. Compare them with a tolerance, never with `==` on floats.

```python
def test_norm2(V):
    v = [3.0, 4.0]
    assert V(v).norm2() == pytest.approx(np.linalg.norm(v))
```

### Continuous integration

Every push to `main`, `release/**` or `ci/**`, every tag `v*` and every pull request runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml) on GitHub Actions:

| Job | What it checks |
|---|---|
| `C++ gcc/clang <method>` | the engine tests and the examples, for each of the five speed methods with g++ and clang++, with `-Werror` |
| `C++ sanitizers` | the engine tests under AddressSanitizer and UBSan, with THREADS |
| `C++ debug bounds checks` | the engine tests with `YATRICES_DEBUG=ON` |
| `C++ Windows (MSYS2 UCRT64)` | the engine tests with the same toolchain as a Windows MSYS2 setup |
| `Python 3.10 / 3.13` | `pip install ".[test]"` then `pytest` |

The badge at the top of the README shows the result for `main`. A run can also be started by hand from the Actions tab (`workflow_dispatch`).

### Windows notes

- If the tests stop at once with exit code `0xc0000139`, Windows loaded a different `libstdc++-6.dll` from the one the program was built with (Git Bash puts `/mingw64/bin` before `C:\msys64\ucrt64\bin`). Put the compiler's `bin` folder first in `PATH`, then run the tests again.
- Some antivirus programs delete a freshly linked `engine_tests.exe` built with `-DYATRICES_SPEED=THREADS`. If the file vanishes right after linking, add the build folder to the antivirus exclusions.

### Checking every speed method

```bash
for m in SCALAR UNROLL ACCUMULATORS OMP_SIMD THREADS; do
  cmake -S . -B build/sp_$m -DYATRICES_BUILD_PYTHON=OFF -DYATRICES_SPEED=$m -DCMAKE_CXX_FLAGS="-Werror"
  cmake --build build/sp_$m && ./build/sp_$m/cpp/tests/engine_tests
done
```

Test the failures as well: mismatched sizes must raise `yt.SizeMismatchError`, and a bad index must raise `yt.IndexError`.
