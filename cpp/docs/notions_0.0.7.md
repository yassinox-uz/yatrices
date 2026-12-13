# Notions and concepts in the 0.0.7 update

This page explains everything the next update (0.0.7, currently `[Unreleased]` in the [changelog](../../CHANGELOG.md)) changed in `Vec` and `Matrix`, and every C++ or numerical idea it relies on. Each section starts with a small example, then gives the rule, then shows where it lives in the code.

| Part | What it covers |
|---|---|
| [1. Errors fixed](#1-errors-fixed) | the 6 bugs found and how each was fixed |
| [2. Optimisations in `Vec` and `Matrix`](#2-optimisations-in-vec-and-matrix) | faster reductions, cheaper growth, fewer copies |
| [3. New concept: products](#3-new-concept-products) | `matvec`, `gemv`, `matmul`, `outer`, `gram`, `matrix_power` |
| [4. New handling: factories and equality](#4-new-handling-factories-and-equality) | `identity`, `diag`, `random`, `==` for matrices |
| [5. C++ notions glossary](#5-c-notions-glossary) | every language feature used, one paragraph each |
| [6. How it was checked](#6-how-it-was-checked) | tests, speed methods, sanitiser, benchmark |
| [7. What comes next](#7-what-comes-next) | pointer to the roadmap |

---

## 1. Errors fixed

### 1.1 The build did not configure

```
CMake Error at cpp/CMakeLists.txt:36 (add_subdirectory):
  add_subdirectory given source "examples" which is not an existing directory.
```

In 0.0.6 the examples were moved into `cpp/include/examples/`, but `cpp/CMakeLists.txt` still looked for `cpp/examples/`. A fresh `cmake -S . -B build` failed before compiling anything.

**Fix:** the folder is back at `cpp/examples/`.

**Rule:** `include/` holds only public headers, the files a user of the library `#includes`s. Programs belong elsewhere. Anything under `include/` may end up installed next to the headers.

### 1.2 `min()` and `max()` disagreed with `argmin()` and `argmax()` on NaN

```cpp
Vecd v{1, NAN, -3};
v.argmin();   // 1, the position of the NaN (argmin stops at the first NaN)
v.min();      // was -3, so v[v.argmin()] != v.min()
```

`std::min_element` compares with `<`, and every comparison with NaN is `false`. So the answer depended on *where* the NaN was: first position gave NaN, any other position ignored it.

**Fix:** `min` and `max` now return NaN as soon as one element is NaN, for `Vec` and for `Matrix`. That matches `argmin`/`argmax` and NumPy's `np.min`.

**Rule:** NaN is the only value that is not equal to itself, so `p != p` is a portable NaN test that also works inside vectorised code. The new combine step is

```cpp
(p != p || p <= q) ? p : q     // min: keep p if it is NaN or not larger
```

If `q` is NaN, `p <= q` is false and `q` (the NaN) wins. If `p` is NaN, it stays. Either way NaN spreads.

### 1.3 `arange` could hit undefined behaviour

```cpp
Vecd::arange(0, 1e300, 1);   // asks for 10^300 elements
```

The number of steps is computed as a `double` and then converted to `std::size_t`. Converting a floating-point value that does not fit into an integer type is **undefined behaviour** in C++: the program may produce any number, then allocate a nonsense size.

**Fix:** the count is compared with the largest allocatable count first, and `AllocationSizeError` is thrown when it is too big.

### 1.4 `Vec::random` accepted bounds whose distance overflows

```cpp
Vecd::random(3, 1, -DBL_MAX, DBL_MAX);   // high - low is +infinity
```

Both bounds are finite, but `std::uniform_real_distribution` computes `high - low`, which overflows to infinity and gives infinities or NaN.

**Fix:** `high - low` must be finite too, otherwise `InvalidArgumentError`.

### 1.5 The range constructor could leak memory

```cpp
template <std::input_iterator It, std::sentinel_for<It> S>
Vec(It first, S last) {        // 0.0.6
    reserve(...);              // allocates
    for (...) push_back(*first);   // if *first throws here ...
}                              // ... ~Vec() is NOT called: the buffer leaks
```

A destructor only runs for an object whose constructor *finished*. If the constructor body throws, the members are destroyed, but a raw pointer member has no destructor, so the buffer is lost.

**Fix:** the constructor now delegates to `Vec()` first:

```cpp
Vec(It first, S last) : Vec() { ... }
```

Once a delegated constructor has finished, the object counts as fully built, so if the body throws afterwards, `~Vec()` runs and frees the buffer. See [delegating constructor](#delegating-constructor).

### 1.6 Repeated `resize` was quadratic

```cpp
Vecd v;
for (std::size_t k = 1; k <= n; ++k) v.resize(k);   // 0.0.6: n reallocations, about n^2/2 copies
```

`push_back` already doubled the capacity, but `resize` and `append` grew to exactly the size asked for.

**Fix:** one private helper, `grown_capacity(needed)`, now decides for all three: at least double the current capacity, and never fewer than 8 slots. See [amortised cost](#amortised-cost).

### 1.7 Not a code bug, but worth knowing: `0xc0000139` on Windows

If `engine_tests.exe` stops at once with exit code `0xc0000139` ("entry point not found"), Windows has loaded a different `libstdc++-6.dll` from the one the program was linked against. Git Bash puts `/mingw64/bin` early in `PATH`, but the compiler is the UCRT64 one. Put `C:\msys64\ucrt64\bin` first in `PATH` before running the tests (or link with `-static`). Some antivirus programs also delete freshly linked test binaries that start many threads; if the THREADS build's `engine_tests.exe` disappears right after linking, that is the cause.

---

## 2. Optimisations in `Vec` and `Matrix`

### 2.1 Vectorised `min` and `max`

**Before:** `std::min_element`, one element at a time, with a branch per element.
**After:** `detail::min_kernel` and `detail::max_kernel` in [`internal.hpp`](../src/internal.hpp), built on the same `reduce_index` as `sum`.

Tiny example with the ACCUMULATORS speed method and 4 lanes:

```
data:      5  9  2  7 | 8  1  6  3
lane 0..3: 5  9  2  7          (start: every lane holds data[0] = 5, then combine)
next 4:    5  1  2  3          lane-by-lane min with 8 1 6 3
tree:      min(5,2)=2, min(1,3)=1  ->  min(2,1) = 1
```

Each lane is independent, so the processor can work on several at once (and the compiler can use SIMD). The combine `(p != p || p <= q) ? p : q` is a *select*, not a jump, so it has no branch to mispredict. With the THREADS method, each thread reduces its own part and the partial results are combined at the end.

**Rule:** a reduction can be split into lanes or threads only when the combine step is *associative*: `min(min(a, b), c) == min(a, min(b, c))`. `min`, `max`, `+` (up to rounding) and `*` are; "first element that ..." is not, which is why `argmin` stays a plain loop.

### 2.2 One growth policy

```cpp
std::size_t Vec<T>::grown_capacity(std::size_t needed) const noexcept {
    return std::max({needed, 2 * capacity_, std::size_t{8}});
}
```

`push_back`, `resize` and `append` all call it. `reserve(n)` stays exact on purpose: when you say how much you need, you get exactly that.

### 2.3 The range constructor writes in place

For a forward range (a `std::vector`, a `std::list`, `std::views::iota`, ...) the size is known before copying, so the buffer is allocated once and filled directly:

```cpp
reserve(n);
for (; first != last; ++first) data_[size_++] = static_cast<T>(*first);
```

No per-element capacity check, and `capacity() == size()` afterwards. A single-pass input range (for example one read from `std::cin`) still uses `push_back`, because it can only be read once.

### 2.4 `+` reuses a temporary on either side

```cpp
Vecd s = a + (b * 2.0);   // b * 2.0 is a temporary
```

0.0.6 reused the buffer of a temporary only on the **left** (`(a * 2.0) + b`). Addition of floating-point numbers is commutative (`x + y == y + x` exactly), so the right-hand temporary can be reused too:

```cpp
Vec<T> operator+(const Vec<T>& a, Vec<T>&& b) { b += a; return std::move(b); }
Vec<T> operator+(Vec<T>&& a, Vec<T>&& b)      { a += b; return std::move(a); }
```

The second overload is needed: with two temporaries, both `(Vec&&, const Vec&)` and `(const Vec&, Vec&&)` would match equally well, and the call would be **ambiguous**. A third, more specific overload breaks the tie. The same three overloads exist for `Matrix`.

`-` gets no right-hand version: `a - b` is not `b - a`, and rewriting it as `-(b) + a` would need two passes over memory, which costs more than the allocation it saves.

### 2.5 What was looked at and deliberately left alone

| Idea | Why not |
|---|---|
| `v / k` as `v * (1 / k)` | faster, but rounds differently from NumPy's `v / k`; results would stop matching the tests bit for bit |
| Skipping `a_ik == 0` in `matmul` | `0 * NaN` is NaN, so skipping would hide NaN and infinities in `B` |
| Unrolled `allclose` | it stops at the first difference, so it is usually short already |

---

## 3. New concept: products

These are roadmap items 1 and 2. They live in the new files [`products.hpp`](../include/yatrices/products.hpp) and [`products.cpp`](../src/products.cpp), and `yatrices.hpp` includes them.

### 3.1 Matrix-vector product, `matvec(A, x)` or `A * x`

```
A = [1 2 3]      x = [ 1]      A x = [1*1 + 2*0 + 3*(-1)] = [-2]
    [4 5 6]          [ 0]            [4*1 + 5*0 + 6*(-1)]   [-2]
                     [-1]
```

**Rule:** entry $i$ of $A\mathbf{x}$ is the dot product of row $i$ of $A$ with $\mathbf{x}$:

$$y_i = \sum_{k=0}^{n-1} A_{ik}\, x_k$$

where $A$ is $m \times n$, $\mathbf{x}$ has $n$ entries and $\mathbf{y}$ has $m$ entries.

**Code:** every row is contiguous in memory (row-major storage), so each $y_i$ is one call to the existing `dot_kernel`. Rows are shared out between threads with `for_each_block`.

### 3.2 Transposed product, `matvec_transposed(A, x)`

$A^\top\mathbf{x}$ would normally need the transpose, which costs a full copy. Instead, read the formula the other way round:

$$A^\top \mathbf{x} = \sum_{i=0}^{m-1} x_i \,(\text{row } i \text{ of } A)$$

So $A^\top\mathbf{x}$ is a weighted sum of the rows: one `axpy` per row, still reading memory in order. With threads, each thread owns a range of *columns* of the result, so no two threads ever write the same number.

### 3.3 The BLAS interface, `gemv(alpha, A, x, beta, y)`

$$\mathbf{y} \leftarrow \alpha A\mathbf{x} + \beta\mathbf{y}$$

This is the shape every linear-algebra library uses (BLAS "general matrix-vector"). It writes into an existing `y`, so a loop that calls it many times allocates nothing.

Two careful details:

- **`beta == 0` means "ignore `y`"**, not "multiply `y` by 0". `0 * NaN` is NaN, so a freshly allocated, uninitialised or NaN-filled `y` would otherwise poison the result.
- **Aliasing:** `gemv(1, A, x, 1, x)` reads `x` while writing it. The function notices `&x == &y` and works from a private copy of `x`.

### 3.4 Matrix-matrix product, `matmul(A, B)` or `A * B`

```
[1 2 3]   [ 7  8]   [1*7 + 2*9 + 3*11   1*8 + 2*10 + 3*12]   [ 58  64]
[4 5 6] x [ 9 10] = [4*7 + 5*9 + 6*11   4*8 + 5*10 + 6*12] = [139 154]
          [11 12]
```

$$C_{ij} = \sum_{k=0}^{n-1} A_{ik} B_{kj}$$

with $A$ of shape $m \times n$, $B$ of shape $n \times p$, $C$ of shape $m \times p$. It costs $2mnp$ floating-point operations whatever the loop order. What changes with the loop order is **how memory is read**.

#### Why the textbook loop is slow

```cpp
for i: for j: for k:  s += A(i, k) * B(k, j);     // matmul_naive
```

`B(k, j)` with `k` moving means jumping down a column: each step skips a whole row (`p * 8` bytes for doubles). The processor loads memory in **cache lines** of 64 bytes (8 doubles); here only 1 of the 8 is used before the line is thrown away.

#### Step 1: reorder to i-k-j

```cpp
for i: for k:
    a = A(i, k);
    for j:  C(i, j) += a * B(k, j);    // walks along row k of B and row i of C
```

Same sum, different order. The inner loop now reads a row of `B` and a row of `C`, both contiguous, so every byte of every cache line is used and the compiler can vectorise it (it is just an `axpy`).

#### Step 2: blocking (tiling)

Even in i-k-j order, if `B` is larger than the cache, every row `i` reloads all of `B` from main memory. So the loops over `k` and `j` are cut into blocks:

```
for jj in steps of kColTile (256 columns):
  for kk in steps of kTile (32 rows of B):
    for every row i of this thread:          <- the same 32 x 256 panel of B is reused here
      for k in kk .. kk+32:
        C(i, jj..jj+256) += A(i, k) * B(k, jj..jj+256)
```

A $32 \times 256$ panel of doubles is 64 KiB, small enough to stay in the level-2 cache while every row `i` uses it. Both sizes can be changed at compile time with `YATRICES_TILE` and `YATRICES_COL_TILE`.

#### Measured (g++ 16, `-O3`, one thread, ACCUMULATORS, square matrices)

| n | naive i-j-k | blocked i-k-j | speed-up |
|---|---|---|---|
| 256 | 1.15 GFLOP/s | 8.38 GFLOP/s | 7× |
| 512 | 0.36 GFLOP/s | 8.65 GFLOP/s | 24× |
| 1024 | 0.29 GFLOP/s | 7.96 GFLOP/s | 27× |

The naive loop gets *slower* per operation as `n` grows, because `B` stops fitting in the cache. The blocked one stays flat. Run it yourself with `example_matmul_bench 1024`.

#### Threads

With the THREADS method, `for_each_block` gives each thread a range of rows of `C`. Each thread writes only its own rows, so no locks are needed. The inner `axpy_serial` deliberately never starts threads of its own: starting threads inside threads (or once per row) would cost far more than the work.

The "is it worth threading?" test multiplies $m \cdot n \cdot p$, which can overflow `size_t` for big shapes. `saturating_work` returns `SIZE_MAX` instead of wrapping round to a small number, because the answer only needs to say "big".

#### `matmul_naive` is kept

It is the reference the tests compare against, and the baseline of the benchmark. Keeping the obvious version next to the fast one is how you prove the fast one is right.

### 3.5 Outer product, `outer(u, v)`

```
u = [1]   v = [3 4 5]   u v^T = [3 4  5]
    [2]                         [6 8 10]
```

$M_{ij} = u_i v_j$. Each row is `v` scaled by one number: one contiguous pass per row.

### 3.6 Gram matrix, `gram(A)` $= A^\top A$

**Rule:** $(A^\top A)^\top = A^\top A$, so the result is symmetric and $G_{kj} = G_{jk}$. Only the upper triangle ($j \ge k$) is computed, then copied to the lower one: about half the work of `matmul(A.transposed(), A)`, and no transpose is built.

It is built as a sum of outer products of the rows, $G = \sum_i \mathbf{a}_i \mathbf{a}_i^\top$, which again reads memory row by row. $A^\top A$ is the left-hand side of the normal equations of least squares (roadmap item 8) and, divided by $m-1$ after `centre_columns`, the covariance matrix used in PCA.

### 3.7 Matrix powers, `matrix_power(A, k)`

```
F = [1 1]      F^10 = [89 55]      (Fibonacci numbers appear: F^n = [F(n+1) F(n); F(n) F(n-1)])
    [1 0]             [55 34]
```

Multiplying `A` by itself `k - 1` times costs `k - 1` products. **Binary exponentiation** reads `k` in base 2 instead: $13 = 8 + 4 + 1$, so $A^{13} = A^8 A^4 A^1$, and $A^2, A^4, A^8$ come from squaring repeatedly. That is at most $2\log_2 k$ products: 7 instead of 12 for $k = 13$, about 40 instead of 999 for $k = 1000$. `matrix_power(A, 0)` is the identity, and a non-square `A` throws `NotSquareError`.

### 3.8 Shape errors

| Call | Rule | Error |
|---|---|---|
| `matvec(A, x)` | `x.size() == A.cols()` | `ShapeMismatchError` |
| `matvec_transposed(A, x)` | `x.size() == A.rows()` | `ShapeMismatchError` |
| `gemv(..., A, x, ..., y)` | as `matvec`, and `y.size() == A.rows()` | `ShapeMismatchError`, `SizeMismatchError` |
| `matmul(A, B)` | `A.cols() == B.rows()` | `ShapeMismatchError` |
| `matrix_power(A, k)` | `A` square | `NotSquareError` |

Empty shapes are valid everywhere: a $3 \times 0$ times a $0 \times 2$ is a $3 \times 2$ matrix of zeros, just like in NumPy.

---

## 4. New handling: factories and equality

| Factory | Result |
|---|---|
| `Matrix::zeros(m, n)`, `ones(m, n)`, `full(m, n, v)` | constant matrices |
| `Matrix::identity(n)` | ones on the diagonal: `I * A == A` |
| `Matrix::diag(d)` | `d` on the diagonal, zeros elsewhere |
| `Matrix::random(m, n, seed, low, high)` | uniform in `[low, high)` |

`Matrix::random(m, n, s).flatten() == Vec::random(m * n, s)`: same generator, same draws, row after row. So a random matrix and a random vector built from the same seed are always consistent with each other.

`A == B` (and therefore `A != B`, which C++20 writes for you from `==`) is true when the shapes match and every element is exactly equal. A $2 \times 3$ and a $3 \times 2$ matrix of zeros are **not** equal. To compare computed results, use `allclose`.

All of this is available in Python: `A @ B`, `A @ x`, `yt.matmul`, `yt.matvec`, `yt.gemv`, `yt.outer`, `yt.gram`, `yt.matrix_power`, `Matrix.identity`, `Matrix.random`, `==`, and the rest.

---

## 5. C++ notions glossary

#### Delegating constructor
`Vec(It first, S last) : Vec() { ... }` first runs another constructor of the same class. When it returns, the object exists, so any exception thrown later in the body triggers the destructor. Used here for exception safety.

#### Rvalue reference overloads
`Vec&&` binds only to temporaries (or to values passed through `std::move`). An overload taking `Vec&&` may steal the buffer, because nobody else can see that object any more. `return std::move(b);` is needed because a named parameter is itself an lvalue.

#### Overload ambiguity
When two overloads match a call equally well, the compiler refuses the call instead of guessing. Adding a more specific overload (`(Vec&&, Vec&&)`) resolves it.

#### Undefined behaviour (UB)
Code whose result the C++ standard does not define at all: out-of-range float-to-integer conversion, signed integer overflow, reading freed memory. The compiler may assume UB never happens, so it can break code far away from the faulty line. The fix is always to check *before* the operation.

#### `p != p`
True only for NaN (IEEE 754). Works in vectorised code where `std::isnan` might not.

#### `YATRICES_RESTRICT` (`__restrict`)
A promise that two pointers never point to overlapping memory, so the compiler may load and store in any order and vectorise. Breaking the promise is UB, which is why `gemv` copies `x` when it is the same vector as `y`.

#### Cache line, locality, blocking
Memory reaches the processor in 64-byte lines. **Spatial locality**: use all of a line once it is loaded (walk rows, not columns). **Temporal locality**: reuse data while it is still in cache (blocking).

#### Amortised cost
Doubling the capacity means a vector grown to $n$ elements copied at most $n + n/2 + n/4 + \dots < 2n$ elements in total: $O(1)$ per append *on average*, even though a single append sometimes copies everything.

#### Associative reduction
A reduction can be cut into lanes or threads only if the combine step does not care about grouping. Floating-point `+` is associative only up to rounding, which is why sums can differ in the last digits between speed methods, and why the tests use tolerances.

#### Saturating arithmetic
Stopping at the maximum value instead of wrapping round to 0. Unsigned overflow in C++ wraps (it is defined, but almost never what you want for a size).

#### Explicit template instantiation
`template Vec<T> matvec<T>(const Matrix<T>&, const Vec<T>&);` in the `.cpp` file builds the `float` and `double` versions once, inside the library. The header only declares the template, so users compile faster and the implementation stays private.

#### `[[nodiscard]]`
The compiler warns if the result is thrown away: `matmul(A, B);` on its own line is almost certainly a mistake.

#### Defaulted comparison rewriting (C++20)
Declaring `operator==` is enough: C++20 rewrites `a != b` as `!(a == b)`.

---

## 6. How it was checked

| Check | Result |
|---|---|
| C++ engine tests (`ctest`) | 518 checks, 0 failed (406 before) |
| Each speed method: SCALAR, UNROLL, ACCUMULATORS, OMP_SIMD, THREADS, with `-Wall -Wextra -Wshadow -Wconversion -Werror` | all pass |
| THREADS with `YATRICES_THREAD_MIN=64`, `YATRICES_TILE=5`, `YATRICES_COL_TILE=7` (forces threads and ragged tiles everywhere) | all pass |
| Undefined-behaviour sanitiser (`-fsanitize=undefined`) | all pass |
| Python tests (`pytest`) against NumPy | 92 passed (76 before) |
| C API (`YATRICES_BUILD_CAPI=ON`) | builds |

The new tests compare `matmul` with `matmul_naive` and with NumPy on sizes that are *not* multiples of the tiles (37 × 70 times 70 × 301), because that is where blocked loops usually go wrong: the last, partial tile.

---

## 7. What comes next

The algorithm roadmap and a new list of engine improvements (a thread pool, packed micro-kernels, views onto sub-matrices and more) are in [ROADMAP.md](../../ROADMAP.md).
