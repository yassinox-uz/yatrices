# Roadmap

The next algorithms and engine improvements planned for Yatrices. There are no dates.

**Next, for 0.0.9:** item 3, triangular solves.

## Algorithms

The order matters: each algorithm builds on earlier ones (see **Needs**). Each will come with C++ code, Python bindings, tests against NumPy and, eventually, a short tutorial in [`cpp/docs/`](cpp/docs/). Stub files are in [`after/cpp/`](after/cpp/).

| # | Algorithm | What it does | Needs | Difficulty |
|---|---|---|---|---|
| 3 | Triangular solves | solves $L\mathbf{x} = \mathbf{b}$ and $U\mathbf{x} = \mathbf{b}$ by forward and back substitution | 1 | ★★☆☆☆ |
| 4 | LU decomposition with partial pivoting | writes $PA = LU$, the workhorse behind solving $A\mathbf{x} = \mathbf{b}$ | 3 | ★★★☆☆ |
| 5 | Determinant and inverse | both come almost for free once LU exists | 4 | ★★☆☆☆ |
| 6 | Cholesky decomposition | writes $A = LL^\top$ for symmetric positive definite matrices, about twice as fast as LU | 3 | ★★★☆☆ |
| 7 | QR decomposition (Gram-Schmidt, then Householder) | writes $A = QR$, with $Q$ orthogonal and $R$ upper triangular | 2, 3 | ★★★★☆ |
| 8 | Least squares and linear regression | finds the best-fitting $\mathbf{x}$ when $A\mathbf{x} = \mathbf{b}$ has no exact solution: first with the normal equation, then with QR | 6, 7 | ★★★☆☆ |
| 9 | Power iteration | finds the largest eigenvalue of a matrix and its eigenvector | 1 | ★★★☆☆ |
| 10 | Singular value decomposition (SVD) | writes $A = U\Sigma V^\top$, the basis of PCA, image compression and much more | 7, 9 | ★★★★★ |

- **3** completes the foundations, alongside the matrix products.
- **4 to 6** solve linear systems, which turn up all over machine learning.
- **7 and 8** lead to the first real application: linear regression.
- **9 and 10** cover eigenvalues and the SVD, where PCA comes from.

## Engine improvements

Speed and handling for `Vec`, `Matrix` and the kernels. Each item is independent of the others.

| # | Improvement | Why | Difficulty |
|---|---|---|---|
| E2 | `MatrixView`: a pointer, a shape and a row stride | sub-matrices (`A.block(i, j, h, w)`) without copying, needed by blocked LU, QR and Cholesky | ★★★☆☆ |
| E3 | Packed micro-kernel for `matmul` | copies panels of `A` and `B` into contiguous buffers and computes a 4 x 8 block of `C` in registers, as OpenBLAS and BLIS do; expected to be 3 to 5 times faster than cache blocking alone | ★★★★★ |
| E5 | Pairwise or Kahan summation as an option | smaller rounding error in `sum`, `dot` and `mean` on long vectors (see `cpp/examples/float_sum.cpp`) | ★★☆☆☆ |
| E7 | Safe in-place growth in Python | `push_back`, `insert` and `erase` for `Vec`, `append_row` and the like for `Matrix`, refused while a NumPy array or a view is borrowing the memory (needs an export counter). Until then, use `inserted`, `appended` and `erased` | ★★★☆☆ |
| E8 | Expression templates | `a + b * 2.0 - c` evaluated in one pass with no temporaries, by building the expression as a type and computing it on assignment | ★★★★☆ |
| E9 | Fixed-size `Matrix<T, M, N>` | 2 x 2, 3 x 3 and 4 x 4 matrices on the stack, unrolled at compile time, for geometry and graphics | ★★★☆☆ |
| E10 | Faster 0.0.8 tools | comparisons, `sin`, `floor`, `maximum` and the others are plain loops; running them through the kernels would let them use SIMD and threads (`v < 0.5` is about 2 times slower than NumPy) | ★★☆☆☆ |
| E11 | A thread pool that survives `fork()` | on Linux, with THREADS, a forked process hangs at its first threaded call | ★★★☆☆ |

## Done

| # | What | Version |
|---|---|---|
| 1 | Matrix-vector product (`matvec`, `matvec_transposed`, `gemv`) | 0.0.7 |
| 2 | Matrix-matrix product (`matmul_naive`, `matmul`), plus `outer`, `gram`, `matrix_power` | 0.0.7 |
| E1 | Thread pool, started once | 0.0.8 |
| E4 | Debug bounds checks (`YATRICES_DEBUG`) | 0.0.8 |
| E6 | Element-wise maths for `Matrix` | 0.0.8 |

Items 1 and 2 are summarised in [cpp/docs/reference/products.md](cpp/docs/reference/products.md).

## Later

Iterative solvers, sparse matrices, the full eigenvalue toolbox and more are sketched in the stubs in [`after/`](after/).
