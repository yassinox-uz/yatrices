# Roadmap: the next ten algorithms

These are the next ten things I'm planning to build, roughly in order. Each one leans on the ones before it, so the order matters more than the dates (there aren't any dates).

Every algorithm will come with C++ code, Python bindings, tests against NumPy and, eventually, a short tutorial in `docs/`. The stub files in [`after/cpp/`](after/cpp/) already sketch where each one will live.

| # | Algorithm | What it does | Needs | Difficulty |
|---|---|---|---|---|
| 1 | ✅ Matrix-vector product | computes $A\mathbf{x}$ (`matvec`, `matvec_transposed`, `gemv`), done for 0.0.7 | the `Matrix` class | ★☆☆☆☆ |
| 2 | ✅ Matrix-matrix product | computes $AB$, first naively, then with a cache-friendly loop order (`matmul_naive`, `matmul`, plus `outer`, `gram`, `matrix_power`), done for 0.0.7 | 1 | ★★☆☆☆ |
| 3 | Triangular solves | solves $L\mathbf{x} = \mathbf{b}$ and $U\mathbf{x} = \mathbf{b}$ by forward and back substitution | 1 | ★★☆☆☆ |
| 4 | LU decomposition with partial pivoting | writes $PA = LU$, the workhorse behind solving $A\mathbf{x} = \mathbf{b}$ | 3 | ★★★☆☆ |
| 5 | Determinant and inverse | both come almost for free once LU exists | 4 | ★★☆☆☆ |
| 6 | Cholesky decomposition | writes $A = LL^\top$ for symmetric positive definite matrices, about twice as fast as LU | 3 | ★★★☆☆ |
| 7 | QR decomposition (Gram-Schmidt, then Householder) | writes $A = QR$, with $Q$ orthogonal and $R$ upper triangular | 2, 3 | ★★★★☆ |
| 8 | Least squares and linear regression | finds the best-fitting $\mathbf{x}$ when $A\mathbf{x} = \mathbf{b}$ has no exact solution: first with the normal equation, then with QR | 6, 7 | ★★★☆☆ |
| 9 | Power iteration | finds the largest eigenvalue of a matrix and its eigenvector | 1 | ★★★☆☆ |
| 10 | Singular value decomposition (SVD) | writes $A = U\Sigma V^\top$, the basis of PCA, image compression and much more | 7, 9 | ★★★★★ |

## Why these ten

- **1 to 3** are the foundations. Nearly everything else is built out of products and triangular solves.
- **4 to 6** solve linear systems, which turn up all over machine learning.
- **7 and 8** lead to the first real application: linear regression, done properly.
- **9 and 10** open the door to eigenvalues and the SVD, which is where linear algebra gets genuinely interesting, and where PCA comes from.

Items 1 and 2 are explained step by step in [cpp/docs/notions_0.0.7.md](cpp/docs/notions_0.0.7.md). Next up is item 3, the triangular solves.

## Engine roadmap: speed and handling

Alongside the algorithms, these are the improvements planned for `Vec`, `Matrix` and the kernels underneath. Each one is independent of the others.

| # | Improvement | Why | Difficulty |
|---|---|---|---|
| E1 | A small thread pool, started once | THREADS starts new `std::jthread`s on every call, which costs tens of microseconds each time; a pool would make threading pay off on much smaller inputs | ★★★☆☆ |
| E2 | `MatrixView`: a pointer, a shape and a row stride | sub-matrices (`A.block(i, j, h, w)`) without copying, needed by blocked LU, QR and Cholesky | ★★★☆☆ |
| E3 | Packed micro-kernel for `matmul` | copy panels of `A` and `B` into contiguous buffers and compute a 4 x 8 block of `C` in registers, the method used by OpenBLAS and BLIS; the next 3 to 5 times after blocking | ★★★★★ |
| E4 | Debug bounds checks | a `YATRICES_DEBUG` switch that makes `v[i]`, `A(i, j)`, `swap_rows` and `row_data` check their indices, at no cost in release builds | ★☆☆☆☆ |
| E5 | Pairwise or Kahan summation as an option | smaller rounding error in `sum`, `dot` and `mean` on long vectors (see `examples/float_sum.cpp`) | ★★☆☆☆ |
| E6 | `Matrix` element-wise maths | `abs`, `sqrt`, `exp`, `log`, `clip` for matrices, sharing the `Vec` kernels | ★☆☆☆☆ |
| E7 | Growth in Python, made safe | `push_back` and `resize` for Python `Vec`, refused while a NumPy array or a view is borrowing the memory (an export counter) | ★★★☆☆ |
| E8 | Expression templates | `a + b * 2.0 - c` evaluated in one pass with no temporaries, by building the expression as a type and computing it on assignment | ★★★★☆ |
| E9 | Fixed-size `Matrix<T, M, N>` | 2 x 2, 3 x 3 and 4 x 4 matrices on the stack, unrolled at compile time, for geometry and graphics | ★★★☆☆ |

## What happens after that

The longer list (iterative solvers, sparse matrices, the full eigenvalue toolbox and more) lives in the stubs in [`after/`](after/). This page will move on as each algorithm gets done.
