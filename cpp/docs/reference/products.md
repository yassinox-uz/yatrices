# Products

Header: `yatrices/products.hpp`. [Back to the index](../../README.md)

The reasons behind each algorithm are in [notions_0.0.7.md](../notions_0.0.7.md). This page is the short version.

$A$ has $m$ rows and $n$ columns, $\mathbf{x}$ and $\mathbf{y}$ are vectors, and $^\top$ means "transposed" (rows and columns swapped).

| Call | Computes | Sizes needed |
|---|---|---|
| `matvec(A, x)`, `A * x` | $A\mathbf{x}$, size $m$ | `x` has $n$ elements |
| `matvec_transposed(A, x)` | $A^\top\mathbf{x}$, size $n$, without building $A^\top$ | `x` has $m$ elements |
| `gemv(alpha, A, x, beta, y)` | $\mathbf{y} \leftarrow \alpha A\mathbf{x} + \beta\mathbf{y}$, in place | `x` has $n$ elements, `y` has $m$ |
| `matmul(A, B)`, `A * B` | $AB$, size $m \times p$ | `B` has $n$ rows (and $p$ columns) |
| `matmul_naive(A, B)` | the same with the textbook loop, to compare speeds | same |
| `outer(u, v)` | $\mathbf{u}\mathbf{v}^\top$: element $(i, j)$ is $u_i v_j$ | any |
| `gram(A)` | $A^\top A$, size $n \times n$ | any |
| `matrix_power(A, k)` | $A$ multiplied by itself $k$ times; the identity if $k = 0$ | $A$ is square |

Sizes that do not fit throw `ShapeMismatchError`, except the size of `y` in `gemv` (`SizeMismatchError`) and `matrix_power` of a matrix that is not square (`NotSquareError`).

## Matrix times vector

Each element of the answer is the dot product of one row with $\mathbf{x}$:

$$y_i = \sum_{j=0}^{n-1} a_{ij}x_j$$

where $a_{ij}$ is the element of $A$ in row $i$, column $j$.

```cpp
Matrixd A{{1, 2},
          {3, 4}};
Vecd x{10, 1};
std::cout << A * x << "\n";                     // [12, 34]
std::cout << matvec_transposed(A, x) << "\n";   // [13, 24]
```

By hand: $1 \times 10 + 2 \times 1 = 12$, then $3 \times 10 + 4 \times 1 = 34$.

`gemv` is the version for loops that run many times, because it writes into a vector that already exists. When `beta` is 0, the old contents of `y` are ignored, NaN included. `x` and `y` may be the same vector.

```cpp
Matrixd W{{1, 2},
          {3, 4}};
Vecd y{100, 100};
gemv(2, W, Vecd{1, 1}, 0.5, y);     // y = 2 * W * [1, 1] + 0.5 * y
std::cout << y << "\n";             // [56, 64]
```

## Matrix times matrix

$$c_{ij} = \sum_{k=0}^{n-1} a_{ik}b_{kj}$$

where $c_{ij}$ is an element of $C = AB$. `matmul` visits the same numbers as `matmul_naive` in an order that follows the rows in memory, block by block, so that they are still in the CPU's cache when needed again. The answers are the same up to rounding. [`matmul_bench.cpp`](../../examples/matmul_bench.cpp) measures the difference on your machine.

`gram(A)` computes only half of the answer, since $A^\top A$ is symmetric, and mirrors it. It is the matrix of the normal equation in linear regression.

`matrix_power(A, k)` squares repeatedly: $A^{13} = A^8 A^4 A$, so it needs about $2\log_2 k$ products instead of $k - 1$.

```cpp
Matrixd F{{1, 1},
          {1, 0}};
std::cout << matrix_power(F, 10) << "\n";    // [[89, 55],
                                             //  [55, 34]]
std::cout << outer(Vecd{1, 2}, Vecd{3, 4}) << "\n";   // [[3, 4],
                                                      //  [6, 8]]
std::cout << gram(Matrixd{{1, 2}, {3, 4}}) << "\n";   // [[10, 14],
                                                      //  [14, 20]]
```

(The powers of `F` contain the Fibonacci numbers.)
