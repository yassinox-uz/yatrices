# Matrix tools

Header: `yatrices/matrix_tools.hpp`, new in 0.0.8. [Back to the index](../../README.md)

## Joining and splitting

| Call | Gives | Throws |
|---|---|---|
| `hstack(parts)` | the matrices side by side; all need the same number of rows | `ShapeMismatchError` |
| `vstack(parts)` | the matrices one under the other; all need the same number of columns | `ShapeMismatchError` |
| `hsplit(A, j)` | a `std::pair`: columns 0 to `j - 1`, and columns `j` to the end | `IndexError` if `j > cols()` |
| `vsplit(A, i)` | a `std::pair`: rows 0 to `i - 1`, and rows `i` to the end | `IndexError` if `i > rows()` |

`parts` is a `std::vector<Matrix<T>>`. The compiler cannot guess `T` from bare braces, so write `hstack<double>({A, B})`. An empty list gives a 0 x 0 matrix.

```cpp
Matrixd A{{1, 2}, {3, 4}};
Matrixd B{{5}, {6}};
Matrixd AB = hstack<double>({A, B});
std::cout << AB << "\n";     // [[1, 2, 5],
                             //  [3, 4, 6]]
auto [left, right] = hsplit(AB, 1);
std::cout << right << "\n";  // [[2, 5],
                             //  [4, 6]]
```

## Element by element

The same functions as for vectors, giving a new matrix of the same shape. The [Vec page](vec.md#element-wise-maths) and [Vector tools](vec_tools.md#functions) describe each one.

| Group | Functions |
|---|---|
| Maths | `abs`, `sqrt`, `exp`, `log`, `square`, `pow(A, p)`, `clip(A, low, high)`, `sign` |
| Trigonometry | `sin`, `cos`, `tanh` (no `tan` for matrices) |
| Rounding | `floor`, `ceil`, `round(A, decimals = 0)` |
| Activations | `sigmoid`, `relu` |
| Two matrices | `divide(A, B)`, `maximum(A, B)`, `minimum(A, B)`: `ShapeMismatchError` if the shapes differ |
| With a number | `A + k`, `k + A`, `A - k`, `k - A`, `k / A` |

Compared with vectors, `floor_divide`, `mod`, and `maximum` or `minimum` with a number are missing. To force every element to be at least 0, use `relu(A)` or `clip`.

## Row by row

| Call | Effect |
|---|---|
| `softmax_rows(A)`, `log_softmax_rows(A)` | a new matrix with [`softmax`](vec.md#softmax-family) or `log_softmax` applied to each row |
| `normalise_rows(A)`, `normalise_cols(A)` | divide each row or column by its length, **in place**; rows of zeros stay zeros instead of throwing |

> **Different from the vector version in 0.0.8:** a row that contains `+inf` gives NaN with `softmax_rows`, whereas `softmax` gives the 1 to the infinite score.

```cpp
Matrixd N{{3, 4}, {0, 0}};
normalise_rows(N);
std::cout << N << "\n";                               // [[0.6, 0.8],
                                                      //  [  0,   0]]
std::cout << softmax_rows(Matrixd{{7, 7}}) << "\n";   // [[0.5, 0.5]]
```

## Norms

$a_{ij}$ is the element in row $i$, column $j$.

| Call | Formula | In words |
|---|---|---|
| `norm_fro(A)` | $\sqrt{\sum_i\sum_j a_{ij}^2}$ | the length of the matrix seen as one long vector |
| `norm1(A)` | $\max_j \sum_i \lvert a_{ij} \rvert$ | the largest **column** sum of absolute values |
| `norm_inf(A)` | $\max_i \sum_j \lvert a_{ij} \rvert$ | the largest **row** sum of absolute values |
| `row_norms(A)` | $\sqrt{\sum_j a_{ij}^2}$ for each $i$ | the length of every row, as a `Vec` |
| `col_norms(A)` | $\sqrt{\sum_i a_{ij}^2}$ for each $j$ | the length of every column, as a `Vec` |

`norm_fro`, `row_norms` and `col_norms` are safe against overflow. The norms of an empty matrix are 0.

> **NaN can disappear in 0.0.8.** `norm_inf` skips any row that contains a NaN. `norm_fro`, `row_norms` and `col_norms` answer 0 when the only other numbers are zeros, so `norm_fro` of `{{NaN, 0}}` is 0. Only `norm1` always answers NaN. If your data may contain NaN, check `A.all_finite()` first.

```cpp
Matrixd E{{1, -2}, {3, 4}};
std::cout << norm1(E) << " " << norm_inf(E) << "\n";      // 6 7
std::cout << row_norms(Matrixd{{3, 4}, {6, 8}}) << "\n";  // [5, 10]
```

## Comparing and picking

They work as they do for [vectors](vec_tools.md#comparing), with a 2-D [`Mask`](mask.md) of the same shape as the matrix. `B` is a matrix or a number.

| Call | Gives |
|---|---|
| `less(A, B)`, `less_equal`, `greater`, `greater_equal`, `equal`, `not_equal` | a 2-D mask |
| `isnan(A)`, `isfinite(A)` | a 2-D mask |
| `where(m, A, B)` | `A(i, j)` where the mask is true, `B(i, j)` elsewhere |
| `where(m, A, k)` | the same with a number for the "elsewhere"; `where(m, k, A)` does not exist for matrices, so write `where(~m, A, k)` |
| `select(A, m)` | the elements whose mask entry is true, row after row, in a `Vec` |
| `assign_where(A, m, k)` | set those elements to `k`, in place |

A mask or a matrix of another shape throws `ShapeMismatchError`.

```cpp
Matrixd P{{1, -2}, {-3, 4}};
std::cout << select(P, greater(P, 0)) << "\n";      // [1, 4]
assign_where(P, less(P, 0), 0);
std::cout << P << "\n";     // [[1, 0],
                            //  [0, 4]]
```
