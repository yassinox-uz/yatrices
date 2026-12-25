# Matrix

[Back to the index](../README.md)

A table of numbers stored row after row in the C++ engine. `Matrixf` is the same with 32-bit numbers, and works with `Vecf`.

Contents: [making one](#making-one) · [shape](#shape) · [indexing](#indexing) · [operators](#operators) · [transpose and diagonals](#transpose-and-diagonals) · [rows, columns and blocks](#rows-columns-and-blocks) · [one row or column more or less](#one-row-or-column-more-or-less) · [row operations](#row-operations) · [reductions](#reductions) · [other methods](#other-methods)

## Making one

| Call | Gives | Raises |
|---|---|---|
| `yt.Matrix([[1, 2], [3, 4]])` | a copy of a list of rows, or of a 2-D NumPy array | `RaggedRowsError` if the rows have different lengths |
| `yt.Matrix(2, 3)`, `yt.Matrix.zeros(2, 3)` | 2 rows and 3 columns of zeros | |
| `yt.Matrix(2, 3, 7.0)`, `yt.Matrix.full(2, 3, 7.0)` | the same filled with 7 | |
| `yt.Matrix.ones(rows, cols)` | ones | |
| `yt.Matrix.identity(n)` | ones on the main diagonal, zeros elsewhere | |
| `yt.Matrix.diag(d)` | a square matrix with the `Vec` `d` on its diagonal | |
| `yt.Matrix.random(rows, cols, seed, low=0.0, high=1.0)` | uniform random numbers in `[low, high)`, reproducible | `InvalidArgumentError` |

`Matrix.dtype`, `Matrix.alignment` and `Matrix.default_tolerance()` are the same as for [`Vec`](vec.md#making-one).

## Shape

| Name | Gives |
|---|---|
| `A.shape` | the tuple (rows, columns); no brackets |
| `A.rows()`, `A.cols()`, `A.size()` | rows, columns, rows x columns |
| `len(A)` | the number of rows |
| `A.empty()`, `A.is_square()` | no elements; as many rows as columns |
| `A.reshape(rows, cols)` | changes the shape **in place** and returns `None`; `ShapeMismatchError` if the number of elements would change |

## Indexing

| Key | Gives | Copy or view |
|---|---|---|
| `A[i, j]` | a `float` | |
| `A[i]` | row `i`, a [`VecView`](vec.md#views) | **view** |
| `A[i, :]`, `A[i, a:b]` | a `Vec` | copy |
| `A[:, j]`, `A[a:b, j]` | a `Vec` | copy |
| `A[a:b, c:d]`, `A[a:b]` | a `Matrix`; any step, negative too | copy |
| `A[mask]` | a `Vec`: the elements where a 2-D [mask](mask.md) is true, row after row | copy |

All these keys also work on the left of `=`. The value can be a number (repeated) or as many numbers as the key covers, in a `Vec`, a `Matrix` or a list; with a mask, only a number or a `Vec`. Too few or too many raise `SizeMismatchError`. A list as an index raises `TypeError`.

```python
A = yt.Matrix([[1, 2, 3],
               [4, 5, 6]])
print(A[1, 2], A[:, 1])       # 6.0 [2, 5]
print(A[:, 1:])               # [[2, 3],
                              #  [5, 6]]
A[0] = 0
A[A > 5] = -1
print(A)                      # [[0, 0,  0],
                              #  [4, 5, -1]]
```

> **`A[mask] = 0` needs pybind11 3.1.** If yatricespy was compiled with an older version (2.13.6 and 3.0.1 were tested), an `int` value raises `TypeError` here; write `A[mask] = 0.0`. Version 3.1.0 has [another problem](vec.md#views).

`for row in A` gives one view per row, `x in A` searches the whole matrix, and `round(A, 2)` and `f"{A:.2f}"` work on every element.

## Operators

| Operator | Meaning | Raises |
|---|---|---|
| `A @ B` | the **matrix product** | `ShapeMismatchError` |
| `A @ x`, `x @ A` | $A\mathbf{x}$ and $A^\top\mathbf{x}$, for a `Vec` `x` | `ShapeMismatchError` |
| `A + B`, `A - B`, `A * B`, `A / B` | element by element | `ShapeMismatchError` |
| `A + k`, `k + A`, `A - k`, `k - A`, `A * k`, `k * A`, `A / k`, `k / A` | with every element, `k` a number | |
| `-A`, `+A` | signs flipped; a copy | |
| `A += B`, `A -= B`, `A += k`, `A -= k`, `A *= k`, `A /= k` | in place | `ShapeMismatchError` |
| `A < B`, `A < k`, `<=`, `>`, `>=` | a 2-D [`Mask`](mask.md) | `ShapeMismatchError` |
| `A == B`, `A != B` | **one** `bool` | |

$A^\top$ is the transpose of $A$. For the formulas, see [Functions](functions.md#products).

`A *= B`, `A /= B` and `A @= B` run, but they build a new matrix and give it the name `A`: other names and NumPy arrays that shared the old one do not see the change. `A ** 2`, `A // 2` and `A % 2` do not exist; use `yt.pow(A, 2)`, or `yt.matrix_power(A, 2)` for $AA$.

```python
S = yt.Matrix([[1, 2], [3, 4]])
print(S @ S)      # [[ 7, 10],
                  #  [15, 22]]
print(S * S)      # [[1,  4],
                  #  [9, 16]]
```

## Transpose and diagonals

| Name | Gives | Raises |
|---|---|---|
| `A.T`, `A.transposed()` | a new matrix with rows and columns swapped (a copy, unlike NumPy) | |
| `transpose_in_place()` | swaps them without a copy | `NotSquareError` |
| `trace()` | the sum of the main diagonal | `NotSquareError` |
| `diagonal(k=0)` | diagonal `k` as a `Vec`: 0 is the main one, 1 the one above, -1 the one below | |
| `set_diagonal(d, k=0)` | overwrites it with the `Vec` `d` | `WrongSizeError` |

## Rows, columns and blocks

| Method | Gives | Raises |
|---|---|---|
| `row(i)` | a view of row `i`, the same as `A[i]` | `yt.IndexError` |
| `col(j)` | a copy of column `j` | `yt.IndexError` |
| `set_row(i, v)`, `set_col(j, v)` | overwrite one with a `Vec` (for a list, write `A[i] = [...]`) | `yt.IndexError`, `WrongSizeError` |
| `block(i, j, h, w)` | a copy of `h` rows and `w` columns starting at `(i, j)` | `InvalidArgumentError` if it sticks out |
| `set_block(i, j, B)` | overwrites the rectangle starting at `(i, j)` with the matrix `B` | `InvalidArgumentError` |

## One row or column more or less

Each one returns a **new** matrix.

| Method | Gives | Raises |
|---|---|---|
| `inserted_row(i, row)`, `inserted_col(j, col)` | with a row or column added before `i` or `j` | `yt.IndexError`, `SizeMismatchError` |
| `appended_row(row)`, `appended_col(col)` | with one added at the bottom or on the right | `SizeMismatchError` |
| `erased_row(i)`, `erased_col(j)` | without one | `yt.IndexError` |

`row` and `col` can be a `Vec`, a list, or a number that fills the whole line.

```python
S = yt.Matrix([[1, 2], [3, 4]])
print(S.appended_col([5, 6]))     # [[1, 2, 5],
                                  #  [3, 4, 6]]
print(S.inserted_row(0, 0))       # [[0, 0],
                                  #  [1, 2],
                                  #  [3, 4]]
```

## Row operations

The three moves of Gaussian elimination. They work in place, and a wrong index raises `yt.IndexError`.

| Method | Effect |
|---|---|
| `swap_rows(i, j)` | exchange two rows |
| `scale_row(i, k)` | multiply row `i` by `k` |
| `add_row_multiple(target, source, k)` | row `target` += `k` times row `source` |

```python
G = yt.Matrix([[2, 4],
               [1, 5]])
G.add_row_multiple(1, 0, -0.5)     # row 1 minus half of row 0
print(G)                           # [[2, 4],
                                   #  [0, 3]]
```

## Reductions

| Whole matrix | Gives |
|---|---|
| `sum()` | the total |
| `mean()`, `min()`, `max()`, `max_abs()` | average, smallest, largest, largest absolute value |
| `argmin()`, `argmax()` | the tuple (row, column) of the smallest or largest |
| `all_finite()` | `False` if anything is NaN or infinite |

| Per row | Per column | NumPy | Gives |
|---|---|---|---|
| `sum_rows()` | `sum_cols()` | `sum(axis=1)`, `sum(axis=0)` | a `Vec` |
| `mean_rows()` | `mean_cols()` | `mean(axis=1)`, `mean(axis=0)` | a `Vec` |
| `min_rows()`, `max_rows()` | `min_cols()`, `max_cols()` | `min`, `max` | a `Vec` |
| `argmin_rows()`, `argmax_rows()` | `argmin_cols()`, `argmax_cols()` | `argmin`, `argmax` | a list of `int` |
| `var_rows(sample=True)` | `var_cols(sample=True)` | `var(ddof=1)` | a `Vec` |
| `std_rows(sample=True)` | `std_cols(sample=True)` | `std(ddof=1)` | a `Vec` |

The name says what you get one of: `sum_rows()` is one sum **per row**. Except for the sums, an empty matrix raises `EmptyMatrixError`.

```python
A = yt.Matrix([[1, 2, 3],
               [4, 5, 9]])
print(A.sum_rows(), A.sum_cols())       # [6, 18] [5, 7, 12]
print(A.argmax(), A.argmax_cols())      # (1, 2) [1, 1, 1]
```

## Other methods

| Method | Effect |
|---|---|
| `copy()` | an independent copy |
| `tolist()` | a list of rows |
| `flatten()` | every element, row after row, in a new `Vec` |
| `fill(value)`, `scale(k)` | set or multiply every element, in place |
| `apply(f)` | replace each `x` by `f(x)`, in place, and return `A`; `f` is a Python function called once per element, so prefer `yt.exp(A)` and friends when they exist |

Functions that take a matrix, such as `yt.hstack` or `yt.norm_fro`, are in [Functions](functions.md#whole-matrices).
