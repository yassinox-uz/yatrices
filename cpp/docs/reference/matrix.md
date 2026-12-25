# Matrix

Header: `yatrices/matrix.hpp`. [Back to the index](../../README.md)

A `Matrix<T>` is a table of numbers with $m$ rows and $n$ columns, stored **row by row** (row-major) in one block of memory. Element $(i, j)$ is number $i \times n + j$ of that block: in a 2 x 3 matrix, element (1, 2) is number $1 \times 3 + 2 = 5$. Walking along a row is therefore fast, and walking down a column is slower.

Contents: [construction](#construction) · [shape and access](#shape-and-access) · [arithmetic](#arithmetic) · [transpose and diagonals](#transpose-and-diagonals) · [rows, columns and blocks](#rows-columns-and-blocks) · [growing and shrinking](#growing-and-shrinking) · [elementary row operations](#elementary-row-operations) · [reductions](#reductions) · [one answer per row or column](#one-answer-per-row-or-per-column) · [broadcasting](#broadcasting) · [comparing and printing](#comparing-and-printing)

## Construction

| Call | Gives | Throws |
|---|---|---|
| `Matrixd()` | an empty 0 x 0 matrix | |
| `Matrixd(m, n)`, `Matrixd::zeros(m, n)` | zeros | |
| `Matrixd(m, n, value)`, `Matrixd::full(m, n, value)` | copies of `value` | |
| `Matrixd{{1, 2}, {3, 4}}` | these rows | `RaggedRowsError` if their lengths differ |
| `Matrixd(m, n, uninitialised)` | **unknown** values; write every one before reading it | |
| `Matrixd::ones(m, n)` | ones | |
| `Matrixd::identity(n)` | the identity: ones on the main diagonal, zeros elsewhere | |
| `Matrixd::diag(d)` | a square matrix with the vector `d` on its diagonal | |
| `Matrixd::random(m, n, seed, low = 0, high = 1)` | uniform random numbers in `[low, high)`, the same as `Vecd::random(m * n, seed, ...)` row after row | `InvalidArgumentError` |

`AllocationSizeError` and `OutOfMemoryError` are possible, as for [`Vec`](vec.md#construction). Copies, moves and `swap` work in the same way too.

## Shape and access

| Call | Meaning | Throws |
|---|---|---|
| `rows()`, `cols()`, `size()` | $m$, $n$, $m \times n$ | |
| `empty()`, `is_square()` | no elements; $m = n$ | |
| `A(i, j)` | row `i`, column `j`, **unchecked** | only in [debug mode](errors_io_version.md#debug-mode) |
| `A.at(i, j)` | the same, checked | `IndexError` |
| `data()`, `begin()`, `end()` | the numbers, row after row | |
| `row_data(i)` | pointer to the start of row `i` | only in debug mode |
| `reshape(m, n)` | change the shape in place; the numbers stay in the same order | `ShapeMismatchError` if $m \times n$ changes |
| `flatten()` | every element, row after row, in a new `Vec` | |

```cpp
Matrixd A{{1, 2, 3},
          {4, 5, 6}};
std::cout << A(1, 2) << " " << A.flatten() << "\n";    // 6 [1, 2, 3, 4, 5, 6]
A.reshape(3, 2);
std::cout << A << "\n";      // [[1, 2],
                             //  [3, 4],
                             //  [5, 6]]
```

## Arithmetic

`A` and `B` have the same shape (otherwise `ShapeMismatchError`), `k` is a number.

| New matrix | In place | Meaning |
|---|---|---|
| `A + B`, `A - B` | `A += B`, `A -= B` | element by element |
| `-A` | | every sign flipped |
| `A * k`, `k * A`, `A / k` | `A *= k`, `A /= k`, `A.scale(k)` | every element times or divided by `k` |
| `A + k`, `k + A`, `A - k`, `k - A`, `k / A` | `A += k`, `A -= k` | the new-matrix versions are in [`matrix_tools.hpp`](matrix_tools.md#element-by-element) |
| `hadamard(A, B)` | | `A(i, j) * B(i, j)` |
| | `A.fill(value)` | set every element |
| | `A.apply(f)` | replace each `x` by `f(x)`; returns `A` |

`A * B` is the [matrix product](products.md), not the element-wise one, and there is no `A *= B`.

## Transpose and diagonals

| Call | Gives | Throws |
|---|---|---|
| `transposed()` | a new $n \times m$ matrix with rows and columns swapped | |
| `transpose_in_place()` | the same without a copy | `NotSquareError` |
| `trace()` | the sum of the main diagonal, $\sum_i a_{ii}$ | `NotSquareError` |
| `diagonal(k = 0)` | diagonal `k` as a `Vec`: 0 is the main one, `k > 0` above it, `k < 0` below; empty if it lies outside | |
| `set_diagonal(d, k = 0)` | overwrites that diagonal | `WrongSizeError` if `d` has another length |

($a_{ii}$ is the element in row $i$ and column $i$.)

```cpp
Matrixd D{{1, 2, 3},
          {4, 5, 6}};
std::cout << D.diagonal() << D.diagonal(1) << D.diagonal(-1) << "\n";    // [1, 5][2, 6][4]
std::cout << D.transposed() << "\n";    // [[1, 4],
                                        //  [2, 5],
                                        //  [3, 6]]
```

## Rows, columns and blocks

| Call | Gives | Throws |
|---|---|---|
| `row(i)` | a [`VecView`](vec.md#views-vecview): no copy, writing changes the matrix | `IndexError` |
| `col(j)` | a **copy**, because a column's numbers are not neighbours in memory | `IndexError` |
| `set_row(i, v)`, `set_col(j, v)` | overwrite one | `IndexError`, `WrongSizeError` |
| `block(i, j, h, w)` | a copy of the rectangle of `h` rows and `w` columns whose top-left corner is `(i, j)` | `InvalidArgumentError` if it sticks out |
| `set_block(i, j, B)` | overwrite the rectangle that starts at `(i, j)` with `B` | `InvalidArgumentError` |

```cpp
Matrixd M{{1, 2, 3},
          {4, 5, 6}};
M.row(0).fill(0);
M.set_col(2, Vecd{7, 8});
std::cout << M << "\n";                    // [[0, 0, 7],
                                           //  [4, 5, 8]]
std::cout << M.block(0, 1, 2, 2) << "\n";  // [[0, 7],
                                           //  [5, 8]]
```

## Growing and shrinking

All of them work in place, and each call copies the whole matrix once: to add many rows, build a big enough matrix first and use `set_row`.

| Call | Effect | Throws |
|---|---|---|
| `insert_row(i, v)`, `insert_col(j, v)` | add `v` before row `i` or column `j` (which may equal `rows()` or `cols()`) | `IndexError`, `WrongSizeError` |
| `append_row(v)`, `append_col(v)` | add it at the bottom, or on the right | `WrongSizeError` |
| `erase_row(i)`, `erase_col(j)` | remove one | `IndexError` |

A 0 x 0 matrix takes the length of the first row or column you give it. Old views and pointers are invalid after any of these calls.

```cpp
Matrixd R;
R.append_row(Vecd{1, 2});
R.append_row(Vecd{3, 4});
R.insert_col(0, Vecd{9, 9});
std::cout << R << "\n";     // [[9, 1, 2],
                            //  [9, 3, 4]]
```

## Elementary row operations

The three moves of Gaussian elimination, in place. The indices are **not** checked in a normal build.

| Call | Effect |
|---|---|
| `swap_rows(i, j)` | exchange two rows |
| `scale_row(i, k)` | multiply row `i` by `k` |
| `add_row_multiple(target, source, k)` | row `target` += `k` times row `source` |

```cpp
Matrixd G{{2, 4},
          {1, 5}};
G.add_row_multiple(1, 0, -0.5);     // row 1 minus half of row 0
std::cout << G << "\n";     // [[2, 4],
                            //  [0, 3]]
```

## Reductions

One answer for the whole matrix.

| Call | Gives | On an empty matrix |
|---|---|---|
| `sum()` | the total | 0 |
| `mean()`, `min()`, `max()`, `max_abs()` | average, smallest, largest, largest absolute value | throws `EmptyMatrixError` |
| `argmin()`, `argmax()` | a `std::pair` (row, column); the first NaN wins | throws `EmptyMatrixError` |
| `all_finite()` | `false` if anything is NaN or infinite | `true` |

Matrix norms are in [Matrix tools](matrix_tools.md#norms).

## One answer per row or per column

The name says what you get one of: `sum_rows()` gives **one sum per row**, so its size is `rows()`.

| Per row | Per column | Gives |
|---|---|---|
| `sum_rows()` | `sum_cols()` | sums |
| `mean_rows()` | `mean_cols()` | averages |
| `min_rows()`, `max_rows()` | `min_cols()`, `max_cols()` | smallest, largest |
| `argmin_rows()`, `argmax_rows()` | `argmin_cols()`, `argmax_cols()` | their positions, as `std::vector<std::size_t>` |
| `var_rows(sample = true)` | `var_cols(sample = true)` | [variances](vec.md#reductions) |
| `std_rows(sample = true)` | `std_cols(sample = true)` | standard deviations |

Except for the sums, which are then 0, a row or column with no elements throws `EmptyMatrixError`. A sample variance of a single number throws `WrongSizeError`.

```cpp
Matrixd S{{1, 2, 3},
          {4, 5, 9}};
std::cout << S.sum_rows() << " " << S.sum_cols() << "\n";     // [6, 18] [5, 7, 12]
std::cout << S.max_cols() << " " << S.argmax().first << "," << S.argmax().second << "\n";     // [4, 5, 9] 1,2
```

## Broadcasting

Combining a matrix with a vector, row by row. All three work in place, and `v` needs one number per column.

| Call | Effect | Throws |
|---|---|---|
| `add_to_rows(A, v)` | add `v` to every row | `SizeMismatchError` |
| `subtract_from_rows(A, v)` | subtract `v` from every row | `SizeMismatchError` |
| `centre_columns(A)` | subtract from each column its mean, so that it averages 0; returns the means | `EmptyMatrixError` if there are no rows |

```cpp
Matrixd C{{1, 10},
          {3, 30}};
std::cout << centre_columns(C) << "\n";     // [2, 20]
std::cout << C << "\n";     // [[-1, -10],
                            //  [ 1,  10]]
```

## Comparing and printing

| Call | Answer |
|---|---|
| `A == B`, `A != B` | one `bool`: same shape, exactly the same numbers |
| `allclose(A, B, rtol, atol)` | one `bool`: same shape, every pair [close](vec.md#comparing-floats) |
| `to_string(A, digits)`, `std::cout << A` | one row per line, columns aligned |
