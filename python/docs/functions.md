# Functions

[Back to the index](../README.md)

Everything called as `yt.name(...)`. Unless a table says otherwise, each function returns a new object and leaves its arguments alone. `v`, `x`, `y` are vectors, `A`, `B` matrices, `k` a number.

Contents: [products](#products) · [geometry](#geometry) · [element by element](#element-by-element) · [softmax family](#softmax-family) · [ordering](#ordering) · [searching and picking](#searching-and-picking) · [comparing](#comparing) · [whole matrices](#whole-matrices) · [broadcasting](#broadcasting)

`from yatricespy import *` leaves out `yt.abs`, `yt.pow`, `yt.round` and `yt.IndexError`, so that Python's own ones are not hidden.

## Products

$A$ has $m$ rows and $n$ columns; $^\top$ means "transposed".

| Call | Computes | Sizes needed |
|---|---|---|
| `yt.matvec(A, x)`, `A @ x` | $A\mathbf{x}$: element $i$ is $\sum_j a_{ij}x_j$, with $a_{ij}$ the element of $A$ in row $i$, column $j$ | `x` has $n$ elements |
| `yt.matvec_transposed(A, x)`, `x @ A` | $A^\top\mathbf{x}$, without building $A^\top$ | `x` has $m$ elements |
| `yt.gemv(alpha, A, x, beta, y)` | $\mathbf{y} \leftarrow \alpha A\mathbf{x} + \beta\mathbf{y}$, **in place**, returns `None` | `x` has $n$ elements, `y` has $m$ |
| `yt.matmul(A, B)`, `A @ B` | $AB$ | `B` has $n$ rows |
| `yt.matmul_naive(A, B)` | the same with the textbook loop, much slower on big matrices; kept to compare | `B` has $n$ rows |
| `yt.outer(u, v)` | $\mathbf{u}\mathbf{v}^\top$: element $(i, j)$ is `u[i] * v[j]` | any |
| `yt.gram(A)` | $A^\top A$, in about half the work | any |
| `yt.matrix_power(A, k)` | `A` multiplied by itself `k` times; the identity for `k = 0` | `A` is square, `k` is not negative |

Sizes that do not fit raise `ShapeMismatchError` (`SizeMismatchError` for the `y` of `gemv`, `NotSquareError` for `matrix_power`).

```python
A = yt.Matrix([[1, 2],
               [3, 4]])
print(A @ yt.Vec([10, 1]))         # [12, 34]
y = yt.Vec([100, 100])
yt.gemv(2, A, yt.Vec([1, 1]), 0.5, y)
print(y)                           # [56, 64]
print(yt.matrix_power(A, 3))       # [[37,  54],
                                   #  [81, 118]]
```

The algorithms are explained in [notions_0.0.7.md](../../cpp/docs/notions_0.0.7.md).

## Geometry

| Call | Gives | Raises |
|---|---|---|
| `yt.cross(x, y)` | the cross product, perpendicular to both | `WrongSizeError` unless both have size 3 |
| `yt.angle(x, y)` | the angle between them, in radians | `ZeroVectorError` |
| `yt.cosine_similarity(u, v)` | the cosine of that angle, from -1 to 1 | `ZeroVectorError` |
| `yt.project(v, onto)` | the part of `v` that points along `onto` | `ZeroVectorError` |
| `yt.distance(x, y)` | the length of `x - y` | |
| `yt.distance1(x, y)`, `yt.distance_inf(x, y)` | the sum, and the largest, of $\lvert x_i - y_i \rvert$ | |
| `yt.lerp(u, v, t)` | $(1 - t)\mathbf{u} + t\mathbf{v}$: `u` when $t = 0$, `v` when $t = 1$ | |
| `yt.lincomb(a, u, b, v)` | `a * u + b * v` in one pass | |

Two different sizes raise `SizeMismatchError`.

```python
print(yt.cross(yt.Vec([1, 0, 0]), yt.Vec([0, 1, 0])))      # [0, 0, 1]
print(yt.project(yt.Vec([3, 4]), yt.Vec([2, 0])))          # [3, 0]
print(yt.distance(yt.Vec([0, 0]), yt.Vec([3, 4])))         # 5.0
```

## Element by element

| Call | Each element becomes | Works on |
|---|---|---|
| `yt.abs`, `yt.square`, `yt.sqrt` | absolute value, square, square root (NaN for negatives) | both |
| `yt.exp`, `yt.log` | $e^x$, natural logarithm (`-inf` for 0, NaN for negatives) | both |
| `yt.pow(x, p)` | $x^p$ | both |
| `yt.clip(x, low, high)` | forced into `[low, high]`; `InvalidArgumentError` if `low > high` | both |
| `yt.sign` | -1, 0 or 1 | both |
| `yt.sin`, `yt.cos`, `yt.tanh` | the function, angles in radians | both |
| `yt.tan` | the tangent | vectors only |
| `yt.floor`, `yt.ceil` | rounded down, rounded up | both |
| `yt.round(x, decimals=0)` | rounded; halves go away from zero, so 0.5 gives 1 | both |
| `yt.relu`, `yt.sigmoid` | $\max(x, 0)$; $\dfrac{1}{1 + e^{-x}}$ | both |
| `yt.hadamard(x, y)`, `yt.divide(x, y)` | the product, the quotient; same as `x * y`, `x / y` | both |
| `yt.maximum(x, y)`, `yt.minimum(x, y)` | the larger, the smaller; NaN if either is NaN | both; `y` can be a number for vectors only |
| `yt.floor_divide(x, y)`, `yt.mod(x, y)` | same as `x // y`, `x % y`; `y` can be a number | vectors only |

"Both" means vectors and matrices; $x$ is the element, and $e \approx 2.718$.

```python
print(yt.clip(yt.Vec([-5, 0.5, 9]), 0, 1))       # [0, 0.5, 1]
print(yt.round(yt.Vec([0.5, 2.5])))              # [1, 3]
print(yt.maximum(yt.Vec([1, 5]), 3))             # [3, 5]
```

## Softmax family

| Call | Computes | Works on |
|---|---|---|
| `yt.softmax(v)` | $\dfrac{e^{v_i}}{\sum_j e^{v_j}}$: positive numbers that add up to 1 | vectors |
| `yt.log_softmax(v)` | the logarithm of that, accurate even for tiny probabilities | vectors |
| `yt.logsumexp(v)` | $\log\sum_j e^{v_j}$, one number; `-inf` for an empty vector | vectors |
| `yt.softmax_rows(A)`, `yt.log_softmax_rows(A)` | the same on every row | matrices |

$v_i$ is element $i$ of `v`. Large scores such as 1000 do not overflow. An infinite score gets all of the 1 in `yt.softmax`, but makes its whole row NaN in `yt.softmax_rows` (0.0.8).

```python
print(yt.softmax(yt.Vec([1000, 1000])))              # [0.5, 0.5]
print(yt.softmax_rows(yt.Matrix([[7, 7], [0, 0]])))  # [[0.5, 0.5],
                                                     #  [0.5, 0.5]]
```

## Ordering

Vectors only.

| Call | Gives | Raises |
|---|---|---|
| `yt.sort(v, descending=False)` | a sorted copy, NaN last | |
| `yt.argsort(v, descending=False)` | a list: the positions that would sort `v`; ties keep their order | |
| `yt.unique(v)` | the distinct values, sorted | |
| `yt.median(v)` | the middle value, or the mean of the two middle ones | `EmptyVectorError` |
| `yt.percentile(v, q)` | the `q`-th percentile, `q` from 0 to 100, with NumPy's default interpolation | `EmptyVectorError`, `InvalidArgumentError` |
| `yt.cumsum(v)`, `yt.cumprod(v)` | running sum, running product | |
| `yt.diff(v)` | `v[i + 1] - v[i]`, one element shorter | |

```python
v = yt.Vec([5, 1, 4])
print(yt.sort(v), yt.argsort(v))                      # [1, 4, 5] [1, 2, 0]
print(yt.percentile(yt.Vec([1, 2, 3, 4]), 25))        # 1.75
print(yt.cumsum(v), yt.diff(v))                       # [5, 6, 10] [-4, 3]
```

Where 1.75 comes from: the position is $\frac{25}{100} \times (4 - 1) = 0.75$, so the answer is three quarters of the way from 1 to 2.

## Searching and picking

| Call | Gives | Works on |
|---|---|---|
| `yt.find(v, x)` | the first position of `x`, or `-1` | vectors |
| `yt.count(v, x)` | how many times `x` appears | vectors |
| `yt.take(v, positions)` | the elements at these positions, like `v[[0, 2]]` | vectors |
| `yt.concat(a, b)` | the elements of `a`, then those of `b` | vectors |
| `yt.select(x, mask)` | the elements where the mask is `True`, like `x[mask]` | both |
| `yt.where(mask, a, b)` | `a` where `True`, `b` elsewhere | both |

`find` and `count` compare exactly. When it returns `-1`, do not use the answer of `find` as an index: `v[-1]` is the last element.

In `yt.where`, `a` or `b` can be a number, but not both. For matrices only `b` can, so write `yt.where(~mask, A, 0)` instead of `yt.where(mask, 0, A)`, which raises `TypeError`.

## Comparing

| Call | Gives |
|---|---|
| `yt.less`, `yt.less_equal`, `yt.greater`, `yt.greater_equal` | a [`Mask`](mask.md), the same as `<`, `<=`, `>`, `>=` |
| `yt.equal(x, y)`, `yt.not_equal(x, y)` | a `Mask`: the only way to compare with `==` element by element |
| `yt.isnan(x)`, `yt.isfinite(x)` | a `Mask` |
| `yt.allclose(x, y, rtol=..., atol=...)` | one `bool`: same shape and every pair close |
| `yt.approx_equal(a, b, rtol=..., atol=...)` | the same test for two plain numbers |

In the first two rows `y` can be a number. Two numbers $a$ and $b$ are close when

$$\lvert a - b \rvert \le \max\bigl(\text{atol}, \text{rtol}\times\max(\lvert a \rvert, \lvert b \rvert)\bigr)$$

where `rtol` is the relative tolerance, which matters for ordinary numbers, and `atol` the absolute one, which matters near 0. Both default to `Vec.default_tolerance()`, about 2.2e-13 (1.2e-4 for `Vecf`). NaN is close to nothing, itself included.

```python
print(0.1 + 0.2 == 0.3, yt.approx_equal(0.1 + 0.2, 0.3))      # False True
print(yt.equal(yt.Vec([1, 2]), yt.Vec([1, 3])))               # Mask([True, False])
```

## Whole matrices

| Call | Gives | Raises |
|---|---|---|
| `yt.hstack([A, B, ...])` | the matrices side by side | `ShapeMismatchError` if the numbers of rows differ |
| `yt.vstack([A, B, ...])` | one under the other | `ShapeMismatchError` if the numbers of columns differ |
| `yt.hsplit(A, j)` | the tuple (columns before `j`, columns from `j`) | `yt.IndexError` |
| `yt.vsplit(A, i)` | the tuple (rows before `i`, rows from `i`) | `yt.IndexError` |
| `yt.norm_fro(A)` | $\sqrt{\sum_i\sum_j a_{ij}^2}$ | |
| `yt.norm1(A)` | the largest **column** sum of $\lvert a_{ij} \rvert$ | |
| `yt.norm_inf(A)` | the largest **row** sum of $\lvert a_{ij} \rvert$ | |
| `yt.row_norms(A)`, `yt.col_norms(A)` | the length of every row or column, in a `Vec` | |
| `yt.normalise_rows(A)`, `yt.normalise_cols(A)` | `None`: gives every row or column length 1, **in place**; lines of zeros stay zeros | |

> **NaN can disappear in 0.0.8.** `yt.norm_inf` skips rows that contain a NaN. `yt.norm_fro`, `yt.row_norms` and `yt.col_norms` answer 0 when the only other numbers are zeros. If your data may contain NaN, check `A.all_finite()` first.

```python
A = yt.Matrix([[1, -2], [3, 4]])
print(yt.norm1(A), yt.norm_inf(A))               # 6.0 7.0
print(yt.vstack([A, yt.Matrix([[0, 0]])]))       # [[1, -2],
                                                 #  [3,  4],
                                                 #  [0,  0]]
```

## Broadcasting

These combine a matrix with a vector row by row, **in place**. `v` needs one number per column, otherwise `SizeMismatchError`.

| Call | Effect |
|---|---|
| `yt.add_to_rows(A, v)`, `yt.subtract_from_rows(A, v)` | add or subtract `v` on every row; return `None` |
| `yt.centre_columns(A)` | make every column average 0; returns the old averages; `EmptyMatrixError` if there are no rows |

```python
data = yt.Matrix([[1, 10], [3, 30]])
print(yt.centre_columns(data))     # [2, 20]
print(data)                        # [[-1, -10],
                                   #  [ 1,  10]]
```
