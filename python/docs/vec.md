# Vec

[Back to the index](../README.md)

A row of numbers stored in the C++ engine. `Vecf` is the same with 32-bit numbers.

Contents: [making one](#making-one) · [indexing](#indexing) · [operators](#operators) · [methods that answer](#methods-that-answer) · [methods that change the vector](#methods-that-change-the-vector) · [methods that return a new vector](#methods-that-return-a-new-vector) · [views](#views)

## Making one

| Call | Gives | Raises |
|---|---|---|
| `yt.Vec([1, 2, 3])` | a copy of a list, a tuple, a `range` or a 1-D NumPy array | `TypeError` if something is not a number |
| `yt.Vec(3)`, `yt.Vec.zeros(3)` | three zeros | |
| `yt.Vec(3, 7.0)`, `yt.Vec.full(3, 7.0)` | three sevens | |
| `yt.Vec.ones(n)` | `n` ones | |
| `yt.Vec.unit(n, k)` | zeros with a 1 at index `k` | `yt.IndexError` if `k >= n` |
| `yt.Vec.linspace(a, b, n)` | `n` evenly spaced numbers, both ends included | |
| `yt.Vec.arange(stop)`, `yt.Vec.arange(start, stop, step=1.0)` | `start`, `start + step`, ... stopping before `stop` | `InvalidArgumentError` if `step` is 0 |
| `yt.Vec.random(n, seed, low=0.0, high=1.0)` | uniform random numbers in `[low, high)`; the same seed gives the same numbers | `InvalidArgumentError` unless `low < high` |

`yt.Vec([3])` is one element, the number 3; `yt.Vec(3)` is three zeros.

```python
print(yt.Vec.linspace(0, 1, 5))      # [0, 0.25, 0.5, 0.75, 1]
print(yt.Vec.arange(5, 0, -2))       # [5, 3, 1]
```

`Vec.dtype` is `"float64"` (`"float32"` for `Vecf`), `Vec.alignment` is 64 (bytes), and `Vec.default_tolerance()` is the tolerance used by [`allclose`](functions.md#comparing).

## Indexing

| Key | Reading `v[key]` gives | Writing `v[key] = ...` accepts |
|---|---|---|
| `v[i]` | a `float` | a number |
| `v[a:b:c]` | a new `Vec`, any step, negative too | a number (repeated), a `Vec` or a list of the same length |
| `v[[0, 2, -1]]` | the elements at these positions | a number or a `Vec` |
| `v[mask]`, `v[[True, False, True]]` | the elements where the mask is true | a number or a `Vec` with one value per `True` |

A list on the right works only with a slice: `v[v > 2] = [8, 9]` raises `TypeError`, so write `yt.Vec([8, 9])`. An index past the end raises `yt.IndexError`; a wrong number of values raises `SizeMismatchError`.

```python
v = yt.Vec([5, 1, 4])
print(v[-1], v[::-1], v[[0, 2]])     # 4.0 [4, 1, 5] [5, 4]
v[v > 2] = 0
print(v)                             # [0, 1, 0]
```

`len(v)`, `for x in v`, `list(v)` and `4 in v` work as for a list (`in` compares exactly). `round(v, 2)`, `abs(v)` and `f"{v:.2f}"` work on every element.

## Operators

`v` and `w` are vectors of the same size (otherwise `SizeMismatchError`) and `k` is a number.

| Operator | Meaning |
|---|---|
| `v + w`, `v - w`, `v * w`, `v / w` | element by element |
| `v + k`, `k + v`, `v - k`, `k - v`, `v * k`, `k * v`, `v / k`, `k / v` | with every element |
| `-v`, `+v` | signs flipped; a copy |
| `v ** k` | every element to the power `k` (`k ** v` does not exist) |
| `v // w`, `v // k` | division rounded down |
| `v % w`, `v % k` | remainder, with the sign of the divisor |
| `v @ w` | the dot product, one number |
| `v @ A` | $A^\top\mathbf{v}$: vector times [matrix](matrix.md) |
| `v += w`, `-=`, `*=`, `/=` | the same with a vector or a number, in place |
| `v < w`, `v < 3`, `<=`, `>`, `>=` | a [`Mask`](mask.md) |
| `v == w`, `v != w` | **one** `bool` |

Dividing by 0 gives `inf` or NaN, never an error. Comparing with something that is not a `Vec` gives `False`: `yt.Vec([1]) == [1]` is `False`. Because `==` compares contents, a `Vec` cannot be a dictionary key.

```python
v = yt.Vec([-7, 7])
print(v // 3, v % 3)      # [-3, 2] [2, 1]
print(14 / v, v ** 2)     # [-2, 2] [49, 49]
```

## Methods that answer

| Method | Gives | Raises |
|---|---|---|
| `size()`, `empty()` | the number of elements; whether there are none | |
| `sum()`, `prod()` | total, product; 0 and 1 when empty | |
| `mean()`, `min()`, `max()` | average, smallest, largest; NaN if there is a NaN | `EmptyVectorError` |
| `argmin()`, `argmax()` | the position of the smallest or largest; the first NaN wins | `EmptyVectorError` |
| `variance(sample=True)`, `stddev(sample=True)` | [variance](#variance) and its square root | `EmptyVectorError`, `WrongSizeError` |
| `dot(w)` | the dot product, $\sum_i v_i w_i$ | `SizeMismatchError` |
| `norm1()` | $\sum_i \lvert v_i \rvert$ | |
| `norm2()` | $\sqrt{\sum_i v_i^2}$, the length, safe against overflow | |
| `norm_inf()` | $\max_i \lvert v_i \rvert$ | |
| `count_nonzero(tol=0.0)` | how many elements have $\lvert v_i \rvert$ > `tol` | |
| `has_nan()`, `all_finite()` | is there a NaN; are there no NaN and no infinity | |
| `argsort(descending=False)` | a list: the positions that would sort `v` | |
| `tolist()` | a plain list of `float` | |

$v_i$ and $w_i$ are element $i$ of each vector, and $\sum_i$ means "add up for every $i$".

### Variance

$$\text{variance} = \frac{1}{d}\sum_{i=0}^{n-1}(v_i - \bar{v})^2$$

$n$ is the size, $\bar{v}$ is the mean, and $d$ is $n - 1$ with `sample=True` or $n$ with `sample=False`. With a single element, $n - 1$ is 0, so `sample=True` raises `WrongSizeError`.

By hand, for `[2, 4, 9]`: the mean is 5, the squared distances are 9, 1 and 16, their sum is 26, and $26 / 2 = 13$.

```python
s = yt.Vec([2, 4, 9])
print(s.variance(), round(s.variance(sample=False), 3))    # 13.0 8.667
print(yt.Vec([3, -4]).norm2(), s.argsort())                # 5.0 [0, 1, 2]
```

## Methods that change the vector

They work in place and return `None`.

| Method | Effect | Raises |
|---|---|---|
| `fill(value)` | set every element | |
| `scale(k)` | multiply every element | |
| `axpy(k, w)` | `v += k * w` | `SizeMismatchError` |
| `normalise()` | divide by `norm2()`, so the length becomes 1 | `ZeroVectorError` on zeros |
| `reverse()` | reverse the order | |
| `sort(descending=False)` | sort; NaN goes last | |

## Methods that return a new vector

| Method | Gives | Raises |
|---|---|---|
| `copy()` | an independent copy | |
| `astype("float32")` | a `Vecf`; `"float64"` gives a `Vec`; `float` and NumPy types work too | `InvalidArgumentError` for another type |
| `normalised()`, `reversed()` | the copies of `normalise` and `reverse` | `ZeroVectorError` for the first |
| `head(n)`, `tail(n)` | the first or last `n` elements | `InvalidArgumentError` if `n` is too large |
| `cumsum()`, `cumprod()` | running sum, running product | |
| `inserted(i, *values)` | `values` placed before position `i`; an `i` past the end means the end, like `list.insert` | |
| `appended(*values)` | `values` placed at the end | |
| `erased(i)` | without element `i` | `yt.IndexError` |
| `erased(start, stop)` | without `v[start:stop]` | |

Each of the `values` can be a number, a list or a `Vec`.

```python
v = yt.Vec([1, 2, 3])
print(v.inserted(1, 9))              # [1, 9, 2, 3]
print(v.appended(4, [5, 6]))         # [1, 2, 3, 4, 5, 6]
print(v.erased(0, 2), v)             # [3] [1, 2, 3]
```

Every call copies the whole vector. In a loop, fill a Python list and build one `Vec` at the end.

## Views

A `VecView` is a window that shares the memory of a vector, or of a row of a matrix. Writing through it changes the original.

| How to get one | Covers |
|---|---|
| `v.view()` | the whole vector |
| `v.view(start, stop)` | elements `start` to `stop - 1` (no negative numbers); `InvalidArgumentError` if it goes past the end |
| `A.row(i)`, `A[i]`, `for row in A` | a row of a matrix |

| Methods | |
|---|---|
| `size()`, `empty()`, `len(w)`, `w[i]`, `w[i] = x`, looping, `tolist()` | as for a `Vec`, without slices or masks |
| `sum()`, `norm2()`, `dot(other)` | the answers |
| `fill(value)`, `scale(k)`, `assign(source)`, `axpy(k, x)`, `w += x`, `w -= x` | change the original |
| `to_vec()` | an independent `Vec` |

`other`, `source` and `x` can be a view or a `Vec`. A view keeps its owner alive, so it is always safe to use.

> **Crash with pybind11 3.1.0.** If yatricespy was compiled with that version, a wrong kind of argument to `v.view(start, stop)` or `A.row(i)`, such as `v.view(-1, 2)` or `A.row("x")`, stops Python with a segmentation fault instead of raising `TypeError`. The cause is in pybind11; versions 2.12.0, 2.13.6, 3.0.0 and 3.0.1 were tested and raise the error properly.

A view is **not** a `Vec`: `w + w`, `A @ A.row(0)` and `yt.softmax(w)` raise `TypeError`, and `w == v` is `False`. Convert first: `A @ A.row(0).to_vec()`.

```python
v = yt.Vec([1, 2, 3, 4])
w = v.view(1, 3)
w.scale(10)
print(v, w.sum())       # [1, 20, 30, 4] 50.0
```
