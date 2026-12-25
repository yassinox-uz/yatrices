# Vector tools

Header: `yatrices/vec_tools.hpp`, new in 0.0.8. [Back to the index](../../README.md)

Everyday functions on `Vec`. They are plain loops: unlike the operations of [`vector.hpp`](vec.md), they do not go through the [speed methods](../../README.md#choosing-a-speed-method) yet (roadmap E10).

## Ordering

| Call | Gives | Throws |
|---|---|---|
| `sort(v, descending = false)` | nothing: sorts `v` in place | |
| `sorted(v, descending = false)` | a sorted copy | |
| `argsort(v, descending = false)` | a `std::vector<std::size_t>`: the positions that would sort `v`; ties keep their order | |
| `unique(v)` | the distinct values, sorted; all NaNs count as one | |
| `median(v)` | the middle value, or the mean of the two middle ones | `EmptyVectorError` |
| `percentile(v, q)` | the value below which `q` % of the numbers lie, `q` from 0 to 100 | `EmptyVectorError`, `InvalidArgumentError` |

NaN goes last in both directions. `median` and `percentile` answer NaN if there is one in `v`.

**How `percentile` interpolates.** For $n$ sorted numbers, the position is $p = \frac{q}{100}(n - 1)$. When $p$ falls between two elements, the answer is on the straight line between them. With `[1, 2, 3, 4]` and $q = 25$: $p = 0.25 \times 3 = 0.75$, so the answer is three quarters of the way from 1 to 2, that is 1.75. This is NumPy's default.

```cpp
Vecd v{5, 1, 4};
std::cout << sorted(v) << " " << sorted(v, true) << "\n";     // [1, 4, 5] [5, 4, 1]
for (std::size_t i : argsort(v)) std::cout << i << " ";        // 1 2 0
std::cout << "\n" << percentile(Vecd{1, 2, 3, 4}, 25) << "\n";    // 1.75
```

## Running totals

| Call | Element `i` of the answer |
|---|---|
| `cumsum(v)` | `v[0] + ... + v[i]` |
| `cumprod(v)` | `v[0] * ... * v[i]` |
| `diff(v)` | `v[i + 1] - v[i]`; one element shorter than `v`, empty if `v` has fewer than 2 |

```cpp
Vecd c{1, 4, 9};
std::cout << cumsum(c) << " " << cumprod(c) << " " << diff(c) << "\n";   // [1, 5, 14] [1, 4, 36] [3, 5]
```

## Comparing

Each one gives a [`Mask`](mask.md), with one answer per element. `y` is a vector of the same size (otherwise `SizeMismatchError`) or a number.

| Call | True where |
|---|---|
| `less(x, y)`, `less_equal(x, y)` | `x[i] < y[i]`, `x[i] <= y[i]` |
| `greater(x, y)`, `greater_equal(x, y)` | `x[i] > y[i]`, `x[i] >= y[i]` |
| `equal(x, y)`, `not_equal(x, y)` | `x[i] == y[i]`, `x[i] != y[i]` |
| `isnan(v)`, `isfinite(v)` | `v[i]` is NaN; `v[i]` is neither NaN nor infinite |

There is no `v < 3` operator in C++ (there is one in Python). Call `isnan` as `yatrices::isnan(v)` if the compiler finds it ambiguous.

## Picking

| Call | Meaning | Throws |
|---|---|---|
| `where(m, a, b)` | `a[i]` where the mask is true, `b[i]` elsewhere; `a` or `b` can be a number, not both | `SizeMismatchError` |
| `select(v, m)` | the elements whose mask entry is true | `SizeMismatchError` |
| `assign_where(v, m, value)` | set those elements to `value`, in place | `SizeMismatchError` |
| `assign_where(v, m, values)` | the same with a vector holding one number per true entry | `SizeMismatchError` |
| `take(v, positions)` | the elements at these positions, repeats allowed | `IndexError` |
| `put(v, positions, value)`, `put(v, positions, values)` | write at these positions, in place; nothing is written if one is wrong | `IndexError`, `SizeMismatchError` |
| `find(v, x)` | the first position of `x`, or `npos` | |
| `contains(v, x)`, `count(v, x)` | whether `x` appears; how many times | |

`positions` is a `std::vector<std::size_t>`. A 2-D mask throws `InvalidArgumentError`. `find`, `contains` and `count` compare exactly, so `0.1 + 0.2` is not found in `[0.3]`.

```cpp
Vecd d{5, 1, 4};
Mask big = greater(d, 2);
std::cout << big << " " << select(d, big) << "\n";    // [True, False, True] [5, 4]
std::cout << where(big, d, 0) << "\n";                // [5, 0, 4]
assign_where(d, big, 9);
std::cout << d << " " << take(d, {2, 1}) << "\n";     // [9, 1, 9] [9, 1]
std::cout << (find(d, 7) == npos) << "\n";            // 1
```

## Element by element

`y` is a vector of the same size, or a number unless stated.

| Call | Element `i` |
|---|---|
| `divide(x, y)` | `x[i] / y[i]` (two vectors only; for a number, write `x / k`) |
| `k / v` | `k / v[i]` |
| `maximum(x, y)`, `minimum(x, y)` | the larger or smaller of the two; NaN if either is NaN |
| `floor_divide(x, y)` | $\lfloor x_i / y_i \rfloor$: the quotient rounded **down**, like Python's `//` |
| `mod(x, y)` | the remainder, with the sign of `y`, like Python's `%`; NaN if `y[i]` is 0 |

C++'s own `%` and `std::fmod` give the sign of the first number instead: `std::fmod(-7, 3)` is -1.

```cpp
Vecd m{-7, 7};
std::cout << floor_divide(m, 3) << " " << mod(m, 3) << "\n";     // [-3, 2] [2, 1]
std::cout << maximum(m, 0) << " " << 14 / m << "\n";             // [0, 7] [-2, 2]
```

## Functions

| Call | Each element becomes |
|---|---|
| `sin(v)`, `cos(v)`, `tan(v)` | the trigonometric function, angles in radians |
| `tanh(v)` | the hyperbolic tangent, from -1 to 1 |
| `floor(v)`, `ceil(v)` | rounded down, rounded up |
| `round(v, decimals = 0)` | rounded to `decimals` digits after the point; a negative value rounds to tens, hundreds, ... |
| `relu(v)` | `max(v[i], 0)`; NaN stays NaN |

`round` sends halves **away from zero**: 0.5 gives 1 and 2.5 gives 3. NumPy sends them to the nearest even number, so it gives 0 and 2.

```cpp
std::cout << round(Vecd{0.5, 2.5, -0.5}) << "\n";          // [1, 3, -1]
std::cout << round(Vecd{3.14159}, 2) << "\n";              // [3.14]
std::cout << relu(Vecd{-2, 3}) << "\n";                    // [0, 3]
```
