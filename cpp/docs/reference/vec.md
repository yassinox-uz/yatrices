# Vec and VecView

Header: `yatrices/vector.hpp`. [Back to the index](../../README.md)

A `Vec<T>` is a row of numbers side by side in memory, starting at an address that is a multiple of 64 bytes (`Vec<T>::alignment`) so that SIMD instructions can read it quickly. It can grow, like `std::vector`.

Contents: [construction](#construction) · [reading and writing](#reading-and-writing) · [arithmetic](#arithmetic) · [products and norms](#products-and-norms) · [reductions](#reductions) · [growing and shrinking](#growing-and-shrinking) · [slices](#slices-copies) · [views](#views-vecview) · [geometry](#geometry) · [element-wise maths](#element-wise-maths) · [softmax family](#softmax-family) · [comparing floats](#comparing-floats) · [printing](#printing)

## Construction

| Call | Gives | Throws |
|---|---|---|
| `Vecd()` | an empty vector, no memory allocated | |
| `Vecd(n)`, `Vecd::zeros(n)` | `n` zeros | |
| `Vecd(n, value)`, `Vecd::full(n, value)` | `n` copies of `value` | |
| `Vecd{1, 2, 3}` | these numbers | |
| `Vecd(n, uninitialised)` | `n` numbers with **unknown** values; write every one before reading it | |
| `Vecd(first, last)` | a copy of the numbers between two iterators | |
| `Vecd::from_range(r)` | a copy of any range, such as a `std::vector<int>` | |
| `Vecd::ones(n)` | `n` ones | |
| `Vecd::unit(n, k)` | zeros with a 1 at index `k` | `IndexError` if `k >= n` |
| `Vecd::linspace(a, b, n)` | `n` evenly spaced numbers, `a` and `b` both included; only `a` if `n` is 1 | |
| `Vecd::arange(start, stop, step = 1)` | `start`, `start + step`, ... stopping before `stop`; empty if it never gets there | `InvalidArgumentError` if `step` is 0 or an argument is NaN or infinite |
| `Vecd::random(n, seed, low = 0, high = 1)` | uniform random numbers in `[low, high)`; the same seed gives the same numbers with the same compiler | `InvalidArgumentError` unless `low < high` and both are finite |

Any of these throws `AllocationSizeError` for an absurd size and `OutOfMemoryError` when memory runs out.

```cpp
std::cout << Vecd::linspace(0, 1, 5) << "\n";     // [0, 0.25, 0.5, 0.75, 1]
std::cout << Vecd::arange(5, 0, -2) << "\n";      // [5, 3, 1]
std::cout << Vecd::unit(3, 1) << "\n";            // [0, 1, 0]
std::vector<int> ints{4, 5, 6};
std::cout << Vecd::from_range(ints) << "\n";      // [4, 5, 6]
```

Copying a `Vec` copies its numbers. Moving one (`Vecd b = std::move(a);`) hands over the memory and leaves `a` empty. `a.swap(b)` exchanges two vectors without copying.

## Reading and writing

| Call | Meaning |
|---|---|
| `v[i]` | element `i`, **unchecked** (see [debug mode](errors_io_version.md#debug-mode)) |
| `v.at(i)` | element `i`, checked: throws `IndexError` |
| `v.size()`, `v.empty()` | number of elements; whether there are none |
| `v.data()` | pointer to the first number (`nullptr` if nothing was allocated) |
| `v.begin()`, `v.end()` | for `for (double x : v)` and the standard algorithms |
| `v.fill(value)` | set every element |
| `v.apply(f)` | replace each `x` by `f(x)`, in place; returns `v`, so calls chain |
| `v.cast<float>()`, `v.cast<double>()` | a converted copy |
| `v.to_std_vector()` | a `std::vector<T>` copy |

```cpp
Vecd v{1, 2, 3};
v[0] = 10;
v.apply([](double x) { return x * x; });
std::cout << v << "\n";      // [100, 4, 9]
try {
    v.at(3) = 0;
} catch (const IndexError& e) {
    std::cout << e.index() << " is past a vector of size " << e.size() << "\n";   // 3 is past a vector of size 3
}
```

## Arithmetic

`v` and `w` are vectors of the same size, `k` is a number.

| New vector | In place | Meaning |
|---|---|---|
| `v + w`, `v - w` | `v += w`, `v -= w` | element by element |
| `-v` | | every sign flipped |
| `v * k`, `k * v`, `v / k` | `v *= k`, `v /= k`, `v.scale(k)` | every element times or divided by `k` |
| `v + k`, `k + v`, `v - k`, `k - v` | `v += k`, `v -= k` | `k` added to or subtracted from every element |
| `k / v` | | `k / v[i]`; declared in [`vec_tools.hpp`](vec_tools.md#element-by-element) |
| `hadamard(v, w)` | `v *= w` | `v[i] * w[i]` |
| [`divide(v, w)`](vec_tools.md#element-by-element) | `v /= w` | `v[i] / w[i]` |
| `lincomb(a, u, b, v)` | `v.axpy(k, w)` | `a * u + b * v` in one pass; `v += k * w` |

Two different sizes throw `SizeMismatchError`. Dividing by 0 does not throw: floats give `inf` or NaN.

Chains such as `a + b + c` reuse the memory of the temporary result instead of allocating again.

```cpp
Vecd u{1, 2}, w{10, 20};
std::cout << 2 * u + w << "\n";               // [12, 24]
std::cout << 1 - u << "\n";                   // [0, -1]
std::cout << lincomb(3, u, -1, w) << "\n";    // [-7, -14]
w.axpy(0.5, u);
std::cout << w << "\n";                       // [10.5, 21]
```

## Products and norms

In the formulas, $n$ is the size, and $x_i$ and $y_i$ are element $i$ of $\mathbf{x}$ and $\mathbf{y}$.

| Call | Formula | Throws |
|---|---|---|
| `x.dot(y)` | $\sum_{i=0}^{n-1} x_i y_i$ | `SizeMismatchError` |
| `x.norm1()` | $\sum_i \lvert x_i \rvert$ | |
| `x.norm2()` | $\sqrt{\sum_i x_i^2}$, the length | |
| `x.norm_inf()` | $\max_i \lvert x_i \rvert$ | |
| `x.normalise()` | divides by `norm2()`, in place | `ZeroVectorError` on zeros |
| `x.normalised()` | the same, as a copy | `ZeroVectorError` on zeros |

$\sum$ means "add up for every $i$", and $\lvert x \rvert$ is the absolute value.

`norm2` is safe for huge numbers. Squaring `1e200` gives `1e400`, which is larger than any `double`, so when the plain sum of squares overflows (or is nearly 0) the engine divides everything by the largest element first.

```cpp
Vecd x{3, -4};
std::cout << x.norm1() << " " << x.norm2() << " " << x.norm_inf() << "\n";   // 7 5 4
std::cout << Vecd{3e200, 4e200}.norm2() << "\n";                             // 5e+200
std::cout << x.normalised() << "\n";                                        // [0.6, -0.8]
```

## Reductions

A reduction turns the whole vector into one answer.

| Call | Gives | On an empty vector |
|---|---|---|
| `sum()` | the total | 0 |
| `prod()` | the product | 1 |
| `mean()` | the average | throws `EmptyVectorError` |
| `min()`, `max()` | smallest, largest; NaN if there is a NaN | throws `EmptyVectorError` |
| `argmin()`, `argmax()` | the position of it: the first one if there are ties, the first NaN if there is one | throws `EmptyVectorError` |
| `variance(sample = true)` | see below | throws `EmptyVectorError` |
| `stddev(sample = true)` | square root of the variance | throws `EmptyVectorError` |
| `count_nonzero(tol = 0)` | how many elements have $\lvert x_i \rvert$ > `tol` | 0 |
| `has_nan()` | whether any element is NaN | `false` |
| `all_finite()` | `false` if anything is NaN or infinite | `true` |

The variance is the average squared distance to the mean $\bar{x}$:

$$\text{variance} = \frac{1}{d}\sum_{i=0}^{n-1}(x_i - \bar{x})^2$$

where $d$ is $n - 1$ with `sample = true` and $n$ with `sample = false`.

Use `sample = true` when your numbers are a sample of something larger, `false` when they are everything there is. NumPy's default is the second. With `sample = true` and a single element, $d$ would be 0, so the call throws `WrongSizeError`.

```cpp
Vecd s{2, 4, 9};
std::cout << s.mean() << " " << s.variance() << " " << s.argmax() << "\n";   // 5 13 2
std::cout << s.count_nonzero(3) << "\n";                                    // 2
```

## Growing and shrinking

The **size** is how many numbers there are; the **capacity** is how many fit before new memory is needed. When it runs out, the capacity at least doubles (and is never below 8), so a long run of `push_back` rarely copies.

| Call | Effect | Throws |
|---|---|---|
| `capacity()` | how many numbers fit now | |
| `reserve(n)` | make room for `n` numbers in advance | |
| `resize(n, value = 0)` | cut, or extend with `value` | |
| `push_back(x)` | add `x` at the end | |
| `pop_back()` | remove the last element | `EmptyVectorError` |
| `append(w)` | add all of `w` at the end (`v.append(v)` works) | |
| `insert(i, x)`, `insert(i, w)` | put a number or a vector before position `i`; `i` may equal `size()` | `IndexError` |
| `erase(i)` | remove element `i` | `IndexError` |
| `erase(first, last)` | remove `first` to `last - 1` | `InvalidArgumentError` |
| `clear()` | size 0, memory kept | |
| `shrink_to_fit()` | give back the unused memory | |
| `concat(a, b)` | a new vector: `a`, then `b` | |

```cpp
Vecd g;
g.push_back(1);
g.append(Vecd{4, 5});
g.insert(1, Vecd{2, 3});
std::cout << g << " " << g.capacity() << "\n";   // [1, 2, 3, 4, 5] 8
g.erase(0, 2);
std::cout << g << "\n";                          // [3, 4, 5]
```

`insert` and `erase` shift everything after position `i`, so they are slow at the start of a long vector.

## Slices (copies)

| Call | Gives | Throws `InvalidArgumentError` |
|---|---|---|
| `slice(first, last, step = 1)` | elements `first`, `first + step`, ... before `last` | if `last > size()`, `first > last` or `step` is 0 |
| `head(n)`, `tail(n)` | the first or last `n` elements | if `n > size()` |
| `reversed()` | the elements backwards | |
| `reverse()` | the same, in place; returns nothing | |

```cpp
Vecd r = Vecd::arange(0, 6);
std::cout << r.slice(1, 6, 2) << " " << r.tail(2) << "\n";   // [1, 3, 5] [4, 5]
```

## Views (VecView)

A `VecView<T>` is a pointer and a size: 16 bytes, no numbers of its own. Writing through it changes the owner. `VecView<const T>` can only read, and a `Vec` converts to it by itself.

| How to get one | Covers |
|---|---|
| `v.view()` | the whole vector |
| `v.view(first, last)` | elements `first` to `last - 1`; throws `InvalidArgumentError` |
| `A.row(i)` | row `i` of a [matrix](matrix.md#rows-columns-and-blocks) |
| `w.subview(first, last)` | part of another view |

| Works on every view | Needs a writable view |
|---|---|
| `size`, `empty`, `[i]`, `at(i)`, `data`, `begin`, `end` | `fill(value)`, `scale(k)` |
| `sum()`, `dot(other)`, `norm2()` | `assign(source)`: copy the numbers in |
| `subview(first, last)`, `to_vec()` (an independent copy) | `axpy(k, x)`, `+=`, `-=` |

`assign`, `axpy`, `+=` and `-=` throw `SizeMismatchError` when the sizes differ, and they give the right answer even when the two views overlap.

```cpp
Vecd owner{1, 2, 3, 4};
VecView<double> window = owner.view(1, 3);
window.scale(10);
std::cout << owner << " " << window.sum() << "\n";   // [1, 20, 30, 4] 50
```

A view does not keep its owner alive. Never return a view of a local `Vec` from a function.

## Geometry

| Call | Gives | Throws |
|---|---|---|
| `cross(x, y)` | the cross product, a vector perpendicular to both | `WrongSizeError` unless both have size 3 |
| `angle(x, y)` | the angle in radians, $\arccos\dfrac{\mathbf{x}\cdot\mathbf{y}}{\lVert\mathbf{x}\rVert\lVert\mathbf{y}\rVert}$ | `SizeMismatchError`, `ZeroVectorError` |
| `cosine_similarity(u, v)` | the cosine of that angle, from -1 to 1 | same |
| `project(v, onto)` | the part of `v` along `onto`, $\dfrac{\mathbf{v}\cdot\mathbf{o}}{\mathbf{o}\cdot\mathbf{o}}\mathbf{o}$ | same, if `onto` is zero |
| `lerp(u, v, t)` | $(1-t)\mathbf{u} + t\mathbf{v}$ | `SizeMismatchError` |
| `distance(x, y)` | `(x - y).norm2()`, without building `x - y` | `SizeMismatchError` |
| `distance1(x, y)`, `distance_inf(x, y)` | the same with `norm1` and `norm_inf` | `SizeMismatchError` |

Here $\cdot$ is the dot product, $\lVert\mathbf{x}\rVert$ is `x.norm2()`, $\mathbf{o}$ stands for `onto`, and $t$ is the fraction of the way from $\mathbf{u}$ ($t=0$) to $\mathbf{v}$ ($t=1$).

```cpp
std::cout << cross(Vecd{1, 0, 0}, Vecd{0, 1, 0}) << "\n";     // [0, 0, 1]
std::cout << project(Vecd{3, 4}, Vecd{2, 0}) << "\n";         // [3, 0]
std::cout << lerp(Vecd{0, 0}, Vecd{10, 20}, 0.5) << "\n";     // [5, 10]
std::cout << distance(Vecd{0, 0}, Vecd{3, 4}) << "\n";        // 5
```

## Element-wise maths

Each one returns a new vector of the same size.

| Call | Each element becomes |
|---|---|
| `abs(v)`, `square(v)` | $\lvert v_i \rvert$, $v_i^2$ |
| `sqrt(v)` | $\sqrt{v_i}$; NaN for negatives |
| `exp(v)` | $e^{v_i}$, with $e \approx 2.718$ |
| `log(v)` | the natural logarithm; `-inf` for 0, NaN for negatives |
| `pow(v, p)` | $v_i^{p}$ |
| `clip(v, low, high)` | $v_i$ forced into `[low, high]`; throws `InvalidArgumentError` if `low > high` |
| `sign(v)` | -1, 0 or 1; NaN stays NaN |

`sin`, `floor`, `round`, `relu` and others are in [Vector tools](vec_tools.md#functions).

```cpp
std::cout << clip(Vecd{-5, 0.5, 9}, 0, 1) << "\n";     // [0, 0.5, 1]
std::cout << pow(Vecd{1, 2, 3}, 3) << "\n";            // [1, 8, 27]
```

## Softmax family

Used in machine learning to turn scores into probabilities. $v_i$ is a score and $m$ is the largest one.

| Call | Formula |
|---|---|
| `softmax(v)` | $p_i = \dfrac{e^{v_i}}{\sum_j e^{v_j}}$: positive numbers that add up to 1 |
| `logsumexp(v)` | $\log\sum_j e^{v_j}$, one number |
| `log_softmax(v)` | $\log p_i = v_i - \text{logsumexp}(\mathbf{v})$ |
| `sigmoid(v)` | $\dfrac{1}{1 + e^{-v_i}}$, from 0 to 1 |

$e^{1000}$ overflows a `double`, so the engine computes $e^{v_i - m}$ instead. The largest exponent is then 0, and the answer is mathematically the same because the factor $e^{m}$ cancels out.

Special cases: a NaN anywhere gives NaN everywhere; `softmax` of an empty vector is empty, `logsumexp` of one is `-inf`; if some scores are `+inf`, `softmax` shares the 1 between them.

```cpp
std::cout << softmax(Vecd{1000, 1000}) << "\n";     // [0.5, 0.5]
std::cout << sigmoid(Vecd{-1000, 0}) << "\n";       // [0, 0.5]
```

## Comparing floats

| Call | Answer |
|---|---|
| `x == y`, `x != y` | one `bool`: same size and exactly the same numbers (NaN never equals NaN) |
| `allclose(x, y, rtol, atol)` | one `bool`: same size and every pair close; different sizes give `false`, not an error |
| `approx_equal(a, b, rtol, atol)` | the same test for two plain numbers |
| `default_tolerance<T>()` | the default `rtol` and `atol`: 1000 times the machine epsilon, about 2.2e-13 for `double` and 1.2e-4 for `float` |

Two numbers $a$ and $b$ are close when

$$\lvert a - b \rvert \le \max\bigl(\text{atol}, \text{rtol}\times\max(\lvert a \rvert, \lvert b \rvert)\bigr)$$

where `rtol` is the relative tolerance (for ordinary numbers) and `atol` the absolute one (for numbers near 0). For one answer per element, use [`equal`](vec_tools.md#comparing).

```cpp
std::cout << std::boolalpha;
std::cout << (0.1 + 0.2 == 0.3) << " " << approx_equal(0.1 + 0.2, 0.3) << "\n";   // false true
```

## Printing

`std::cout << v` prints `[1, 2, 3]`. `to_string(v, digits)` returns the same text; `digits` is the number of significant digits, 15 for `double` and 6 for `float` by default. Because of that rounding, two vectors can print the same and still not be `==`.

```cpp
std::cout << to_string(Vecd{1.0 / 3}, 3) << "\n";    // [0.333]
```
