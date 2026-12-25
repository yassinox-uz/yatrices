# Mask

Header: `yatrices/mask.hpp`, new in 0.0.8. [Back to the index](../../README.md)

A `Mask` holds one true/false answer per element of a `Vec` (1-D) or a `Matrix` (2-D). You usually get one from a comparison such as [`greater(v, 2)`](vec_tools.md#comparing), then use it to pick, replace or count elements.

## Making one

| Call | Gives |
|---|---|
| `Mask{true, false}` | these answers, 1-D |
| `Mask(n, value = false)` | `n` copies of `value`, 1-D |
| `Mask(rows, cols, value)` | a 2-D mask; `value` is **required** |

`Mask(2, 3)` compiles, but it means `Mask(2, true)`: a 1-D mask of two `true`.

## Reading and changing

| Call | Meaning |
|---|---|
| `size()`, `empty()` | number of answers; whether there are none |
| `ndim()` | 1 or 2 |
| `rows()`, `cols()` | the shape; a 1-D mask has `size()` rows and 1 column |
| `m[i]` | answer `i`, unchecked; for a 2-D mask, counted row after row |
| `m(i, j)` | row `i`, column `j`, unchecked |
| `m.at(i)` | answer `i`, checked: throws `IndexError` |
| `m.set(i, value)` | change answer `i`, unchecked (`m[i] = true` does not compile) |
| `m.data()` | pointer to the bytes, each 0 or 1 |
| `m.flip()` | turn every answer into its opposite, in place |
| `any()` | at least one is true |
| `all()` | every one is true (also for an empty mask) |
| `count()` | how many are true |
| `indices()` | the positions of the true ones, as a `std::vector<std::size_t>` |
| `a.same_shape(b)` | same number of dimensions, rows and columns |

`set`, `[]` and `()` are not covered by the [debug mode](errors_io_version.md#debug-mode).

## Combining

| Operator | True where | In place |
|---|---|---|
| `a & b` | both are true | `a &= b` |
| `a \| b` | at least one is true | `a \|= b` |
| `a ^ b` | exactly one is true | `a ^= b` |
| `~a` | `a` is false | `a.flip()` |
| `a == b` | (one `bool`) same shape and same answers | |

Two 1-D masks of different sizes throw `SizeMismatchError`; any other difference of shape throws `ShapeMismatchError`.

`std::cout << m` and `to_string(m)` write `True` and `False`.

```cpp
Vecd v{1, 5, 9};
Mask middle = greater(v, 2) & less(v, 8);
std::cout << middle << " " << middle.count() << "\n";    // [False, True, False] 1
std::cout << ~middle << "\n";                            // [True, False, True]
std::cout << select(v, middle) << "\n";                  // [5]
```
