# Mask

[Back to the index](../README.md)

One `True` or `False` per element of a vector (1-D) or a matrix (2-D). Comparisons make them, and you use them to pick, replace or count elements.

## Making one

| Call | Gives |
|---|---|
| `v > 3`, `v <= w`, `A < 0` | the comparison, element by element |
| `yt.equal(x, y)`, `yt.isnan(x)`, ... | see [Functions](functions.md#comparing) |
| `yt.Mask([True, False])` | a 1-D mask |
| `yt.Mask([[True, False], [False, False]])` | a 2-D mask; `RaggedRowsError` if the rows have different lengths |

## Reading it

| Name | Gives |
|---|---|
| `m.shape`, `m.ndim` | `(n,)` or (rows, columns); 1 or 2 (no brackets) |
| `m.size()`, `len(m)` | the number of answers; the number of rows for `len` of a 2-D mask |
| `m.any()`, `m.all()` | at least one is `True`; every one is (also for an empty mask) |
| `m.count()` | how many are `True` |
| `m.indices()` | their positions, counted row after row in 2-D |
| `m[i]`, `m[i, j]` | one answer; `yt.IndexError` past the end |
| `m.tolist()`, `for b in m` | plain booleans (lists of them in 2-D) |

A mask cannot be changed: `m[0] = True` raises `TypeError`.

## Combining

| Operator | `True` where |
|---|---|
| `a & b` | both are |
| `a \| b` | at least one is |
| `a ^ b` | exactly one is |
| `~a` | `a` is `False` |
| `a == b`, `a != b` | (one `bool`) same shape and same answers, or not |

Two 1-D masks of different sizes raise `SizeMismatchError`, other differences of shape raise `ShapeMismatchError`. Put brackets around each comparison, because `&` binds more tightly than `>`: `(v > 2) & (v < 8)`.

Never use `and`, `or`, `not` or `if` directly on a mask: see [the `if` trap](../README.md#what-differs-from-numpy).

## Using it

| Expression | Effect | Raises |
|---|---|---|
| `v[m]`, `A[m]`, `yt.select(x, m)` | the elements where `m` is `True`, in a `Vec` | see below |
| `v[m] = 0`, `A[m] = 0` | replace them by one number | |
| `v[m] = yt.Vec([...])` | replace them by one value each | `SizeMismatchError` |
| `yt.where(m, a, b)` | `a` where `True`, `b` elsewhere | |

The mask must have the shape of the object. On a vector, a wrong size raises `SizeMismatchError` and a 2-D mask `InvalidArgumentError`; on a matrix, everything raises `ShapeMismatchError`.

```python
v = yt.Vec([1, 5, 9])
m = (v > 2) & (v < 8)
print(m, m.count(), m.indices())      # Mask([False, True, False]) 1 [1]
print(v[m], v[~m])                    # [5] [1, 9]
print(yt.where(m, v, 0))              # [0, 5, 0]
```
