# NumPy, files and errors

[Back to the index](../README.md)

## NumPy

yatricespy does not need NumPy, but the two work together.

| You want | Write | Memory |
|---|---|---|
| a NumPy array from `v`, `A` or a view | `np.asarray(v)` | **shared**: changing one changes the other |
| an independent one | `np.array(v)` | copied |
| another type | `np.asarray(v, dtype=np.float32)` | copied if the type differs |
| a NumPy bool array from a mask | `np.asarray(m)` | shared |
| a `Vec` or a `Matrix` from an array | `yt.Vec(a)`, `yt.Matrix(a)` | copied |

NumPy functions accept our objects directly and return NumPy arrays: `np.sin(v)` is an array, `yt.sin(v)` is a `Vec`. In the same way, `v + a` with an array `a` gives an array.

```python
import numpy as np

v = yt.Vec([1, 2, 3])
shared = np.asarray(v)
shared[0] = 100
print(v)                                # [100, 2, 3]
print(yt.Matrix(np.eye(2)))             # [[1, 0],
                                        #  [0, 1]]
```

## Copying and pickle

`copy.copy`, `copy.deepcopy` and `pickle` work on `Vec`, `Vecf`, `Matrix` and `Matrixf`; `pickle` works on `Mask` too. Never unpickle a file from someone you do not trust: that is a rule of Python's `pickle`, not of this library.

## CSV files

| Call | Effect |
|---|---|
| `yt.save_csv(x, path)` | write a vector (one number per line) or a matrix (one row per line, with commas) |
| `yt.load_vec_csv(path)` | read a `Vec` |
| `yt.load_matrix_csv(path)` | read a `Matrix` |

`path` must be a `str`: for a `pathlib.Path`, write `str(path)`. Saving replaces an existing file. The numbers come back **exactly** the same. The two `load` functions always give 64-bit objects.

Blank lines are skipped. A header line, text that is not a number, or rows of different lengths raise `FileError`, with the line number in the message.

```python
A = yt.Matrix([[0.1, 2], [3, 4]])
yt.save_csv(A, "a.csv")
print(yt.load_matrix_csv("a.csv") == A)      # True
```

## Version

`yt.version()` and `yt.__version__` both give the version of the engine, `"0.0.8"`.

## Errors

Every error of the engine derives from `yt.YatricesError` **and** from a built-in Python error, so you can catch either.

| Error | Also a | Raised when |
|---|---|---|
| `yt.IndexError` | `IndexError` | an index is out of range |
| `yt.SizeMismatchError` | `ValueError` | two sizes should match and do not |
| `yt.ShapeMismatchError` | `ValueError` | two matrix shapes do not fit the operation |
| `yt.WrongSizeError` | `ValueError` | one precise size was needed (`cross`, `set_row`, a sample variance) |
| `yt.NotSquareError` | `ValueError` | a square matrix was needed |
| `yt.RaggedRowsError` | `ValueError` | the rows given have different lengths |
| `yt.EmptyVectorError`, `yt.EmptyMatrixError` | `ValueError` | the question has no answer for an empty object (`mean`, `min`, ...) |
| `yt.ZeroVectorError` | `ValueError` | a vector of zeros has no direction |
| `yt.InvalidArgumentError` | `ValueError` | a value that makes no sense: a step of 0, `low > high`, an unknown dtype |
| `yt.AllocationSizeError` | `ValueError` | a size too large to exist |
| `yt.OutOfMemoryError` | `MemoryError` | there is not enough memory |
| `yt.FileError` | `OSError` | a CSV file cannot be opened, read or written |

Passing the wrong **type** of argument (a list instead of a `Vec`, a `Vecf` with a `Vec`, a negative size) raises Python's plain `TypeError`, which is not a `YatricesError`. The message lists the types that are accepted.

```python
try:
    yt.Vec([1, 2]) + yt.Vec([1, 2, 3])
except yt.YatricesError as e:
    print(type(e).__name__, isinstance(e, ValueError))      # SizeMismatchError True
```
