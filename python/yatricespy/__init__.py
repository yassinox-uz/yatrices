"""yatricespy: Python front end of YatricesEngine.

Every function here runs in the C++ engine; Python only forwards the call.

    >>> import yatricespy as yt
    >>> x = yt.Vec([1, 2, 3])
    >>> y = yt.Vec([4, 5, 6])
    >>> x + y
    Vec([5, 7, 9])
    >>> x @ y
    32.0
    >>> A = yt.Matrix([[1, 2], [3, 4]])
    >>> A.T
    Matrix([[1, 3],
            [2, 4]])
"""
from ._yatricespy import (
    Matrix,
    Matrixf,
    Vec,
    Vecf,
    VecView,
    VecViewf,
    abs,
    add_to_rows,
    allclose,
    angle,
    approx_equal,
    centre_columns,
    clip,
    concat,
    cosine_similarity,
    cross,
    distance,
    distance1,
    distance_inf,
    exp,
    hadamard,
    lerp,
    lincomb,
    log,
    log_softmax,
    logsumexp,
    pow,
    project,
    sigmoid,
    sign,
    softmax,
    sqrt,
    square,
    subtract_from_rows,
    AllocationSizeError,
    EmptyMatrixError,
    EmptyVectorError,
    IndexError,
    InvalidArgumentError,
    NotSquareError,
    OutOfMemoryError,
    RaggedRowsError,
    ShapeMismatchError,
    SizeMismatchError,
    WrongSizeError,
    YatricesError,
    ZeroVectorError,
)

Vecd = Vec
Matrixd = Matrix

__version__ = "0.0.6"

# abs and pow are left out of __all__ on purpose: "from yatricespy import *"
# would otherwise hide Python's own abs() and pow(). Use yt.abs and yt.pow.
__all__ = [
    "Vec", "Vecd", "Vecf", "VecView", "VecViewf", "Matrix", "Matrixd", "Matrixf",
    "allclose", "angle", "approx_equal", "cross", "hadamard", "project",
    "distance", "distance1", "distance_inf", "cosine_similarity", "lincomb", "lerp",
    "concat", "sqrt", "exp", "log", "square", "clip", "sign",
    "logsumexp", "softmax", "log_softmax", "sigmoid",
    "add_to_rows", "subtract_from_rows", "centre_columns",
    "YatricesError", "SizeMismatchError", "EmptyVectorError",
    "WrongSizeError", "ZeroVectorError", "ShapeMismatchError", "NotSquareError",
    "RaggedRowsError", "EmptyMatrixError", "AllocationSizeError", "OutOfMemoryError",
    "InvalidArgumentError",
]
