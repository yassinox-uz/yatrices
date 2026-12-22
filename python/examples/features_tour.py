"""A tour of what the features update added to yatricespy. Run it with: python python/examples/features_tour.py"""
import os
import pickle
import tempfile

import numpy as np

import yatricespy as yt

print("yatricespy", yt.__version__)

print("\n1. Masks: one true/false answer per element")
temps = yt.Vec([21.5, 19.0, float("nan"), 30.2, 0.0, 25.1, 17.8])
print("temps          =", temps)
print("temps > 20     =", temps > 20)
print("isnan(temps)   =", yt.isnan(temps))
print("temps == 0 gives one bool:", temps == 0, "; yt.equal gives one answer per element:", yt.equal(temps, 0))
broken = yt.isnan(temps) | yt.equal(temps, 0)
print("broken         =", broken, " count =", broken.count(), " any =", broken.any())

print("\n2. Indexing with masks and lists, for reading and for writing")
print("temps[temps > 20] =", temps[temps > 20])
print("temps[[0, 3, -1]] =", temps[[0, 3, -1]])
temps[broken] = 20.0
print("broken -> 20.0    =", temps)
temps[temps > 28] = 28
print("capped at 28      =", temps)
print("where(temps > 20, temps, 0) =", yt.where(temps > 20, temps, 0.0))

print("\n3. Sorting, searching and summarising")
print("sort      =", yt.sort(temps))
print("argsort   =", yt.argsort(temps))
print("cumsum    =", yt.cumsum(temps))
print("diff      =", yt.diff(temps))
print("median    =", yt.median(temps), " 75th percentile =", yt.percentile(temps, 75))
print("unique    =", yt.unique(yt.Vec([3, 1, 3, 2, 1])))
print("find(25.1) =", yt.find(temps, 25.1), " find(99) =", yt.find(temps, 99), " 25.1 in temps:", 25.1 in temps)
print("round(v, 1) =", round(temps, 1), " format:", f"{temps[0]:.3f}")

print("\n4. A matrix you can slice, edit, stack and split")
A = yt.Matrix([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
print("A[:, 1]     =", A[:, 1])
print("A[0:2, 1:3] =", A[0:2, 1:3].tolist())
print("A[::-1, 0]  =", A[::-1, 0])
A[1, :] = 0
A[:, 3] = yt.Vec([-1, -2, -3])
print("after A[1, :] = 0 and A[:, 3] = [-1, -2, -3]:", A.tolist())
wide = yt.hstack([A, A])
print("hstack shape =", wide.shape, " vstack shape =", yt.vstack([A, A]).shape)
left, right = yt.hsplit(wide, 4)
print("hsplit back to A ?", left == A and right == A)
print("appended_row, then erased_col(0) -> shape", A.appended_row([7, 7, 7, 7]).erased_col(0).shape)
print("A itself is still", A.shape)

print("\n5. Statistics per row and per column")
X = yt.Matrix([[2.0, 4.0, 6.0], [1.0, 1.0, 4.0], [9.0, 3.0, 0.0]])
print("min_rows    =", X.min_rows(), " max_cols =", X.max_cols())
print("argmax_cols =", X.argmax_cols(), " argmax (row, col) =", X.argmax())
print("std_cols    =", X.std_cols())
print("row_norms   =", yt.row_norms(X), " norm_fro =", yt.norm_fro(X))
print("softmax_rows rows add up to 1:", yt.softmax_rows(X).sum_rows().tolist())
print("X > 3 has", (X > 3).count(), "True values; X * X + 1 =", (X * X + 1).tolist())

print("\n6. NumPy, pickle and CSV")
print("np.asarray(X).sum()   =", np.asarray(X).sum(), " same as X.sum():", X.sum())
print("np.array(v, float32)  =", np.array(temps, dtype=np.float32).dtype)
print("pickle round trip     =", pickle.loads(pickle.dumps(X)) == X)
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "X.csv")
    yt.save_csv(X, path)
    print("CSV round trip        =", yt.load_matrix_csv(path) == X)
    try:
        yt.load_matrix_csv(os.path.join(folder, "missing.csv"))
    except yt.FileError as e:
        print("Error:", e)
