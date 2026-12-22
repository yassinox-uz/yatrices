#pragma once

// Everyday tools for Matrix:
//   joining    hstack, vstack, hsplit, vsplit
//   element    abs, sqrt, exp, log, square, pow, clip, sign, sigmoid, sin, cos, tanh,
//              relu, floor, ceil, round, divide, maximum, minimum, A + k, k - A, k / A
//   rows       softmax_rows, log_softmax_rows, normalise_rows, normalise_cols
//   sizes      norm_fro, norm1, norm_inf, row_norms, col_norms
//   comparing  less, greater, equal, ... (each gives a 2-D Mask), isnan, isfinite
//   picking    where, select, assign_where

#include <cstddef>
#include <utility>
#include <vector>

#include "yatrices/mask.hpp"
#include "yatrices/matrix.hpp"
#include "yatrices/vec_tools.hpp"
#include "yatrices/vector.hpp"

namespace yatrices {

// ---- Joining and splitting ----------------------------------------------------------------
// Side by side: every matrix must have the same number of rows.
template <Scalar T> [[nodiscard]] Matrix<T> hstack(const std::vector<Matrix<T>>& parts);
// One under the other: every matrix must have the same number of columns.
template <Scalar T> [[nodiscard]] Matrix<T> vstack(const std::vector<Matrix<T>>& parts);
// Columns 0 to j - 1 on the left, j to the end on the right.
template <Scalar T>
[[nodiscard]] std::pair<Matrix<T>, Matrix<T>> hsplit(const Matrix<T>& A, std::size_t j);
// Rows 0 to i - 1 on top, i to the end below.
template <Scalar T>
[[nodiscard]] std::pair<Matrix<T>, Matrix<T>> vsplit(const Matrix<T>& A, std::size_t i);

// ---- Element by element ---------------------------------------------------------------------
template <Scalar T> [[nodiscard]] Matrix<T> abs(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> sqrt(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> exp(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> log(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> square(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> pow(const Matrix<T>& A, non_deduced_t<T> p);
template <Scalar T>
[[nodiscard]] Matrix<T> clip(const Matrix<T>& A, non_deduced_t<T> low, non_deduced_t<T> high);
template <Scalar T> [[nodiscard]] Matrix<T> sign(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> sigmoid(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> sin(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> cos(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> tanh(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> relu(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> floor(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> ceil(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> round(const Matrix<T>& A, int decimals = 0);

template <Scalar T> [[nodiscard]] Matrix<T> divide(const Matrix<T>& A, const Matrix<T>& B);
template <Scalar T> [[nodiscard]] Matrix<T> maximum(const Matrix<T>& A, const Matrix<T>& B);
template <Scalar T> [[nodiscard]] Matrix<T> minimum(const Matrix<T>& A, const Matrix<T>& B);

template <Scalar T> [[nodiscard]] Matrix<T> operator+(const Matrix<T>& A, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Matrix<T> operator+(non_deduced_t<T> k, const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> operator-(const Matrix<T>& A, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Matrix<T> operator-(non_deduced_t<T> k, const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> operator/(non_deduced_t<T> k, const Matrix<T>& A);

// ---- Row by row --------------------------------------------------------------------------
template <Scalar T> [[nodiscard]] Matrix<T> softmax_rows(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Matrix<T> log_softmax_rows(const Matrix<T>& A);
// Divide every row (column) by its Euclidean length, in place. Rows of zeros stay zeros.
template <Scalar T> void normalise_rows(Matrix<T>& A);
template <Scalar T> void normalise_cols(Matrix<T>& A);

// ---- Sizes -------------------------------------------------------------------------------
// Square root of the sum of every element squared.
template <Scalar T> [[nodiscard]] T norm_fro(const Matrix<T>& A);
// Largest column sum of |a_ij|.
template <Scalar T> [[nodiscard]] T norm1(const Matrix<T>& A);
// Largest row sum of |a_ij|.
template <Scalar T> [[nodiscard]] T norm_inf(const Matrix<T>& A);
// Euclidean length of every row (size rows) or every column (size cols).
template <Scalar T> [[nodiscard]] Vec<T> row_norms(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Vec<T> col_norms(const Matrix<T>& A);

// ---- Comparing ---------------------------------------------------------------------------
template <Scalar T> [[nodiscard]] Mask less(const Matrix<T>& A, const Matrix<T>& B);
template <Scalar T> [[nodiscard]] Mask less_equal(const Matrix<T>& A, const Matrix<T>& B);
template <Scalar T> [[nodiscard]] Mask greater(const Matrix<T>& A, const Matrix<T>& B);
template <Scalar T> [[nodiscard]] Mask greater_equal(const Matrix<T>& A, const Matrix<T>& B);
template <Scalar T> [[nodiscard]] Mask equal(const Matrix<T>& A, const Matrix<T>& B);
template <Scalar T> [[nodiscard]] Mask not_equal(const Matrix<T>& A, const Matrix<T>& B);
template <Scalar T> [[nodiscard]] Mask less(const Matrix<T>& A, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask less_equal(const Matrix<T>& A, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask greater(const Matrix<T>& A, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask greater_equal(const Matrix<T>& A, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask equal(const Matrix<T>& A, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask not_equal(const Matrix<T>& A, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask isnan(const Matrix<T>& A);
template <Scalar T> [[nodiscard]] Mask isfinite(const Matrix<T>& A);

// ---- Picking -----------------------------------------------------------------------------
template <Scalar T>
[[nodiscard]] Matrix<T> where(const Mask& m, const Matrix<T>& A, const Matrix<T>& B);
template <Scalar T>
[[nodiscard]] Matrix<T> where(const Mask& m, const Matrix<T>& A, non_deduced_t<T> b);
// The elements whose mask entry is true, row after row, as a vector (NumPy's A[m]).
template <Scalar T> [[nodiscard]] Vec<T> select(const Matrix<T>& A, const Mask& m);
// A[m] = value.
template <Scalar T> void assign_where(Matrix<T>& A, const Mask& m, non_deduced_t<T> value);

}
