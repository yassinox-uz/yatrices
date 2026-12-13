#pragma once


#include "yatrices/matrix.hpp"
#include "yatrices/vector.hpp"

namespace yatrices {

template <Scalar T>
[[nodiscard]] Vec<T> matvec(const Matrix<T>& A, const Vec<T>& x);

template <Scalar T>
[[nodiscard]] Vec<T> matvec_transposed(const Matrix<T>& A, const Vec<T>& x);

template <Scalar T>
void gemv(non_deduced_t<T> alpha, const Matrix<T>& A, const Vec<T>& x, non_deduced_t<T> beta,
          Vec<T>& y);

template <Scalar T>
[[nodiscard]] Matrix<T> matmul(const Matrix<T>& A, const Matrix<T>& B);

template <Scalar T>
[[nodiscard]] Matrix<T> matmul_naive(const Matrix<T>& A, const Matrix<T>& B);

template <Scalar T>
[[nodiscard]] Matrix<T> outer(const Vec<T>& u, const Vec<T>& v);

template <Scalar T>
[[nodiscard]] Matrix<T> gram(const Matrix<T>& A);

template <Scalar T>
[[nodiscard]] Matrix<T> matrix_power(const Matrix<T>& A, unsigned k);

template <Scalar T>
[[nodiscard]] inline Vec<T> operator*(const Matrix<T>& A, const Vec<T>& x) { return matvec(A, x); }

template <Scalar T>
[[nodiscard]] inline Matrix<T> operator*(const Matrix<T>& A, const Matrix<T>& B) { return matmul(A, B); }

}
