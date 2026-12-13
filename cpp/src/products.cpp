#include "yatrices/products.hpp"

#include "yatrices/errors.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>

#include "internal.hpp"

namespace yatrices {
namespace {

using detail::for_each_block;
using detail::kColTile;
using detail::kTile;

template <Scalar T>
inline void axpy_serial(T* YATRICES_RESTRICT y, const T* YATRICES_RESTRICT x, T alpha,
                        std::size_t n) noexcept {
    auto body = [y, x, alpha](std::size_t j) { y[j] += alpha * x[j]; };
    detail::loop_range(0, n, body);
}

std::size_t saturating_work(std::size_t a, std::size_t b, std::size_t c) noexcept {
    constexpr std::size_t top = std::numeric_limits<std::size_t>::max();
    if (a == 0 || b == 0 || c == 0) return 0;
    if (a > top / b) return top;
    const std::size_t ab = a * b;
    if (ab > top / c) return top;
    return ab * c;
}

template <Scalar T>
void check_inner(const char* who, const Matrix<T>& A, const Matrix<T>& B) {
    if (A.cols() != B.rows()) {
        throw ShapeMismatchError(who, A.rows(), A.cols(), B.rows(), B.cols(),
                                 "the columns of the left matrix must equal the rows of the right");
    }
}

}

template <Scalar T>
Vec<T> matvec(const Matrix<T>& A, const Vec<T>& x) {
    if (A.cols() != x.size()) {
        throw ShapeMismatchError("matvec", A.rows(), A.cols(), x.size(), 1,
                                 "the vector needs one entry per column of the matrix");
    }
    const std::size_t m = A.rows();
    const std::size_t n = A.cols();
    if (n == 0) return Vec<T>(m);
    Vec<T> y(m, uninitialised);
    T* out = y.data();
    const T* xs = x.data();
    for_each_block(m, A.size(), [&A, out, xs, n](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) out[i] = detail::dot_kernel(A.row_data(i), xs, n);
    });
    return y;
}

template <Scalar T>
Vec<T> matvec_transposed(const Matrix<T>& A, const Vec<T>& x) {
    if (A.rows() != x.size()) {
        throw ShapeMismatchError("matvec_transposed", A.rows(), A.cols(), x.size(), 1,
                                 "the vector needs one entry per row of the matrix");
    }
    const std::size_t m = A.rows();
    const std::size_t n = A.cols();
    Vec<T> y(n);
    if (m == 0 || n == 0) return y;
    T* out = y.data();
    const T* xs = x.data();
    for_each_block(n, A.size(), [&A, out, xs, m](std::size_t lo, std::size_t hi) {
        for (std::size_t i = 0; i < m; ++i) {
            axpy_serial(out + lo, A.row_data(i) + lo, xs[i], hi - lo);
        }
    });
    return y;
}

template <Scalar T>
void gemv(non_deduced_t<T> alpha, const Matrix<T>& A, const Vec<T>& x, non_deduced_t<T> beta,
          Vec<T>& y) {
    if (A.cols() != x.size()) {
        throw ShapeMismatchError("gemv", A.rows(), A.cols(), x.size(), 1,
                                 "x needs one entry per column of the matrix");
    }
    if (A.rows() != y.size()) throw SizeMismatchError("gemv", A.rows(), y.size());
    if (&x == &y) {
        const Vec<T> x_copy(x);
        gemv(alpha, A, x_copy, beta, y);
        return;
    }
    const std::size_t m = A.rows();
    const std::size_t n = A.cols();
    if (m == 0) return;
    T* out = y.data();
    const T* xs = x.data();
    for_each_block(m, A.size(), [&A, out, xs, n, alpha, beta](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) {
            const T ax = n == 0 ? T{0} : detail::dot_kernel(A.row_data(i), xs, n);
            out[i] = beta == T{0} ? alpha * ax : alpha * ax + beta * out[i];
        }
    });
}

template <Scalar T>
Matrix<T> matmul(const Matrix<T>& A, const Matrix<T>& B) {
    check_inner("matmul", A, B);
    const std::size_t m = A.rows();
    const std::size_t n = A.cols();
    const std::size_t p = B.cols();
    Matrix<T> C(m, p);
    if (m == 0 || n == 0 || p == 0) return C;
    const T* a = A.data();
    const T* b = B.data();
    T* c = C.data();

    for_each_block(m, saturating_work(m, n, p), [=](std::size_t lo, std::size_t hi) {
        for (std::size_t jj = 0; jj < p; jj += kColTile) {
            const std::size_t width = std::min(kColTile, p - jj);
            for (std::size_t kk = 0; kk < n; kk += kTile) {
                const std::size_t k_end = std::min(kk + kTile, n);
                for (std::size_t i = lo; i < hi; ++i) {
                    T* ci = c + i * p + jj;
                    const T* ai = a + i * n;
                    for (std::size_t k = kk; k < k_end; ++k) {
                        axpy_serial(ci, b + k * p + jj, ai[k], width);
                    }
                }
            }
        }
    });
    return C;
}

template <Scalar T>
Matrix<T> matmul_naive(const Matrix<T>& A, const Matrix<T>& B) {
    check_inner("matmul_naive", A, B);
    const std::size_t m = A.rows();
    const std::size_t n = A.cols();
    const std::size_t p = B.cols();
    Matrix<T> C(m, p, uninitialised);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            T s{0};
            for (std::size_t k = 0; k < n; ++k) s += A(i, k) * B(k, j);
            C(i, j) = s;
        }
    }
    return C;
}

template <Scalar T>
Matrix<T> outer(const Vec<T>& u, const Vec<T>& v) {
    const std::size_t m = u.size();
    const std::size_t n = v.size();
    Matrix<T> M(m, n, uninitialised);
    if (M.empty()) return M;
    T* o = M.data();
    const T* us = u.data();
    const T* vs = v.data();
    for_each_block(m, M.size(), [o, us, vs, n](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) {
            T* row = o + i * n;
            const T ui = us[i];
            auto body = [row, vs, ui](std::size_t j) { row[j] = ui * vs[j]; };
            detail::loop_range(0, n, body);
        }
    });
    return M;
}

template <Scalar T>
Matrix<T> gram(const Matrix<T>& A) {
    const std::size_t m = A.rows();
    const std::size_t n = A.cols();
    Matrix<T> G(n, n);
    if (m == 0 || n == 0) return G;
    T* g = G.data();
    for_each_block(n, saturating_work(m, n, n) / 2, [&A, g, m, n](std::size_t lo, std::size_t hi) {
        for (std::size_t i = 0; i < m; ++i) {
            const T* ai = A.row_data(i);
            for (std::size_t k = lo; k < hi; ++k) {
                axpy_serial(g + k * n + k, ai + k, ai[k], n - k);
            }
        }
    });
    for (std::size_t k = 1; k < n; ++k) {
        for (std::size_t j = 0; j < k; ++j) g[k * n + j] = g[j * n + k];
    }
    return G;
}

template <Scalar T>
Matrix<T> matrix_power(const Matrix<T>& A, unsigned k) {
    if (!A.is_square()) throw NotSquareError("matrix_power", A.rows(), A.cols());
    if (k == 0) return Matrix<T>::identity(A.rows());
    Matrix<T> base(A);
    Matrix<T> result;
    bool have_result = false;
    while (true) {
        if (k & 1u) {
            result = have_result ? matmul(result, base) : base;
            have_result = true;
        }
        k >>= 1u;
        if (k == 0) break;
        base = matmul(base, base);
    }
    return result;
}

#define YATRICES_INSTANTIATE_PRODUCTS(T)                                           \
    template Vec<T> matvec<T>(const Matrix<T>&, const Vec<T>&);                     \
    template Vec<T> matvec_transposed<T>(const Matrix<T>&, const Vec<T>&);          \
    template void gemv<T>(T, const Matrix<T>&, const Vec<T>&, T, Vec<T>&);          \
    template Matrix<T> matmul<T>(const Matrix<T>&, const Matrix<T>&);               \
    template Matrix<T> matmul_naive<T>(const Matrix<T>&, const Matrix<T>&);         \
    template Matrix<T> outer<T>(const Vec<T>&, const Vec<T>&);                      \
    template Matrix<T> gram<T>(const Matrix<T>&);                                   \
    template Matrix<T> matrix_power<T>(const Matrix<T>&, unsigned);

YATRICES_INSTANTIATE_PRODUCTS(float)
YATRICES_INSTANTIATE_PRODUCTS(double)

#undef YATRICES_INSTANTIATE_PRODUCTS

}
