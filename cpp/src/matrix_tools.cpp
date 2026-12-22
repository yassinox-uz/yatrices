#include "yatrices/matrix_tools.hpp"

#include "yatrices/errors.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace yatrices {
namespace {

template <Scalar T>
void check_same_shape(const char* who, const Matrix<T>& A, const Matrix<T>& B) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        throw ShapeMismatchError(who, A.rows(), A.cols(), B.rows(), B.cols(),
                                 "both matrices must have the same shape");
    }
}

template <Scalar T>
void check_mask(const char* who, const Matrix<T>& A, const Mask& m) {
    if (m.ndim() != 2 || m.rows() != A.rows() || m.cols() != A.cols()) {
        throw ShapeMismatchError(who, A.rows(), A.cols(), m.rows(), m.cols(),
                                 "the mask must be 2-D with the same shape as the matrix");
    }
}

template <Scalar T, typename Op>
Matrix<T> map_new(const Matrix<T>& A, Op op) {
    Matrix<T> out(A.rows(), A.cols(), uninitialised);
    const T* a = A.data();
    T* o = out.data();
    for (std::size_t k = 0; k < A.size(); ++k) o[k] = static_cast<T>(op(a[k]));
    return out;
}

template <Scalar T, typename Op>
Matrix<T> zip_new(const char* who, const Matrix<T>& A, const Matrix<T>& B, Op op) {
    check_same_shape(who, A, B);
    Matrix<T> out(A.rows(), A.cols(), uninitialised);
    const T* a = A.data();
    const T* b = B.data();
    T* o = out.data();
    for (std::size_t k = 0; k < A.size(); ++k) o[k] = static_cast<T>(op(a[k], b[k]));
    return out;
}

template <Scalar T, typename Pred>
Mask compare(const char* who, const Matrix<T>& A, const Matrix<T>& B, Pred pred) {
    check_same_shape(who, A, B);
    Mask m(A.rows(), A.cols(), false);
    for (std::size_t k = 0; k < A.size(); ++k) m.set(k, pred(A.data()[k], B.data()[k]));
    return m;
}

template <Scalar T, typename Pred>
Mask compare_scalar(const Matrix<T>& A, Pred pred) {
    Mask m(A.rows(), A.cols(), false);
    for (std::size_t k = 0; k < A.size(); ++k) m.set(k, pred(A.data()[k]));
    return m;
}

template <Scalar T>
T safe_length(const T* p, std::size_t n, std::size_t stride) noexcept {
    // Scaled sum of squares, so very large or very small numbers do not overflow.
    T scale{0};
    for (std::size_t k = 0; k < n; ++k) scale = std::max(scale, std::fabs(p[k * stride]));
    if (scale == T{0} || !std::isfinite(scale)) return scale;
    T ss{0};
    for (std::size_t k = 0; k < n; ++k) {
        const T x = p[k * stride] / scale;
        ss += x * x;
    }
    return scale * std::sqrt(ss);
}

}

// ---- Joining and splitting ----------------------------------------------------------------

template <Scalar T>
Matrix<T> hstack(const std::vector<Matrix<T>>& parts) {
    if (parts.empty()) return Matrix<T>();
    const std::size_t rows = parts[0].rows();
    std::size_t cols = 0;
    for (const Matrix<T>& P : parts) {
        if (P.rows() != rows) {
            throw ShapeMismatchError("hstack", parts[0].rows(), parts[0].cols(), P.rows(),
                                     P.cols(), "every matrix needs the same number of rows");
        }
        cols += P.cols();
    }
    Matrix<T> out(rows, cols, uninitialised);
    std::size_t offset = 0;
    for (const Matrix<T>& P : parts) {
        for (std::size_t i = 0; i < rows; ++i) {
            if (P.cols() != 0) std::memcpy(out.row_data(i) + offset, P.row_data(i), P.cols() * sizeof(T));
        }
        offset += P.cols();
    }
    return out;
}

template <Scalar T>
Matrix<T> vstack(const std::vector<Matrix<T>>& parts) {
    if (parts.empty()) return Matrix<T>();
    const std::size_t cols = parts[0].cols();
    std::size_t rows = 0;
    for (const Matrix<T>& P : parts) {
        if (P.cols() != cols) {
            throw ShapeMismatchError("vstack", parts[0].rows(), parts[0].cols(), P.rows(),
                                     P.cols(), "every matrix needs the same number of columns");
        }
        rows += P.rows();
    }
    Matrix<T> out(rows, cols, uninitialised);
    std::size_t offset = 0;
    for (const Matrix<T>& P : parts) {
        if (P.size() != 0) std::memcpy(out.row_data(offset), P.data(), P.size() * sizeof(T));
        offset += P.rows();
    }
    return out;
}

template <Scalar T>
std::pair<Matrix<T>, Matrix<T>> hsplit(const Matrix<T>& A, std::size_t j) {
    if (j > A.cols()) throw IndexError("hsplit", "column", j, A.cols() + 1);
    return {A.block(0, 0, A.rows(), j), A.block(0, j, A.rows(), A.cols() - j)};
}

template <Scalar T>
std::pair<Matrix<T>, Matrix<T>> vsplit(const Matrix<T>& A, std::size_t i) {
    if (i > A.rows()) throw IndexError("vsplit", "row", i, A.rows() + 1);
    return {A.block(0, 0, i, A.cols()), A.block(i, 0, A.rows() - i, A.cols())};
}

// ---- Element by element ---------------------------------------------------------------------

template <Scalar T> Matrix<T> abs(const Matrix<T>& A) { return map_new(A, [](T x) { return std::fabs(x); }); }
template <Scalar T> Matrix<T> sqrt(const Matrix<T>& A) { return map_new(A, [](T x) { return std::sqrt(x); }); }
template <Scalar T> Matrix<T> exp(const Matrix<T>& A) { return map_new(A, [](T x) { return std::exp(x); }); }
template <Scalar T> Matrix<T> log(const Matrix<T>& A) { return map_new(A, [](T x) { return std::log(x); }); }
template <Scalar T> Matrix<T> square(const Matrix<T>& A) { return map_new(A, [](T x) { return x * x; }); }
template <Scalar T> Matrix<T> pow(const Matrix<T>& A, non_deduced_t<T> p) {
    return map_new(A, [p](T x) { return std::pow(x, p); });
}
template <Scalar T> Matrix<T> clip(const Matrix<T>& A, non_deduced_t<T> low, non_deduced_t<T> high) {
    if (low > high) {
        throw InvalidArgumentError("clip", "low (" + std::to_string(low) +
                                               ") is larger than high (" + std::to_string(high) + ").");
    }
    return map_new(A, [low, high](T x) { return x < low ? low : (x > high ? high : x); });
}
template <Scalar T> Matrix<T> sign(const Matrix<T>& A) {
    return map_new(A, [](T x) { return x > T{0} ? T{1} : (x < T{0} ? T{-1} : x); });
}
template <Scalar T> Matrix<T> sigmoid(const Matrix<T>& A) {
    return map_new(A, [](T x) {
        if (x >= T{0}) return T{1} / (T{1} + std::exp(-x));
        const T e = std::exp(x);
        return e / (T{1} + e);
    });
}
template <Scalar T> Matrix<T> sin(const Matrix<T>& A) { return map_new(A, [](T x) { return std::sin(x); }); }
template <Scalar T> Matrix<T> cos(const Matrix<T>& A) { return map_new(A, [](T x) { return std::cos(x); }); }
template <Scalar T> Matrix<T> tanh(const Matrix<T>& A) { return map_new(A, [](T x) { return std::tanh(x); }); }
template <Scalar T> Matrix<T> relu(const Matrix<T>& A) {
    return map_new(A, [](T x) { return x > T{0} ? x : (x != x ? x : T{0}); });
}
template <Scalar T> Matrix<T> floor(const Matrix<T>& A) { return map_new(A, [](T x) { return std::floor(x); }); }
template <Scalar T> Matrix<T> ceil(const Matrix<T>& A) { return map_new(A, [](T x) { return std::ceil(x); }); }
template <Scalar T> Matrix<T> round(const Matrix<T>& A, int decimals) {
    if (decimals == 0) return map_new(A, [](T x) { return std::round(x); });
    const T scale = std::pow(T{10}, static_cast<T>(decimals));
    return map_new(A, [scale](T x) { return std::round(x * scale) / scale; });
}

template <Scalar T> Matrix<T> divide(const Matrix<T>& A, const Matrix<T>& B) {
    return zip_new("divide", A, B, [](T a, T b) { return a / b; });
}
template <Scalar T> Matrix<T> maximum(const Matrix<T>& A, const Matrix<T>& B) {
    return zip_new("maximum", A, B, [](T a, T b) { return (a != a || a >= b) ? a : b; });
}
template <Scalar T> Matrix<T> minimum(const Matrix<T>& A, const Matrix<T>& B) {
    return zip_new("minimum", A, B, [](T a, T b) { return (a != a || a <= b) ? a : b; });
}

template <Scalar T> Matrix<T> operator+(const Matrix<T>& A, non_deduced_t<T> k) {
    return map_new(A, [k](T x) { return x + k; });
}
template <Scalar T> Matrix<T> operator+(non_deduced_t<T> k, const Matrix<T>& A) { return A + k; }
template <Scalar T> Matrix<T> operator-(const Matrix<T>& A, non_deduced_t<T> k) {
    return map_new(A, [k](T x) { return x - k; });
}
template <Scalar T> Matrix<T> operator-(non_deduced_t<T> k, const Matrix<T>& A) {
    return map_new(A, [k](T x) { return k - x; });
}
template <Scalar T> Matrix<T> operator/(non_deduced_t<T> k, const Matrix<T>& A) {
    return map_new(A, [k](T x) { return k / x; });
}

// ---- Row by row --------------------------------------------------------------------------

template <Scalar T>
Matrix<T> log_softmax_rows(const Matrix<T>& A) {
    Matrix<T> out(A.rows(), A.cols(), uninitialised);
    for (std::size_t i = 0; i < A.rows(); ++i) {
        const T* a = A.row_data(i);
        T* o = out.row_data(i);
        if (A.cols() == 0) continue;
        const T top = *std::max_element(a, a + A.cols());
        T s{0};
        for (std::size_t j = 0; j < A.cols(); ++j) s += std::exp(a[j] - top);
        const T lse = top + std::log(s);
        for (std::size_t j = 0; j < A.cols(); ++j) o[j] = a[j] - lse;
    }
    return out;
}

template <Scalar T>
Matrix<T> softmax_rows(const Matrix<T>& A) {
    Matrix<T> out(A.rows(), A.cols(), uninitialised);
    for (std::size_t i = 0; i < A.rows(); ++i) {
        const T* a = A.row_data(i);
        T* o = out.row_data(i);
        if (A.cols() == 0) continue;
        const T top = *std::max_element(a, a + A.cols());
        T s{0};
        for (std::size_t j = 0; j < A.cols(); ++j) s += (o[j] = std::exp(a[j] - top));
        for (std::size_t j = 0; j < A.cols(); ++j) o[j] /= s;
    }
    return out;
}

template <Scalar T>
void normalise_rows(Matrix<T>& A) {
    for (std::size_t i = 0; i < A.rows(); ++i) {
        T* r = A.row_data(i);
        const T len = safe_length(r, A.cols(), 1);
        if (len == T{0}) continue;
        for (std::size_t j = 0; j < A.cols(); ++j) r[j] /= len;
    }
}

template <Scalar T>
void normalise_cols(Matrix<T>& A) {
    const Vec<T> lengths = col_norms(A);
    for (std::size_t i = 0; i < A.rows(); ++i) {
        T* r = A.row_data(i);
        for (std::size_t j = 0; j < A.cols(); ++j) {
            if (lengths[j] != T{0}) r[j] /= lengths[j];
        }
    }
}

// ---- Sizes -------------------------------------------------------------------------------

template <Scalar T> T norm_fro(const Matrix<T>& A) { return safe_length(A.data(), A.size(), 1); }

template <Scalar T>
T norm1(const Matrix<T>& A) {
    Vec<T> sums(A.cols());
    for (std::size_t i = 0; i < A.rows(); ++i) {
        const T* r = A.row_data(i);
        for (std::size_t j = 0; j < A.cols(); ++j) sums[j] += std::fabs(r[j]);
    }
    return A.cols() == 0 ? T{0} : sums.max();
}

template <Scalar T>
T norm_inf(const Matrix<T>& A) {
    T best{0};
    for (std::size_t i = 0; i < A.rows(); ++i) {
        const T* r = A.row_data(i);
        T s{0};
        for (std::size_t j = 0; j < A.cols(); ++j) s += std::fabs(r[j]);
        best = std::max(best, s);
    }
    return best;
}

template <Scalar T>
Vec<T> row_norms(const Matrix<T>& A) {
    Vec<T> out(A.rows(), uninitialised);
    for (std::size_t i = 0; i < A.rows(); ++i) out[i] = safe_length(A.row_data(i), A.cols(), 1);
    return out;
}

template <Scalar T>
Vec<T> col_norms(const Matrix<T>& A) {
    Vec<T> out(A.cols(), uninitialised);
    for (std::size_t j = 0; j < A.cols(); ++j) out[j] = safe_length(A.data() + j, A.rows(), A.cols());
    return out;
}

// ---- Comparing ---------------------------------------------------------------------------

template <Scalar T> Mask less(const Matrix<T>& A, const Matrix<T>& B) {
    return compare("less", A, B, [](T a, T b) { return a < b; });
}
template <Scalar T> Mask less_equal(const Matrix<T>& A, const Matrix<T>& B) {
    return compare("less_equal", A, B, [](T a, T b) { return a <= b; });
}
template <Scalar T> Mask greater(const Matrix<T>& A, const Matrix<T>& B) {
    return compare("greater", A, B, [](T a, T b) { return a > b; });
}
template <Scalar T> Mask greater_equal(const Matrix<T>& A, const Matrix<T>& B) {
    return compare("greater_equal", A, B, [](T a, T b) { return a >= b; });
}
template <Scalar T> Mask equal(const Matrix<T>& A, const Matrix<T>& B) {
    return compare("equal", A, B, [](T a, T b) { return a == b; });
}
template <Scalar T> Mask not_equal(const Matrix<T>& A, const Matrix<T>& B) {
    return compare("not_equal", A, B, [](T a, T b) { return a != b; });
}
template <Scalar T> Mask less(const Matrix<T>& A, non_deduced_t<T> k) {
    return compare_scalar(A, [k](T a) { return a < k; });
}
template <Scalar T> Mask less_equal(const Matrix<T>& A, non_deduced_t<T> k) {
    return compare_scalar(A, [k](T a) { return a <= k; });
}
template <Scalar T> Mask greater(const Matrix<T>& A, non_deduced_t<T> k) {
    return compare_scalar(A, [k](T a) { return a > k; });
}
template <Scalar T> Mask greater_equal(const Matrix<T>& A, non_deduced_t<T> k) {
    return compare_scalar(A, [k](T a) { return a >= k; });
}
template <Scalar T> Mask equal(const Matrix<T>& A, non_deduced_t<T> k) {
    return compare_scalar(A, [k](T a) { return a == k; });
}
template <Scalar T> Mask not_equal(const Matrix<T>& A, non_deduced_t<T> k) {
    return compare_scalar(A, [k](T a) { return a != k; });
}
template <Scalar T> Mask isnan(const Matrix<T>& A) {
    return compare_scalar(A, [](T a) { return std::isnan(a); });
}
template <Scalar T> Mask isfinite(const Matrix<T>& A) {
    return compare_scalar(A, [](T a) { return std::isfinite(a); });
}

// ---- Picking -----------------------------------------------------------------------------

template <Scalar T>
Matrix<T> where(const Mask& m, const Matrix<T>& A, const Matrix<T>& B) {
    check_same_shape("where", A, B);
    check_mask("where", A, m);
    Matrix<T> out(A.rows(), A.cols(), uninitialised);
    for (std::size_t k = 0; k < A.size(); ++k) out.data()[k] = m[k] ? A.data()[k] : B.data()[k];
    return out;
}

template <Scalar T>
Matrix<T> where(const Mask& m, const Matrix<T>& A, non_deduced_t<T> b) {
    check_mask("where", A, m);
    Matrix<T> out(A.rows(), A.cols(), uninitialised);
    for (std::size_t k = 0; k < A.size(); ++k) out.data()[k] = m[k] ? A.data()[k] : b;
    return out;
}

template <Scalar T>
Vec<T> select(const Matrix<T>& A, const Mask& m) {
    check_mask("select", A, m);
    Vec<T> out(m.count(), uninitialised);
    std::size_t k = 0;
    for (std::size_t p = 0; p < A.size(); ++p) {
        if (m[p]) out[k++] = A.data()[p];
    }
    return out;
}

template <Scalar T>
void assign_where(Matrix<T>& A, const Mask& m, non_deduced_t<T> value) {
    check_mask("assign_where", A, m);
    for (std::size_t p = 0; p < A.size(); ++p) {
        if (m[p]) A.data()[p] = value;
    }
}

#define YATRICES_INSTANTIATE_MATRIX_TOOLS(T)                                               \
    template Matrix<T> hstack<T>(const std::vector<Matrix<T>>&);                           \
    template Matrix<T> vstack<T>(const std::vector<Matrix<T>>&);                           \
    template std::pair<Matrix<T>, Matrix<T>> hsplit<T>(const Matrix<T>&, std::size_t);     \
    template std::pair<Matrix<T>, Matrix<T>> vsplit<T>(const Matrix<T>&, std::size_t);     \
    template Matrix<T> abs<T>(const Matrix<T>&);                                           \
    template Matrix<T> sqrt<T>(const Matrix<T>&);                                          \
    template Matrix<T> exp<T>(const Matrix<T>&);                                           \
    template Matrix<T> log<T>(const Matrix<T>&);                                           \
    template Matrix<T> square<T>(const Matrix<T>&);                                        \
    template Matrix<T> pow<T>(const Matrix<T>&, T);                                        \
    template Matrix<T> clip<T>(const Matrix<T>&, T, T);                                    \
    template Matrix<T> sign<T>(const Matrix<T>&);                                          \
    template Matrix<T> sigmoid<T>(const Matrix<T>&);                                       \
    template Matrix<T> sin<T>(const Matrix<T>&);                                           \
    template Matrix<T> cos<T>(const Matrix<T>&);                                           \
    template Matrix<T> tanh<T>(const Matrix<T>&);                                          \
    template Matrix<T> relu<T>(const Matrix<T>&);                                          \
    template Matrix<T> floor<T>(const Matrix<T>&);                                         \
    template Matrix<T> ceil<T>(const Matrix<T>&);                                          \
    template Matrix<T> round<T>(const Matrix<T>&, int);                                    \
    template Matrix<T> divide<T>(const Matrix<T>&, const Matrix<T>&);                      \
    template Matrix<T> maximum<T>(const Matrix<T>&, const Matrix<T>&);                     \
    template Matrix<T> minimum<T>(const Matrix<T>&, const Matrix<T>&);                     \
    template Matrix<T> operator+ <T>(const Matrix<T>&, T);                                 \
    template Matrix<T> operator+ <T>(T, const Matrix<T>&);                                 \
    template Matrix<T> operator- <T>(const Matrix<T>&, T);                                 \
    template Matrix<T> operator- <T>(T, const Matrix<T>&);                                 \
    template Matrix<T> operator/ <T>(T, const Matrix<T>&);                                 \
    template Matrix<T> softmax_rows<T>(const Matrix<T>&);                                  \
    template Matrix<T> log_softmax_rows<T>(const Matrix<T>&);                              \
    template void normalise_rows<T>(Matrix<T>&);                                           \
    template void normalise_cols<T>(Matrix<T>&);                                           \
    template T norm_fro<T>(const Matrix<T>&);                                              \
    template T norm1<T>(const Matrix<T>&);                                                 \
    template T norm_inf<T>(const Matrix<T>&);                                              \
    template Vec<T> row_norms<T>(const Matrix<T>&);                                        \
    template Vec<T> col_norms<T>(const Matrix<T>&);                                        \
    template Mask less<T>(const Matrix<T>&, const Matrix<T>&);                             \
    template Mask less_equal<T>(const Matrix<T>&, const Matrix<T>&);                       \
    template Mask greater<T>(const Matrix<T>&, const Matrix<T>&);                          \
    template Mask greater_equal<T>(const Matrix<T>&, const Matrix<T>&);                    \
    template Mask equal<T>(const Matrix<T>&, const Matrix<T>&);                            \
    template Mask not_equal<T>(const Matrix<T>&, const Matrix<T>&);                        \
    template Mask less<T>(const Matrix<T>&, T);                                            \
    template Mask less_equal<T>(const Matrix<T>&, T);                                      \
    template Mask greater<T>(const Matrix<T>&, T);                                         \
    template Mask greater_equal<T>(const Matrix<T>&, T);                                   \
    template Mask equal<T>(const Matrix<T>&, T);                                           \
    template Mask not_equal<T>(const Matrix<T>&, T);                                       \
    template Mask isnan<T>(const Matrix<T>&);                                              \
    template Mask isfinite<T>(const Matrix<T>&);                                           \
    template Matrix<T> where<T>(const Mask&, const Matrix<T>&, const Matrix<T>&);          \
    template Matrix<T> where<T>(const Mask&, const Matrix<T>&, T);                         \
    template Vec<T> select<T>(const Matrix<T>&, const Mask&);                              \
    template void assign_where<T>(Matrix<T>&, const Mask&, T);

YATRICES_INSTANTIATE_MATRIX_TOOLS(float)
YATRICES_INSTANTIATE_MATRIX_TOOLS(double)
#undef YATRICES_INSTANTIATE_MATRIX_TOOLS

}
