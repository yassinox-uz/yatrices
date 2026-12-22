#include "yatrices/matrix.hpp"

#include "yatrices/errors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "internal.hpp"

namespace yatrices {
namespace {

using detail::aligned;
using detail::allocate;
using detail::apply_kernel;
using detail::checked_count;
using detail::for_each_block;
using detail::map_kernel;
using detail::release;
using detail::sum_map_kernel;
using detail::update_kernel;
using detail::zip_kernel;

using detail::kTile;

template <Scalar T>
void check_same_shape(const char* who, const Matrix<T>& a, const Matrix<T>& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        throw ShapeMismatchError(who, a.rows(), a.cols(), b.rows(), b.cols(),
                                 "both matrices must have the same shape");
    }
}

struct DiagonalSpan {
    std::size_t start;
    std::size_t length;
};

DiagonalSpan diagonal_span(std::size_t m, std::size_t n, std::ptrdiff_t k) noexcept {
    if (k >= 0) {
        const auto c = static_cast<std::size_t>(k);
        if (c >= n) return {0, 0};
        return {c, std::min(m, n - c)};
    }
    const std::size_t r = static_cast<std::size_t>(-(k + 1)) + 1;
    if (r >= m) return {0, 0};
    return {r * n, std::min(m - r, n)};
}

}

template <Scalar T>
Matrix<T>::Matrix(std::size_t rows, std::size_t cols)
    : data_(allocate<T>(checked_count<T>(rows, cols))), rows_(rows), cols_(cols) {
    if (size() != 0) std::memset(data_, 0, size() * sizeof(T));
}

template <Scalar T>
Matrix<T>::Matrix(std::size_t rows, std::size_t cols, T value)
    : data_(allocate<T>(checked_count<T>(rows, cols))), rows_(rows), cols_(cols) {
    detail::fill_kernel(aligned(data_), size(), value);
}

template <Scalar T>
Matrix<T>::Matrix(std::size_t rows, std::size_t cols, UninitialisedTag)
    : data_(allocate<T>(checked_count<T>(rows, cols))), rows_(rows), cols_(cols) {}

namespace {

template <Scalar T>
std::size_t checked_cols(std::initializer_list<std::initializer_list<T>> rows) {
    if (rows.size() == 0) return 0;
    const std::size_t n = rows.begin()->size();
    std::size_t i = 0;
    for (const auto& r : rows) {
        if (r.size() != n) throw RaggedRowsError("Matrix({{...}})", i, r.size(), n);
        ++i;
    }
    return n;
}

}

template <Scalar T>
Matrix<T>::Matrix(std::initializer_list<std::initializer_list<T>> rows)
    : Matrix(rows.size(), checked_cols(rows), uninitialised) {
    T* out = data_;
    for (const auto& r : rows) out = std::copy(r.begin(), r.end(), out);
}

template <Scalar T>
Matrix<T>::Matrix(const Matrix& other)
    : data_(allocate<T>(other.size())), rows_(other.rows_), cols_(other.cols_) {
    if (size() != 0) std::memcpy(data_, other.data_, size() * sizeof(T));
}

template <Scalar T>
Matrix<T>::Matrix(Matrix&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      rows_(std::exchange(other.rows_, 0)),
      cols_(std::exchange(other.cols_, 0)) {}

template <Scalar T>
Matrix<T>& Matrix<T>::operator=(const Matrix& other) {
    if (this == &other) return *this;
    if (size() == other.size()) {
        if (size() != 0) std::memcpy(data_, other.data_, size() * sizeof(T));
        rows_ = other.rows_;
        cols_ = other.cols_;
    } else {
        Matrix copy(other);
        swap(copy);
    }
    return *this;
}

template <Scalar T>
Matrix<T>& Matrix<T>::operator=(Matrix&& other) noexcept {
    if (this != &other) {
        release(data_);
        data_ = std::exchange(other.data_, nullptr);
        rows_ = std::exchange(other.rows_, 0);
        cols_ = std::exchange(other.cols_, 0);
    }
    return *this;
}

template <Scalar T>
Matrix<T>::~Matrix() {
    release(data_);
}

template <Scalar T>
void Matrix<T>::swap(Matrix& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(rows_, other.rows_);
    std::swap(cols_, other.cols_);
}

template <Scalar T>
Matrix<T> Matrix<T>::zeros(std::size_t rows, std::size_t cols) {
    return Matrix(rows, cols);
}

template <Scalar T>
Matrix<T> Matrix<T>::ones(std::size_t rows, std::size_t cols) {
    return Matrix(rows, cols, T{1});
}

template <Scalar T>
Matrix<T> Matrix<T>::full(std::size_t rows, std::size_t cols, T value) {
    return Matrix(rows, cols, value);
}

template <Scalar T>
Matrix<T> Matrix<T>::identity(std::size_t n) {
    Matrix I(n, n);
    for (std::size_t k = 0; k < I.size(); k += n + 1) I.data_[k] = T{1};
    return I;
}

template <Scalar T>
Matrix<T> Matrix<T>::diag(const Vec<T>& d) {
    const std::size_t n = d.size();
    Matrix D(n, n);
    for (std::size_t i = 0; i < n; ++i) D.data_[i * (n + 1)] = d[i];
    return D;
}

template <Scalar T>
Matrix<T> Matrix<T>::random(std::size_t rows, std::size_t cols, std::uint64_t seed, T low,
                            T high) {
    const Vec<T> v = Vec<T>::random(checked_count<T>(rows, cols), seed, low, high);
    Matrix out(rows, cols, uninitialised);
    if (out.size() != 0) std::memcpy(out.data_, v.data(), out.size() * sizeof(T));
    return out;
}

template <Scalar T>
void Matrix<T>::reshape(std::size_t m, std::size_t n) {
    if (checked_count<T>(m, n) != size()) {
        throw ShapeMismatchError("Matrix::reshape", rows_, cols_, m, n,
                                 "a reshape must keep the number of elements");
    }
    rows_ = m;
    cols_ = n;
}

template <Scalar T>
VecView<T> Matrix<T>::row(std::size_t i) {
    if (i >= rows_) throw IndexError("Matrix::row", "row", i, rows_);
    return VecView<T>(data_ + i * cols_, cols_);
}

template <Scalar T>
VecView<const T> Matrix<T>::row(std::size_t i) const {
    if (i >= rows_) throw IndexError("Matrix::row", "row", i, rows_);
    return VecView<const T>(data_ + i * cols_, cols_);
}

template <Scalar T>
Vec<T> Matrix<T>::col(std::size_t j) const {
    if (j >= cols_) throw IndexError("Matrix::col", "column", j, cols_);
    Vec<T> out(rows_, uninitialised);
    T* o = out.data();
    const T* src = data_ + j;
    const std::size_t stride = cols_;
    detail::for_each_index(rows_, [o, src, stride](std::size_t i) { o[i] = src[i * stride]; });
    return out;
}

template <Scalar T>
Vec<T> Matrix<T>::flatten() const {
    Vec<T> v(size(), uninitialised);
    if (size() != 0) std::memcpy(v.data(), data_, size() * sizeof(T));
    return v;
}

template <Scalar T>
T& Matrix<T>::at(std::size_t i, std::size_t j) {
    if (i >= rows_) throw IndexError("Matrix::at", "row", i, rows_);
    if (j >= cols_) throw IndexError("Matrix::at", "column", j, cols_);
    return data_[i * cols_ + j];
}

template <Scalar T>
const T& Matrix<T>::at(std::size_t i, std::size_t j) const {
    if (i >= rows_) throw IndexError("Matrix::at", "row", i, rows_);
    if (j >= cols_) throw IndexError("Matrix::at", "column", j, cols_);
    return data_[i * cols_ + j];
}

template <Scalar T>
void Matrix<T>::fill(T value) noexcept {
    detail::fill_kernel(aligned(data_), size(), value);
}

template <Scalar T>
void Matrix<T>::scale(T alpha) noexcept {
    apply_kernel(aligned(data_), size(), [alpha](T p) { return p * alpha; });
}

template <Scalar T>
Matrix<T>& Matrix<T>::operator+=(const Matrix& other) {
    check_same_shape("Matrix::operator+=", *this, other);
    if (empty()) return *this;
    if (this == &other) {
        scale(T{2});
        return *this;
    }
    update_kernel(aligned(data_), aligned(other.data_), size(), [](T p, T q) { return p + q; });
    return *this;
}

template <Scalar T>
Matrix<T>& Matrix<T>::operator-=(const Matrix& other) {
    check_same_shape("Matrix::operator-=", *this, other);
    if (empty()) return *this;
    if (this == &other) {
        apply_kernel(aligned(data_), size(), [](T p) { return p - p; });
        return *this;
    }
    update_kernel(aligned(data_), aligned(other.data_), size(), [](T p, T q) { return p - q; });
    return *this;
}

template <Scalar T>
Matrix<T>& Matrix<T>::operator*=(T alpha) noexcept {
    scale(alpha);
    return *this;
}

template <Scalar T>
Matrix<T>& Matrix<T>::operator/=(T alpha) noexcept {
    apply_kernel(aligned(data_), size(), [alpha](T p) { return p / alpha; });
    return *this;
}

template <Scalar T>
Matrix<T> Matrix<T>::transposed() const {
    Matrix out(cols_, rows_, uninitialised);
    const T* YATRICES_RESTRICT a = data_;
    T* YATRICES_RESTRICT o = out.data_;
    const std::size_t m = rows_;
    const std::size_t n = cols_;
    const std::size_t row_tiles = (m + kTile - 1) / kTile;
    for_each_block(row_tiles, size(), [=](std::size_t t_lo, std::size_t t_hi) {
        for (std::size_t ii = t_lo * kTile; ii < std::min(t_hi * kTile, m); ii += kTile) {
            const std::size_t i_end = std::min(ii + kTile, m);
            for (std::size_t jj = 0; jj < n; jj += kTile) {
                const std::size_t j_end = std::min(jj + kTile, n);
                for (std::size_t j = jj; j < j_end; ++j) {
                    for (std::size_t i = ii; i < i_end; ++i) o[j * m + i] = a[i * n + j];
                }
            }
        }
    });
    return out;
}

template <Scalar T>
void Matrix<T>::transpose_in_place() {
    if (!is_square()) throw NotSquareError("Matrix::transpose_in_place", rows_, cols_);
    const std::size_t n = rows_;
    T* a = data_;
    const std::size_t tiles = (n + kTile - 1) / kTile;
    for_each_block(tiles, size(), [=](std::size_t t_lo, std::size_t t_hi) {
        for (std::size_t ii = t_lo * kTile; ii < std::min(t_hi * kTile, n); ii += kTile) {
            const std::size_t i_end = std::min(ii + kTile, n);
            for (std::size_t jj = ii; jj < n; jj += kTile) {
                const std::size_t j_end = std::min(jj + kTile, n);
                for (std::size_t i = ii; i < i_end; ++i) {
                    for (std::size_t j = (ii == jj ? i + 1 : jj); j < j_end; ++j) {
                        std::swap(a[i * n + j], a[j * n + i]);
                    }
                }
            }
        }
    });
}

template <Scalar T>
T Matrix<T>::trace() const {
    if (!is_square()) throw NotSquareError("Matrix::trace", rows_, cols_);
    T t{0};
    for (std::size_t k = 0; k < size(); k += cols_ + 1) t += data_[k];
    return t;
}

template <Scalar T>
Vec<T> Matrix<T>::diagonal(std::ptrdiff_t k) const {
    const DiagonalSpan s = diagonal_span(rows_, cols_, k);
    Vec<T> d(s.length, uninitialised);
    for (std::size_t t = 0; t < s.length; ++t) d[t] = data_[s.start + t * (cols_ + 1)];
    return d;
}

template <Scalar T>
void Matrix<T>::set_diagonal(const Vec<T>& d, std::ptrdiff_t k) {
    const DiagonalSpan s = diagonal_span(rows_, cols_, k);
    if (d.size() != s.length) throw WrongSizeError("Matrix::set_diagonal", d.size(), s.length);
    for (std::size_t t = 0; t < s.length; ++t) data_[s.start + t * (cols_ + 1)] = d[t];
}

template <Scalar T>
void Matrix<T>::swap_rows(std::size_t i, std::size_t j) YATRICES_INDEX_NOEXCEPT {
    YATRICES_CHECK_AXIS("Matrix::swap_rows", "row", i, rows_);
    YATRICES_CHECK_AXIS("Matrix::swap_rows", "row", j, rows_);
    if (i == j) return;
    std::swap_ranges(row_data(i), row_data(i) + cols_, row_data(j));
}

template <Scalar T>
void Matrix<T>::scale_row(std::size_t i, T alpha) YATRICES_INDEX_NOEXCEPT {
    YATRICES_CHECK_AXIS("Matrix::scale_row", "row", i, rows_);
    apply_kernel(row_data(i), cols_, [alpha](T p) { return p * alpha; });
}

template <Scalar T>
void Matrix<T>::add_row_multiple(std::size_t target, std::size_t source,
                                 T alpha) YATRICES_INDEX_NOEXCEPT {
    YATRICES_CHECK_AXIS("Matrix::add_row_multiple", "row", target, rows_);
    YATRICES_CHECK_AXIS("Matrix::add_row_multiple", "row", source, rows_);
    if (target == source) {
        scale_row(target, T{1} + alpha);
        return;
    }
    detail::axpy_kernel(row_data(target), row_data(source), alpha, cols_);
}

template <Scalar T>
T Matrix<T>::sum() const noexcept {
    if (size() == 0) return T{0};
    return sum_map_kernel(aligned(data_), size(), [](T v) { return v; });
}

template <Scalar T>
T Matrix<T>::mean() const {
    if (size() == 0) throw EmptyMatrixError("Matrix::mean");
    return sum() / static_cast<T>(size());
}

template <Scalar T>
T Matrix<T>::min() const {
    if (size() == 0) throw EmptyMatrixError("Matrix::min");
    return detail::min_kernel(aligned(data_), size());
}

template <Scalar T>
T Matrix<T>::max() const {
    if (size() == 0) throw EmptyMatrixError("Matrix::max");
    return detail::max_kernel(aligned(data_), size());
}

template <Scalar T>
T Matrix<T>::max_abs() const {
    if (size() == 0) throw EmptyMatrixError("Matrix::max_abs");
    return detail::max_abs_kernel(aligned(data_), size());
}

template <Scalar T>
bool Matrix<T>::all_finite() const noexcept {
    return detail::count_not_finite(aligned(data_), size()) == 0;
}

template <Scalar T>
Vec<T> Matrix<T>::sum_rows() const {
    Vec<T> out(rows_, uninitialised);
    for_each_block(rows_, size(), [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) {
            out[i] = sum_map_kernel(row_data(i), cols_, [](T v) { return v; });
        }
    });
    return out;
}

template <Scalar T>
Vec<T> Matrix<T>::sum_cols() const {
    Vec<T> out(cols_);
    for_each_block(cols_, size(), [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = 0; i < rows_; ++i) {
            update_kernel(out.data() + lo, row_data(i) + lo, hi - lo,
                          [](T p, T q) { return p + q; });
        }
    });
    return out;
}

template <Scalar T>
Vec<T> Matrix<T>::mean_rows() const {
    if (cols_ == 0) throw EmptyMatrixError("Matrix::mean_rows");
    Vec<T> out = sum_rows();
    out /= static_cast<T>(cols_);
    return out;
}

template <Scalar T>
Vec<T> Matrix<T>::mean_cols() const {
    if (rows_ == 0) throw EmptyMatrixError("Matrix::mean_cols");
    Vec<T> out = sum_cols();
    out /= static_cast<T>(rows_);
    return out;
}

template <Scalar T>
Matrix<T> operator+(const Matrix<T>& a, const Matrix<T>& b) {
    check_same_shape("operator+", a, b);
    Matrix<T> out(a.rows(), a.cols(), uninitialised);
    if (!a.empty()) {
        zip_kernel(aligned(out.data()), aligned(a.data()), aligned(b.data()), a.size(),
                   [](T p, T q) { return p + q; });
    }
    return out;
}

template <Scalar T>
Matrix<T> operator-(const Matrix<T>& a, const Matrix<T>& b) {
    check_same_shape("operator-", a, b);
    Matrix<T> out(a.rows(), a.cols(), uninitialised);
    if (!a.empty()) {
        zip_kernel(aligned(out.data()), aligned(a.data()), aligned(b.data()), a.size(),
                   [](T p, T q) { return p - q; });
    }
    return out;
}

template <Scalar T>
Matrix<T> operator-(const Matrix<T>& a) {
    Matrix<T> out(a.rows(), a.cols(), uninitialised);
    if (!a.empty()) {
        map_kernel(aligned(out.data()), aligned(a.data()), a.size(), [](T p) { return -p; });
    }
    return out;
}

template <Scalar T>
Matrix<T> operator*(const Matrix<T>& a, non_deduced_t<T> alpha) {
    Matrix<T> out(a.rows(), a.cols(), uninitialised);
    if (!a.empty()) {
        map_kernel(aligned(out.data()), aligned(a.data()), a.size(),
                   [alpha](T p) { return p * alpha; });
    }
    return out;
}

template <Scalar T>
Matrix<T> operator*(non_deduced_t<T> alpha, const Matrix<T>& a) { return a * alpha; }

template <Scalar T>
Matrix<T> operator/(const Matrix<T>& a, non_deduced_t<T> alpha) {
    Matrix<T> out(a.rows(), a.cols(), uninitialised);
    if (!a.empty()) {
        map_kernel(aligned(out.data()), aligned(a.data()), a.size(),
                   [alpha](T p) { return p / alpha; });
    }
    return out;
}

template <Scalar T>
Matrix<T> hadamard(const Matrix<T>& A, const Matrix<T>& B) {
    check_same_shape("hadamard", A, B);
    Matrix<T> out(A.rows(), A.cols(), uninitialised);
    if (!A.empty()) {
        zip_kernel(aligned(out.data()), aligned(A.data()), aligned(B.data()), A.size(),
                   [](T p, T q) { return p * q; });
    }
    return out;
}

template <Scalar T>
bool operator==(const Matrix<T>& A, const Matrix<T>& B) noexcept {
    if (A.rows() != B.rows() || A.cols() != B.cols()) return false;
    return std::equal(A.begin(), A.end(), B.begin());
}

template <Scalar T>
void add_to_rows(Matrix<T>& A, const Vec<T>& v) {
    if (v.size() != A.cols()) throw SizeMismatchError("add_to_rows", A.cols(), v.size());
    for_each_block(A.rows(), A.size(), [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) {
            update_kernel(A.row_data(i), v.data(), A.cols(), [](T p, T q) { return p + q; });
        }
    });
}

template <Scalar T>
void subtract_from_rows(Matrix<T>& A, const Vec<T>& v) {
    if (v.size() != A.cols()) throw SizeMismatchError("subtract_from_rows", A.cols(), v.size());
    for_each_block(A.rows(), A.size(), [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) {
            update_kernel(A.row_data(i), v.data(), A.cols(), [](T p, T q) { return p - q; });
        }
    });
}

template <Scalar T>
Vec<T> centre_columns(Matrix<T>& A) {
    if (A.rows() == 0) throw EmptyMatrixError("centre_columns");
    Vec<T> means = A.mean_cols();
    subtract_from_rows(A, means);
    return means;
}

template <Scalar T>
bool allclose(const Matrix<T>& A, const Matrix<T>& B, non_deduced_t<T> rtol,
              non_deduced_t<T> atol) noexcept {
    if (A.rows() != B.rows() || A.cols() != B.cols()) return false;
    const T* a = A.data();
    const T* b = B.data();
    for (std::size_t k = 0; k < A.size(); ++k) {
        if (!approx_equal(a[k], b[k], rtol, atol)) return false;
    }
    return true;
}

template <Scalar T>
std::string to_string(const Matrix<T>& A, int digits) {
    if (digits < 1) digits = 1;
    if (A.rows() == 0) return "[]";
    std::vector<std::string> cells(A.size());
    std::vector<std::size_t> width(A.cols(), 0);
    char buf[64];
    for (std::size_t i = 0; i < A.rows(); ++i) {
        for (std::size_t j = 0; j < A.cols(); ++j) {
            std::snprintf(buf, sizeof buf, "%.*g", digits, static_cast<double>(A(i, j)));
            cells[i * A.cols() + j] = buf;
            width[j] = std::max(width[j], cells[i * A.cols() + j].size());
        }
    }
    std::string out = "[";
    for (std::size_t i = 0; i < A.rows(); ++i) {
        if (i != 0) out += ",\n ";
        out += "[";
        for (std::size_t j = 0; j < A.cols(); ++j) {
            if (j != 0) out += ", ";
            const std::string& c = cells[i * A.cols() + j];
            out.append(width[j] - c.size(), ' ');
            out += c;
        }
        out += "]";
    }
    return out + "]";
}

template <Scalar T>
std::ostream& operator<<(std::ostream& os, const Matrix<T>& A) {
    return os << to_string(A);
}

// ---- Pieces --------------------------------------------------------------------------

namespace {

void check_block(const char* who, std::size_t i, std::size_t j, std::size_t h, std::size_t w,
                 std::size_t rows, std::size_t cols) {
    if (i > rows || h > rows - i || j > cols || w > cols - j) {
        throw InvalidArgumentError(
            who, "the block of " + std::to_string(h) + " x " + std::to_string(w) +
                     " starting at (" + std::to_string(i) + ", " + std::to_string(j) +
                     ") does not fit inside a " + std::to_string(rows) + " x " +
                     std::to_string(cols) + " matrix.");
    }
}

// Index of the best element along a strided line; the first NaN wins, like Vec::argmin.
template <Scalar T, typename Better>
std::size_t arg_best(const T* p, std::size_t n, std::size_t stride, Better better) noexcept {
    std::size_t best = 0;
    for (std::size_t k = 1; k < n; ++k) {
        const T b = p[best * stride];
        const T c = p[k * stride];
        if (b != b) break;
        if (c != c || better(c, b)) best = k;
    }
    return best;
}

template <Scalar T>
T line_variance(const T* p, std::size_t n, std::size_t stride, bool sample) noexcept {
    T mean{0};
    for (std::size_t k = 0; k < n; ++k) mean += p[k * stride];
    mean /= static_cast<T>(n);
    T ss{0};
    for (std::size_t k = 0; k < n; ++k) {
        const T d = p[k * stride] - mean;
        ss += d * d;
    }
    return ss / static_cast<T>(sample ? n - 1 : n);
}

}

template <Scalar T>
Matrix<T> Matrix<T>::block(std::size_t i, std::size_t j, std::size_t h, std::size_t w) const {
    check_block("Matrix::block", i, j, h, w, rows_, cols_);
    Matrix out(h, w, uninitialised);
    for (std::size_t r = 0; r < h; ++r) {
        if (w != 0) std::memcpy(out.row_data(r), row_data(i + r) + j, w * sizeof(T));
    }
    return out;
}

template <Scalar T>
void Matrix<T>::set_block(std::size_t i, std::size_t j, const Matrix& B) {
    check_block("Matrix::set_block", i, j, B.rows(), B.cols(), rows_, cols_);
    if (&B == this) return;  // only the whole matrix fits on itself, at (0, 0)
    for (std::size_t r = 0; r < B.rows(); ++r) {
        if (B.cols() != 0) std::memcpy(row_data(i + r) + j, B.row_data(r), B.cols() * sizeof(T));
    }
}

template <Scalar T>
void Matrix<T>::set_row(std::size_t i, const Vec<T>& values) {
    if (i >= rows_) throw IndexError("Matrix::set_row", "row", i, rows_);
    if (values.size() != cols_) throw WrongSizeError("Matrix::set_row", values.size(), cols_);
    if (cols_ != 0) std::memmove(row_data(i), values.data(), cols_ * sizeof(T));
}

template <Scalar T>
void Matrix<T>::set_col(std::size_t j, const Vec<T>& values) {
    if (j >= cols_) throw IndexError("Matrix::set_col", "column", j, cols_);
    if (values.size() != rows_) throw WrongSizeError("Matrix::set_col", values.size(), rows_);
    const Vec<T> copy(values);  // values may live inside this matrix
    for (std::size_t r = 0; r < rows_; ++r) data_[r * cols_ + j] = copy[r];
}

// ---- Growing and shrinking --------------------------------------------------------------

template <Scalar T>
void Matrix<T>::insert_row(std::size_t i, const Vec<T>& values) {
    if (i > rows_) throw IndexError("Matrix::insert_row", "row", i, rows_ + 1);
    const std::size_t n = (rows_ == 0 && cols_ == 0) ? values.size() : cols_;
    if (values.size() != n) throw WrongSizeError("Matrix::insert_row", values.size(), n);
    Matrix out(rows_ + 1, n, uninitialised);
    if (i != 0 && n != 0) std::memcpy(out.data_, data_, i * n * sizeof(T));
    if (n != 0) std::memcpy(out.row_data(i), values.data(), n * sizeof(T));
    if (i != rows_ && n != 0) {
        std::memcpy(out.row_data(i + 1), row_data(i), (rows_ - i) * n * sizeof(T));
    }
    swap(out);
}

template <Scalar T>
void Matrix<T>::insert_col(std::size_t j, const Vec<T>& values) {
    if (j > cols_) throw IndexError("Matrix::insert_col", "column", j, cols_ + 1);
    const std::size_t m = (rows_ == 0 && cols_ == 0) ? values.size() : rows_;
    if (values.size() != m) throw WrongSizeError("Matrix::insert_col", values.size(), m);
    Matrix out(m, cols_ + 1, uninitialised);
    for (std::size_t r = 0; r < m; ++r) {
        T* dst = out.row_data(r);
        if (j != 0) std::memcpy(dst, row_data(r), j * sizeof(T));
        dst[j] = values[r];
        if (j != cols_) std::memcpy(dst + j + 1, row_data(r) + j, (cols_ - j) * sizeof(T));
    }
    swap(out);
}

template <Scalar T>
void Matrix<T>::erase_row(std::size_t i) {
    if (i >= rows_) throw IndexError("Matrix::erase_row", "row", i, rows_);
    Matrix out(rows_ - 1, cols_, uninitialised);
    if (i != 0 && cols_ != 0) std::memcpy(out.data_, data_, i * cols_ * sizeof(T));
    if (i + 1 != rows_ && cols_ != 0) {
        std::memcpy(out.row_data(i), row_data(i + 1), (rows_ - i - 1) * cols_ * sizeof(T));
    }
    swap(out);
}

template <Scalar T>
void Matrix<T>::erase_col(std::size_t j) {
    if (j >= cols_) throw IndexError("Matrix::erase_col", "column", j, cols_);
    Matrix out(rows_, cols_ - 1, uninitialised);
    for (std::size_t r = 0; r < rows_; ++r) {
        T* dst = out.row_data(r);
        if (j != 0) std::memcpy(dst, row_data(r), j * sizeof(T));
        if (j + 1 != cols_) std::memcpy(dst + j, row_data(r) + j + 1, (cols_ - j - 1) * sizeof(T));
    }
    swap(out);
}

// ---- One answer per row or per column -----------------------------------------------------

template <Scalar T>
Vec<T> Matrix<T>::min_rows() const {
    if (cols_ == 0) throw EmptyMatrixError("Matrix::min_rows");
    Vec<T> out(rows_, uninitialised);
    for (std::size_t i = 0; i < rows_; ++i) out[i] = detail::min_kernel(row_data(i), cols_);
    return out;
}

template <Scalar T>
Vec<T> Matrix<T>::max_rows() const {
    if (cols_ == 0) throw EmptyMatrixError("Matrix::max_rows");
    Vec<T> out(rows_, uninitialised);
    for (std::size_t i = 0; i < rows_; ++i) out[i] = detail::max_kernel(row_data(i), cols_);
    return out;
}

template <Scalar T>
Vec<T> Matrix<T>::min_cols() const {
    if (rows_ == 0) throw EmptyMatrixError("Matrix::min_cols");
    Vec<T> out(cols_, uninitialised);
    for (std::size_t j = 0; j < cols_; ++j) {
        out[j] = data_[arg_best(data_ + j, rows_, cols_, [](T a, T b) { return a < b; }) * cols_ + j];
    }
    return out;
}

template <Scalar T>
Vec<T> Matrix<T>::max_cols() const {
    if (rows_ == 0) throw EmptyMatrixError("Matrix::max_cols");
    Vec<T> out(cols_, uninitialised);
    for (std::size_t j = 0; j < cols_; ++j) {
        out[j] = data_[arg_best(data_ + j, rows_, cols_, [](T a, T b) { return a > b; }) * cols_ + j];
    }
    return out;
}

template <Scalar T>
std::vector<std::size_t> Matrix<T>::argmin_rows() const {
    if (cols_ == 0) throw EmptyMatrixError("Matrix::argmin_rows");
    std::vector<std::size_t> out(rows_);
    for (std::size_t i = 0; i < rows_; ++i) {
        out[i] = arg_best(row_data(i), cols_, 1, [](T a, T b) { return a < b; });
    }
    return out;
}

template <Scalar T>
std::vector<std::size_t> Matrix<T>::argmax_rows() const {
    if (cols_ == 0) throw EmptyMatrixError("Matrix::argmax_rows");
    std::vector<std::size_t> out(rows_);
    for (std::size_t i = 0; i < rows_; ++i) {
        out[i] = arg_best(row_data(i), cols_, 1, [](T a, T b) { return a > b; });
    }
    return out;
}

template <Scalar T>
std::vector<std::size_t> Matrix<T>::argmin_cols() const {
    if (rows_ == 0) throw EmptyMatrixError("Matrix::argmin_cols");
    std::vector<std::size_t> out(cols_);
    for (std::size_t j = 0; j < cols_; ++j) {
        out[j] = arg_best(data_ + j, rows_, cols_, [](T a, T b) { return a < b; });
    }
    return out;
}

template <Scalar T>
std::vector<std::size_t> Matrix<T>::argmax_cols() const {
    if (rows_ == 0) throw EmptyMatrixError("Matrix::argmax_cols");
    std::vector<std::size_t> out(cols_);
    for (std::size_t j = 0; j < cols_; ++j) {
        out[j] = arg_best(data_ + j, rows_, cols_, [](T a, T b) { return a > b; });
    }
    return out;
}

template <Scalar T>
Vec<T> Matrix<T>::var_rows(bool sample) const {
    if (cols_ == 0) throw EmptyMatrixError("Matrix::var_rows");
    if (sample && cols_ < 2) throw WrongSizeError("Matrix::var_rows (sample=true)", cols_, 2);
    Vec<T> out(rows_, uninitialised);
    for (std::size_t i = 0; i < rows_; ++i) out[i] = line_variance(row_data(i), cols_, 1, sample);
    return out;
}

template <Scalar T>
Vec<T> Matrix<T>::var_cols(bool sample) const {
    if (rows_ == 0) throw EmptyMatrixError("Matrix::var_cols");
    if (sample && rows_ < 2) throw WrongSizeError("Matrix::var_cols (sample=true)", rows_, 2);
    Vec<T> out(cols_, uninitialised);
    for (std::size_t j = 0; j < cols_; ++j) out[j] = line_variance(data_ + j, rows_, cols_, sample);
    return out;
}

template <Scalar T>
Vec<T> Matrix<T>::std_rows(bool sample) const {
    Vec<T> v = var_rows(sample);
    v.apply([](T x) { return std::sqrt(x); });
    return v;
}

template <Scalar T>
Vec<T> Matrix<T>::std_cols(bool sample) const {
    Vec<T> v = var_cols(sample);
    v.apply([](T x) { return std::sqrt(x); });
    return v;
}

template <Scalar T>
std::pair<std::size_t, std::size_t> Matrix<T>::argmin() const {
    if (size() == 0) throw EmptyMatrixError("Matrix::argmin");
    const std::size_t k = arg_best(data_, size(), 1, [](T a, T b) { return a < b; });
    return {k / cols_, k % cols_};
}

template <Scalar T>
std::pair<std::size_t, std::size_t> Matrix<T>::argmax() const {
    if (size() == 0) throw EmptyMatrixError("Matrix::argmax");
    const std::size_t k = arg_best(data_, size(), 1, [](T a, T b) { return a > b; });
    return {k / cols_, k % cols_};
}

template <Scalar T>
Matrix<T>& Matrix<T>::operator+=(T k) noexcept {
    apply_kernel(data_, size(), [k](T p) { return p + k; });
    return *this;
}

template <Scalar T>
Matrix<T>& Matrix<T>::operator-=(T k) noexcept {
    apply_kernel(data_, size(), [k](T p) { return p - k; });
    return *this;
}

template class Matrix<float>;
template class Matrix<double>;

#define YATRICES_INSTANTIATE_MATRIX(T)                                                        \
    template Matrix<T> operator+<T>(const Matrix<T>&, const Matrix<T>&);                      \
    template Matrix<T> operator-<T>(const Matrix<T>&, const Matrix<T>&);                      \
    template Matrix<T> operator-<T>(const Matrix<T>&);                                        \
    template Matrix<T> operator*<T>(const Matrix<T>&, T);                                     \
    template Matrix<T> operator*<T>(T, const Matrix<T>&);                                     \
    template Matrix<T> operator/<T>(const Matrix<T>&, T);                                     \
    template Matrix<T> hadamard<T>(const Matrix<T>&, const Matrix<T>&);                       \
    template bool operator== <T>(const Matrix<T>&, const Matrix<T>&) noexcept;                \
    template void add_to_rows<T>(Matrix<T>&, const Vec<T>&);                                  \
    template void subtract_from_rows<T>(Matrix<T>&, const Vec<T>&);                           \
    template Vec<T> centre_columns<T>(Matrix<T>&);                                            \
    template bool allclose<T>(const Matrix<T>&, const Matrix<T>&, T, T) noexcept;             \
    template std::string to_string<T>(const Matrix<T>&, int);                                 \
    template std::ostream& operator<< <T>(std::ostream&, const Matrix<T>&);

YATRICES_INSTANTIATE_MATRIX(float)
YATRICES_INSTANTIATE_MATRIX(double)

#undef YATRICES_INSTANTIATE_MATRIX

}
