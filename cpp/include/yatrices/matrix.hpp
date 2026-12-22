#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iosfwd>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "yatrices/vector.hpp"

namespace yatrices {

template <Scalar T>
class Matrix {
public:
    using value_type = T;
    static constexpr std::size_t alignment = Vec<T>::alignment;

    Matrix() noexcept = default;
    Matrix(std::size_t rows, std::size_t cols);
    Matrix(std::size_t rows, std::size_t cols, T value);
    Matrix(std::size_t rows, std::size_t cols, UninitialisedTag);
    Matrix(std::initializer_list<std::initializer_list<T>> rows);

    Matrix(const Matrix& other);
    Matrix(Matrix&& other) noexcept;
    Matrix& operator=(const Matrix& other);
    Matrix& operator=(Matrix&& other) noexcept;
    ~Matrix();

    void swap(Matrix& other) noexcept;

    [[nodiscard]] static Matrix zeros(std::size_t rows, std::size_t cols);
    [[nodiscard]] static Matrix ones(std::size_t rows, std::size_t cols);
    [[nodiscard]] static Matrix full(std::size_t rows, std::size_t cols, T value);
    [[nodiscard]] static Matrix identity(std::size_t n);
    [[nodiscard]] static Matrix diag(const Vec<T>& d);
    [[nodiscard]] static Matrix random(std::size_t rows, std::size_t cols, std::uint64_t seed,
                                       T low = T{0}, T high = T{1});

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] std::size_t size() const noexcept { return rows_ * cols_; }
    [[nodiscard]] bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }
    [[nodiscard]] bool is_square() const noexcept { return rows_ == cols_; }

    void reshape(std::size_t m, std::size_t n);
    [[nodiscard]] Vec<T> flatten() const;

    T& operator()(std::size_t i, std::size_t j) YATRICES_INDEX_NOEXCEPT {
        YATRICES_CHECK_AXIS("Matrix()", "row", i, rows_);
        YATRICES_CHECK_AXIS("Matrix()", "column", j, cols_);
        return data_[i * cols_ + j];
    }
    const T& operator()(std::size_t i, std::size_t j) const YATRICES_INDEX_NOEXCEPT {
        YATRICES_CHECK_AXIS("Matrix()", "row", i, rows_);
        YATRICES_CHECK_AXIS("Matrix()", "column", j, cols_);
        return data_[i * cols_ + j];
    }
    T&       at(std::size_t i, std::size_t j);
    const T& at(std::size_t i, std::size_t j) const;

    T*       data() noexcept       { return data_; }
    const T* data() const noexcept { return data_; }
    // row_data(rows()) is allowed: it is the end pointer, one past the last row.
    T* row_data(std::size_t i) YATRICES_INDEX_NOEXCEPT {
        YATRICES_CHECK_AXIS("Matrix::row_data", "row", i, rows_ + 1);
        return data_ + i * cols_;
    }
    const T* row_data(std::size_t i) const YATRICES_INDEX_NOEXCEPT {
        YATRICES_CHECK_AXIS("Matrix::row_data", "row", i, rows_ + 1);
        return data_ + i * cols_;
    }
    T*       begin() noexcept       { return data_; }
    T*       end() noexcept         { return data_ + size(); }
    const T* begin() const noexcept { return data_; }
    const T* end() const noexcept   { return data_ + size(); }

    void fill(T value) noexcept;
    void scale(T alpha) noexcept;
    Matrix& operator+=(const Matrix& other);
    Matrix& operator-=(const Matrix& other);
    Matrix& operator*=(T alpha) noexcept;
    Matrix& operator/=(T alpha) noexcept;

    template <std::invocable<T> F>
    Matrix& apply(F f) {
        const std::size_t n = size();
        for (std::size_t k = 0; k < n; ++k) data_[k] = static_cast<T>(f(data_[k]));
        return *this;
    }

    [[nodiscard]] Matrix transposed() const;
    void transpose_in_place();

    [[nodiscard]] T trace() const;

    [[nodiscard]] Vec<T> diagonal(std::ptrdiff_t k = 0) const;
    void set_diagonal(const Vec<T>& d, std::ptrdiff_t k = 0);

    [[nodiscard]] VecView<T>       row(std::size_t i);
    [[nodiscard]] VecView<const T> row(std::size_t i) const;
    [[nodiscard]] Vec<T>           col(std::size_t j) const;

    void swap_rows(std::size_t i, std::size_t j) YATRICES_INDEX_NOEXCEPT;
    void scale_row(std::size_t i, T alpha) YATRICES_INDEX_NOEXCEPT;
    void add_row_multiple(std::size_t target, std::size_t source, T alpha) YATRICES_INDEX_NOEXCEPT;

    [[nodiscard]] T sum() const noexcept;
    [[nodiscard]] T mean() const;
    [[nodiscard]] T min() const;
    [[nodiscard]] T max() const;
    [[nodiscard]] T max_abs() const;
    [[nodiscard]] bool all_finite() const noexcept;

    [[nodiscard]] Vec<T> sum_rows() const;
    [[nodiscard]] Vec<T> sum_cols() const;
    [[nodiscard]] Vec<T> mean_rows() const;
    [[nodiscard]] Vec<T> mean_cols() const;

    // ---- Pieces ----------------------------------------------------------------------
    // A copy of the h x w block whose top-left corner is (i, j).
    [[nodiscard]] Matrix block(std::size_t i, std::size_t j, std::size_t h, std::size_t w) const;
    // Overwrite the block whose top-left corner is (i, j) with B.
    void set_block(std::size_t i, std::size_t j, const Matrix& B);
    void set_row(std::size_t i, const Vec<T>& values);
    void set_col(std::size_t j, const Vec<T>& values);

    // ---- Growing and shrinking (each one copies the matrix once) ---------------------
    void insert_row(std::size_t i, const Vec<T>& values);
    void insert_col(std::size_t j, const Vec<T>& values);
    void append_row(const Vec<T>& values) { insert_row(rows_, values); }
    void append_col(const Vec<T>& values) { insert_col(cols_, values); }
    void erase_row(std::size_t i);
    void erase_col(std::size_t j);

    // ---- One answer per row or per column --------------------------------------------
    [[nodiscard]] Vec<T> min_rows() const;
    [[nodiscard]] Vec<T> min_cols() const;
    [[nodiscard]] Vec<T> max_rows() const;
    [[nodiscard]] Vec<T> max_cols() const;
    [[nodiscard]] std::vector<std::size_t> argmin_rows() const;
    [[nodiscard]] std::vector<std::size_t> argmin_cols() const;
    [[nodiscard]] std::vector<std::size_t> argmax_rows() const;
    [[nodiscard]] std::vector<std::size_t> argmax_cols() const;
    [[nodiscard]] Vec<T> var_rows(bool sample = true) const;
    [[nodiscard]] Vec<T> var_cols(bool sample = true) const;
    [[nodiscard]] Vec<T> std_rows(bool sample = true) const;
    [[nodiscard]] Vec<T> std_cols(bool sample = true) const;
    // (row, column) of the smallest / largest element; the first NaN wins.
    [[nodiscard]] std::pair<std::size_t, std::size_t> argmin() const;
    [[nodiscard]] std::pair<std::size_t, std::size_t> argmax() const;

    Matrix& operator+=(T k) noexcept;
    Matrix& operator-=(T k) noexcept;

private:
    T* data_ = nullptr;
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
};

template <Scalar T> [[nodiscard]] Matrix<T> operator+(const Matrix<T>& a, const Matrix<T>& b);
template <Scalar T> [[nodiscard]] Matrix<T> operator-(const Matrix<T>& a, const Matrix<T>& b);
template <Scalar T> [[nodiscard]] Matrix<T> operator-(const Matrix<T>& a);
template <Scalar T> [[nodiscard]] Matrix<T> operator*(const Matrix<T>& a, non_deduced_t<T> alpha);
template <Scalar T> [[nodiscard]] Matrix<T> operator*(non_deduced_t<T> alpha, const Matrix<T>& a);
template <Scalar T> [[nodiscard]] Matrix<T> operator/(const Matrix<T>& a, non_deduced_t<T> alpha);

template <Scalar T> [[nodiscard]] inline Matrix<T> operator+(Matrix<T>&& a, const Matrix<T>& b) { a += b;        return std::move(a); }
template <Scalar T> [[nodiscard]] inline Matrix<T> operator+(const Matrix<T>& a, Matrix<T>&& b) { b += a;        return std::move(b); }
template <Scalar T> [[nodiscard]] inline Matrix<T> operator+(Matrix<T>&& a, Matrix<T>&& b)      { a += b;        return std::move(a); }
template <Scalar T> [[nodiscard]] inline Matrix<T> operator-(Matrix<T>&& a, const Matrix<T>& b) { a -= b;        return std::move(a); }
template <Scalar T> [[nodiscard]] inline Matrix<T> operator-(Matrix<T>&& a)                     { a.scale(T{-1}); return std::move(a); }
template <Scalar T> [[nodiscard]] inline Matrix<T> operator*(Matrix<T>&& a, non_deduced_t<T> alpha) { a *= alpha; return std::move(a); }
template <Scalar T> [[nodiscard]] inline Matrix<T> operator*(non_deduced_t<T> alpha, Matrix<T>&& a) { a *= alpha; return std::move(a); }
template <Scalar T> [[nodiscard]] inline Matrix<T> operator/(Matrix<T>&& a, non_deduced_t<T> alpha) { a /= alpha; return std::move(a); }

template <Scalar T>
[[nodiscard]] Matrix<T> hadamard(const Matrix<T>& A, const Matrix<T>& B);

template <Scalar T>
[[nodiscard]] bool operator==(const Matrix<T>& A, const Matrix<T>& B) noexcept;

template <Scalar T> void add_to_rows(Matrix<T>& A, const Vec<T>& v);
template <Scalar T> void subtract_from_rows(Matrix<T>& A, const Vec<T>& v);

template <Scalar T> Vec<T> centre_columns(Matrix<T>& A);

template <Scalar T>
[[nodiscard]] bool allclose(const Matrix<T>& A, const Matrix<T>& B,
                            non_deduced_t<T> rtol = default_tolerance<T>(),
                            non_deduced_t<T> atol = default_tolerance<T>()) noexcept;

template <Scalar T>
[[nodiscard]] std::string to_string(const Matrix<T>& A,
                                    int digits = std::numeric_limits<T>::digits10);

template <Scalar T>
std::ostream& operator<<(std::ostream& os, const Matrix<T>& A);

extern template class Matrix<float>;
extern template class Matrix<double>;

using Matrixf = Matrix<float>;
using Matrixd = Matrix<double>;

}
