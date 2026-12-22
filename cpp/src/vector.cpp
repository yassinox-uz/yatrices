#include "yatrices/vector.hpp"

#include "yatrices/errors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <new>
#include <random>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "internal.hpp"

namespace yatrices {
namespace {

using detail::aligned;
using detail::allocate;
using detail::apply_kernel;
using detail::map_kernel;
using detail::release;
using detail::sum_map_kernel;
using detail::sum_zip_kernel;
using detail::update_kernel;
using detail::zip_kernel;

[[noreturn]] void throw_size_mismatch(const char* who, std::size_t a, std::size_t b) {
    throw SizeMismatchError(who, a, b);
}

void check_range(const char* who, std::size_t first, std::size_t last, std::size_t size) {
    if (last > size) {
        throw InvalidArgumentError(who, "the end " + std::to_string(last) +
                                            " is past the end of a vector of size " +
                                            std::to_string(size) + ".");
    }
    if (first > last) {
        throw InvalidArgumentError(who, "the start " + std::to_string(first) +
                                            " comes after the end " + std::to_string(last) +
                                            ".");
    }
}

template <typename A, typename B>
bool overlaps(const A* a, std::size_t na, const B* b, std::size_t nb) noexcept {
    if (na == 0 || nb == 0) return false;
    const std::less<const void*> before;
    return before(a, b + nb) && before(b, a + na);
}

}

static_assert(Vec<double>::alignment == detail::kAlignment,
              "Vec::alignment and the allocator must agree");

template <Scalar T>
Vec<T>::Vec(std::size_t n) : data_(allocate<T>(n)), size_(n), capacity_(n) {
    if (n != 0) std::memset(data_, 0, n * sizeof(T));
}

template <Scalar T>
Vec<T>::Vec(std::size_t n, T value) : data_(allocate<T>(n)), size_(n), capacity_(n) {
    detail::fill_kernel(aligned(data_), n, value);
}

template <Scalar T>
Vec<T>::Vec(std::size_t n, UninitialisedTag)
    : data_(allocate<T>(n)), size_(n), capacity_(n) {}

template <Scalar T>
Vec<T>::Vec(std::initializer_list<T> xs)
    : data_(allocate<T>(xs.size())), size_(xs.size()), capacity_(xs.size()) {
    std::copy(xs.begin(), xs.end(), data_);
}

template <Scalar T>
Vec<T>::Vec(const Vec& other)
    : data_(allocate<T>(other.size_)), size_(other.size_), capacity_(other.size_) {
    if (size_ != 0) std::memcpy(data_, other.data_, size_ * sizeof(T));
}

template <Scalar T>
Vec<T>::Vec(Vec&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      capacity_(std::exchange(other.capacity_, 0)) {}

template <Scalar T>
Vec<T>& Vec<T>::operator=(const Vec& other) {
    if (this == &other) return *this;
    if (capacity_ >= other.size_) {
        if (other.size_ != 0) std::memcpy(data_, other.data_, other.size_ * sizeof(T));
        size_ = other.size_;
    } else {
        Vec copy(other);
        swap(copy);
    }
    return *this;
}

template <Scalar T>
Vec<T>& Vec<T>::operator=(Vec&& other) noexcept {
    if (this != &other) {
        release(data_);
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
}

template <Scalar T>
Vec<T>::~Vec() {
    release(data_);
}

template <Scalar T>
void Vec<T>::swap(Vec& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(size_, other.size_);
    std::swap(capacity_, other.capacity_);
}

template <Scalar T>
void Vec<T>::reallocate(std::size_t new_capacity) {
    T* fresh = allocate<T>(new_capacity);
    if (size_ != 0) std::memcpy(fresh, data_, size_ * sizeof(T));
    release(data_);
    data_ = fresh;
    capacity_ = new_capacity;
}

template <Scalar T>
std::size_t Vec<T>::grown_capacity(std::size_t needed) const noexcept {
    return std::max({needed, 2 * capacity_, std::size_t{8}});
}

template <Scalar T>
void Vec<T>::reserve(std::size_t n) {
    if (n > capacity_) reallocate(n);
}

template <Scalar T>
void Vec<T>::resize(std::size_t n, T value) {
    if (n > capacity_) reallocate(grown_capacity(n));
    if (n > size_) detail::fill_kernel(data_ + size_, n - size_, value);
    size_ = n;
}

template <Scalar T>
void Vec<T>::push_back(T value) {
    if (size_ == capacity_) reallocate(grown_capacity(size_ + 1));
    data_[size_] = value;
    ++size_;
}

template <Scalar T>
void Vec<T>::pop_back() {
    if (size_ == 0) throw EmptyVectorError("Vec::pop_back");
    --size_;
}

template <Scalar T>
void Vec<T>::append(const Vec& other) {
    const std::size_t n = other.size_;
    if (n == 0) return;
    if (size_ + n > capacity_) reallocate(grown_capacity(size_ + n));
    std::memcpy(data_ + size_, other.data_, n * sizeof(T));
    size_ += n;
}

template <Scalar T>
void Vec<T>::shrink_to_fit() {
    if (capacity_ == size_) return;
    if (size_ == 0) {
        release(data_);
        data_ = nullptr;
        capacity_ = 0;
        return;
    }
    reallocate(size_);
}

template <Scalar T>
VecView<T> Vec<T>::view(std::size_t first, std::size_t last) {
    check_range("Vec::view", first, last, size_);
    return VecView<T>(data_ + first, last - first);
}

template <Scalar T>
VecView<const T> Vec<T>::view(std::size_t first, std::size_t last) const {
    check_range("Vec::view", first, last, size_);
    return VecView<const T>(data_ + first, last - first);
}

template <Scalar T>
Vec<T> Vec<T>::slice(std::size_t first, std::size_t last, std::size_t step) const {
    if (step == 0) throw InvalidArgumentError("Vec::slice", "the step must be at least 1.");
    check_range("Vec::slice", first, last, size_);
    const std::size_t count = (last - first + step - 1) / step;
    Vec out(count, uninitialised);
    T* o = out.data_;
    const T* src = data_ + first;
    detail::for_each_index(count, [o, src, step](std::size_t k) { o[k] = src[k * step]; });
    return out;
}

template <Scalar T>
Vec<T> Vec<T>::head(std::size_t n) const {
    if (n > size_) throw InvalidArgumentError("Vec::head", "asked for " + std::to_string(n) +
                                                  " elements of a vector of size " +
                                                  std::to_string(size_) + ".");
    return slice(0, n);
}

template <Scalar T>
Vec<T> Vec<T>::tail(std::size_t n) const {
    if (n > size_) throw InvalidArgumentError("Vec::tail", "asked for " + std::to_string(n) +
                                                  " elements of a vector of size " +
                                                  std::to_string(size_) + ".");
    return slice(size_ - n, size_);
}

template <Scalar T>
Vec<T> Vec<T>::reversed() const {
    Vec out(size_, uninitialised);
    T* o = out.data_;
    const T* src = data_;
    const std::size_t n = size_;
    detail::for_each_index(n, [o, src, n](std::size_t i) { o[i] = src[n - 1 - i]; });
    return out;
}

template <Scalar T>
void Vec<T>::reverse() noexcept {
    std::reverse(data_, data_ + size_);
}

template <Scalar T>
template <Scalar U>
Vec<U> Vec<T>::cast() const {
    Vec<U> out(size_, uninitialised);
    U* o = out.data();
    const T* src = data_;
    detail::for_each_index(size_, [o, src](std::size_t i) { o[i] = static_cast<U>(src[i]); });
    return out;
}

template <Scalar T>
Vec<T>& Vec<T>::operator+=(T k) noexcept {
    apply_kernel(aligned(data_), size_, [k](T p) { return p + k; });
    return *this;
}

template <Scalar T>
Vec<T>& Vec<T>::operator-=(T k) noexcept {
    apply_kernel(aligned(data_), size_, [k](T p) { return p - k; });
    return *this;
}

template <Scalar T>
void Vec<T>::insert(std::size_t i, T value) {
    if (i > size_) throw IndexError("Vec::insert", i, size_ + 1);
    if (size_ == capacity_) reallocate(grown_capacity(size_ + 1));
    std::memmove(data_ + i + 1, data_ + i, (size_ - i) * sizeof(T));
    data_[i] = value;
    ++size_;
}

template <Scalar T>
void Vec<T>::insert(std::size_t i, const Vec& values) {
    if (i > size_) throw IndexError("Vec::insert", i, size_ + 1);
    const std::size_t k = values.size_;
    if (k == 0) return;
    if (this == &values) {
        const Vec copy(values);
        insert(i, copy);
        return;
    }
    if (size_ + k > capacity_) reallocate(grown_capacity(size_ + k));
    std::memmove(data_ + i + k, data_ + i, (size_ - i) * sizeof(T));
    std::memcpy(data_ + i, values.data_, k * sizeof(T));
    size_ += k;
}

template <Scalar T>
void Vec<T>::erase(std::size_t i) {
    if (i >= size_) throw IndexError("Vec::erase", i, size_);
    std::memmove(data_ + i, data_ + i + 1, (size_ - i - 1) * sizeof(T));
    --size_;
}

template <Scalar T>
void Vec<T>::erase(std::size_t first, std::size_t last) {
    check_range("Vec::erase", first, last, size_);
    if (first == last) return;
    std::memmove(data_ + first, data_ + last, (size_ - last) * sizeof(T));
    size_ -= last - first;
}

template <Scalar T>
Vec<T>& Vec<T>::operator*=(const Vec& other) {
    if (other.size_ != size_) throw_size_mismatch("Vec::operator*= (element-wise)", size_, other.size_);
    for (std::size_t i = 0; i < size_; ++i) data_[i] *= other.data_[i];
    return *this;
}

template <Scalar T>
Vec<T>& Vec<T>::operator/=(const Vec& other) {
    if (other.size_ != size_) throw_size_mismatch("Vec::operator/= (element-wise)", size_, other.size_);
    for (std::size_t i = 0; i < size_; ++i) data_[i] /= other.data_[i];
    return *this;
}

template <Scalar T>
T& Vec<T>::at(std::size_t i) {
    if (i >= size_) throw IndexError("Vec::at", i, size_);
    return data_[i];
}

template <Scalar T>
const T& Vec<T>::at(std::size_t i) const {
    if (i >= size_) throw IndexError("Vec::at", i, size_);
    return data_[i];
}

template <Scalar T>
void Vec<T>::fill(T value) noexcept {
    detail::fill_kernel(aligned(data_), size_, value);
}

template <Scalar T>
void Vec<T>::scale(T alpha) noexcept {
    apply_kernel(aligned(data_), size_, [alpha](T p) { return p * alpha; });
}

template <Scalar T>
void Vec<T>::axpy(T alpha, const Vec& x) {
    if (size_ != x.size_) throw_size_mismatch("Vec::axpy", size_, x.size_);
    if (size_ == 0) return;
    if (this == &x) {
        apply_kernel(aligned(data_), size_, [alpha](T p) { return p + alpha * p; });
        return;
    }
    detail::axpy_kernel(aligned(data_), aligned(x.data_), alpha, size_);
}

template <Scalar T>
T Vec<T>::dot(const Vec& other) const {
    if (size_ != other.size_) throw_size_mismatch("Vec::dot", size_, other.size_);
    if (size_ == 0) return T{0};
    return detail::dot_kernel(aligned(data_), aligned(other.data_), size_);
}

template <Scalar T>
Vec<T>& Vec<T>::operator+=(const Vec& other) {
    if (size_ != other.size_) throw_size_mismatch("Vec::operator+=", size_, other.size_);
    if (size_ == 0) return *this;
    if (this == &other) {
        apply_kernel(aligned(data_), size_, [](T p) { return p + p; });
        return *this;
    }
    update_kernel(aligned(data_), aligned(other.data_), size_, [](T p, T q) { return p + q; });
    return *this;
}

template <Scalar T>
Vec<T>& Vec<T>::operator-=(const Vec& other) {
    if (size_ != other.size_) throw_size_mismatch("Vec::operator-=", size_, other.size_);
    if (size_ == 0) return *this;
    if (this == &other) {
        apply_kernel(aligned(data_), size_, [](T p) { return p - p; });
        return *this;
    }
    update_kernel(aligned(data_), aligned(other.data_), size_, [](T p, T q) { return p - q; });
    return *this;
}

template <Scalar T>
Vec<T>& Vec<T>::operator*=(T alpha) noexcept {
    scale(alpha);
    return *this;
}

template <Scalar T>
Vec<T>& Vec<T>::operator/=(T alpha) noexcept {
    apply_kernel(aligned(data_), size_, [alpha](T p) { return p / alpha; });
    return *this;
}

template <Scalar T>
T Vec<T>::norm1() const noexcept {
    if (size_ == 0) return T{0};
    return sum_map_kernel(aligned(data_), size_, [](T v) { return std::fabs(v); });
}

template <Scalar T>
T Vec<T>::norm_inf() const noexcept {
    return detail::max_abs_kernel(aligned(data_), size_);
}

template <Scalar T>
T Vec<T>::norm2() const noexcept {
    if (size_ == 0) return T{0};
    const T sumsq = sum_map_kernel(aligned(data_), size_, [](T v) { return v * v; });
    constexpr T lowest_safe = std::numeric_limits<T>::min() / std::numeric_limits<T>::epsilon();
    if (std::isfinite(sumsq) && sumsq >= lowest_safe) return std::sqrt(sumsq);

    const T m = norm_inf();
    if (m == T{0} || !std::isfinite(m)) return m;
    const T total = sum_map_kernel(aligned(data_), size_, [m](T v) {
        const T r = v / m;
        return r * r;
    });
    return m * std::sqrt(total);
}

template <Scalar T>
T Vec<T>::sum() const noexcept {
    if (size_ == 0) return T{0};
    return sum_map_kernel(aligned(data_), size_, [](T v) { return v; });
}

template <Scalar T>
T Vec<T>::mean() const {
    if (size_ == 0) throw EmptyVectorError("Vec::mean");
    return sum() / static_cast<T>(size_);
}

template <Scalar T>
T Vec<T>::min() const {
    if (size_ == 0) throw EmptyVectorError("Vec::min");
    return detail::min_kernel(aligned(data_), size_);
}

template <Scalar T>
T Vec<T>::max() const {
    if (size_ == 0) throw EmptyVectorError("Vec::max");
    return detail::max_kernel(aligned(data_), size_);
}

template <Scalar T>
Vec<T> operator+(const Vec<T>& a, const Vec<T>& b) {
    if (a.size() != b.size()) throw_size_mismatch("operator+", a.size(), b.size());
    Vec<T> out(a.size(), uninitialised);
    if (!a.empty()) {
        zip_kernel(aligned(out.data()), aligned(a.data()), aligned(b.data()), a.size(),
                   [](T p, T q) { return p + q; });
    }
    return out;
}

template <Scalar T>
Vec<T> operator-(const Vec<T>& a, const Vec<T>& b) {
    if (a.size() != b.size()) throw_size_mismatch("operator-", a.size(), b.size());
    Vec<T> out(a.size(), uninitialised);
    if (!a.empty()) {
        zip_kernel(aligned(out.data()), aligned(a.data()), aligned(b.data()), a.size(),
                   [](T p, T q) { return p - q; });
    }
    return out;
}

template <Scalar T>
Vec<T> operator-(const Vec<T>& a) {
    Vec<T> out(a.size(), uninitialised);
    if (!a.empty()) {
        map_kernel(aligned(out.data()), aligned(a.data()), a.size(), [](T p) { return -p; });
    }
    return out;
}

template <Scalar T>
Vec<T> operator*(const Vec<T>& a, non_deduced_t<T> alpha) {
    Vec<T> out(a.size(), uninitialised);
    if (!a.empty()) {
        map_kernel(aligned(out.data()), aligned(a.data()), a.size(),
                   [alpha](T p) { return p * alpha; });
    }
    return out;
}

template <Scalar T>
Vec<T> operator*(non_deduced_t<T> alpha, const Vec<T>& a) { return a * alpha; }

template <Scalar T>
Vec<T> operator/(const Vec<T>& a, non_deduced_t<T> alpha) {
    Vec<T> out(a.size(), uninitialised);
    if (!a.empty()) {
        map_kernel(aligned(out.data()), aligned(a.data()), a.size(),
                   [alpha](T p) { return p / alpha; });
    }
    return out;
}

template <Scalar T>
Vec<T> operator+(const Vec<T>& a, non_deduced_t<T> k) {
    Vec<T> out(a.size(), uninitialised);
    map_kernel(aligned(out.data()), aligned(a.data()), a.size(), [k](T p) { return p + k; });
    return out;
}

template <Scalar T>
Vec<T> operator+(non_deduced_t<T> k, const Vec<T>& a) { return a + k; }

template <Scalar T>
Vec<T> operator-(const Vec<T>& a, non_deduced_t<T> k) {
    Vec<T> out(a.size(), uninitialised);
    map_kernel(aligned(out.data()), aligned(a.data()), a.size(), [k](T p) { return p - k; });
    return out;
}

template <Scalar T>
Vec<T> operator-(non_deduced_t<T> k, const Vec<T>& a) {
    Vec<T> out(a.size(), uninitialised);
    map_kernel(aligned(out.data()), aligned(a.data()), a.size(), [k](T p) { return k - p; });
    return out;
}

template <Scalar T>
Vec<T> concat(const Vec<T>& a, const Vec<T>& b) {
    Vec<T> out(a.size() + b.size(), uninitialised);
    if (!a.empty()) std::memcpy(out.data(), a.data(), a.size() * sizeof(T));
    if (!b.empty()) std::memcpy(out.data() + a.size(), b.data(), b.size() * sizeof(T));
    return out;
}

namespace {

template <Scalar T, typename Op>
Vec<T> map_new(const Vec<T>& v, Op op) {
    Vec<T> out(v.size(), uninitialised);
    map_kernel(aligned(out.data()), aligned(v.data()), v.size(), op);
    return out;
}

}

template <Scalar T>
Vec<T> abs(const Vec<T>& v) { return map_new(v, [](T p) { return std::fabs(p); }); }

template <Scalar T>
Vec<T> sqrt(const Vec<T>& v) { return map_new(v, [](T p) { return std::sqrt(p); }); }

template <Scalar T>
Vec<T> exp(const Vec<T>& v) { return map_new(v, [](T p) { return std::exp(p); }); }

template <Scalar T>
Vec<T> log(const Vec<T>& v) { return map_new(v, [](T p) { return std::log(p); }); }

template <Scalar T>
Vec<T> square(const Vec<T>& v) { return map_new(v, [](T p) { return p * p; }); }

template <Scalar T>
Vec<T> pow(const Vec<T>& v, non_deduced_t<T> power) {
    return map_new(v, [power](T p) { return std::pow(p, power); });
}

template <Scalar T>
Vec<T> clip(const Vec<T>& v, non_deduced_t<T> low, non_deduced_t<T> high) {
    if (!(low <= high)) {
        throw InvalidArgumentError("clip", "the lower bound must not be above the upper bound.");
    }
    return map_new(v, [low, high](T p) { return p < low ? low : (high < p ? high : p); });
}

template <Scalar T>
Vec<T> sign(const Vec<T>& v) {
    return map_new(v, [](T p) {
        if (p != p) return p;
        return static_cast<T>((T{0} < p) - (p < T{0}));
    });
}

template <Scalar T>
T logsumexp(const Vec<T>& v) {
    if (v.empty()) return -std::numeric_limits<T>::infinity();
    if (v.has_nan()) return std::numeric_limits<T>::quiet_NaN();
    const T m = v.max();
    if (!std::isfinite(m)) return m;
    const T s = sum_map_kernel(aligned(v.data()), v.size(), [m](T p) { return std::exp(p - m); });
    return m + std::log(s);
}

template <Scalar T>
Vec<T> softmax(const Vec<T>& v) {
    Vec<T> out(v.size(), uninitialised);
    if (v.empty()) return out;
    if (v.has_nan()) {
        out.fill(std::numeric_limits<T>::quiet_NaN());
        return out;
    }
    const T m = v.max();
    if (m == -std::numeric_limits<T>::infinity()) {
        out.fill(std::numeric_limits<T>::quiet_NaN());
        return out;
    }
    if (m == std::numeric_limits<T>::infinity()) {
        const T* src = v.data();
        const T winners = static_cast<T>(
            detail::count_kernel(v.size(), [src, m](std::size_t i) { return src[i] == m; }));
        map_kernel(aligned(out.data()), aligned(v.data()), v.size(),
                   [m, winners](T p) { return p == m ? T{1} / winners : T{0}; });
        return out;
    }
    map_kernel(aligned(out.data()), aligned(v.data()), v.size(), [m](T p) { return std::exp(p - m); });
    const T s = out.sum();
    out /= s;
    return out;
}

template <Scalar T>
Vec<T> log_softmax(const Vec<T>& v) {
    const T lse = logsumexp(v);
    return map_new(v, [lse](T p) { return p - lse; });
}

template <Scalar T>
Vec<T> sigmoid(const Vec<T>& v) {
    return map_new(v, [](T p) {
        if (p >= T{0}) return T{1} / (T{1} + std::exp(-p));
        const T e = std::exp(p);
        return e / (T{1} + e);
    });
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
E& VecView<E>::at(std::size_t i) const {
    if (i >= size_) throw IndexError("VecView::at", i, size_);
    return data_[i];
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
VecView<E> VecView<E>::subview(std::size_t first, std::size_t last) const {
    check_range("VecView::subview", first, last, size_);
    return VecView(data_ + first, last - first);
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
Vec<std::remove_const_t<E>> VecView<E>::to_vec() const {
    Vec<value_type> out(size_, uninitialised);
    if (size_ != 0) std::memcpy(out.data(), data_, size_ * sizeof(value_type));
    return out;
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
std::remove_const_t<E> VecView<E>::sum() const noexcept {
    if (size_ == 0) return value_type{0};
    return sum_map_kernel(data_, size_, [](value_type v) { return v; });
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
std::remove_const_t<E> VecView<E>::dot(VecView<const value_type> other) const {
    if (size_ != other.size()) throw_size_mismatch("VecView::dot", size_, other.size());
    if (size_ == 0) return value_type{0};
    const value_type* a = data_;
    const value_type* b = other.data();
    if (a == b) return sum_map_kernel(a, size_, [](value_type v) { return v * v; });
    return detail::sum_index<value_type>(size_, [a, b](std::size_t i) { return a[i] * b[i]; });
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
std::remove_const_t<E> VecView<E>::norm2() const noexcept {
    using T = value_type;
    if (size_ == 0) return T{0};
    const T sumsq = sum_map_kernel(data_, size_, [](T v) { return v * v; });
    constexpr T lowest_safe = std::numeric_limits<T>::min() / std::numeric_limits<T>::epsilon();
    if (std::isfinite(sumsq) && sumsq >= lowest_safe) return std::sqrt(sumsq);
    const T m = detail::max_abs_kernel(data_, size_);
    if (m == T{0} || !std::isfinite(m)) return m;
    const T total = sum_map_kernel(data_, size_, [m](T v) {
        const T r = v / m;
        return r * r;
    });
    return m * std::sqrt(total);
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
void VecView<E>::fill(value_type value) const noexcept
    requires(!is_const)
{
    detail::fill_kernel(data_, size_, value);
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
void VecView<E>::scale(value_type alpha) const noexcept
    requires(!is_const)
{
    apply_kernel(data_, size_, [alpha](value_type p) { return p * alpha; });
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
void VecView<E>::assign(VecView<const value_type> source) const
    requires(!is_const)
{
    if (size_ != source.size()) throw_size_mismatch("VecView::assign", size_, source.size());
    if (size_ != 0) std::memmove(data_, source.data(), size_ * sizeof(value_type));
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
void VecView<E>::axpy(value_type alpha, VecView<const value_type> x) const
    requires(!is_const)
{
    if (size_ != x.size()) throw_size_mismatch("VecView::axpy", size_, x.size());
    if (size_ == 0) return;
    if (overlaps(data_, size_, x.data(), x.size())) {
        const Vec<value_type> copy = x.to_vec();
        detail::axpy_kernel(data_, copy.data(), alpha, size_);
        return;
    }
    detail::axpy_kernel(data_, x.data(), alpha, size_);
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
const VecView<E>& VecView<E>::operator+=(VecView<const value_type> other) const
    requires(!is_const)
{
    axpy(value_type{1}, other);
    return *this;
}

template <typename E>
    requires Scalar<std::remove_const_t<E>>
const VecView<E>& VecView<E>::operator-=(VecView<const value_type> other) const
    requires(!is_const)
{
    axpy(value_type{-1}, other);
    return *this;
}

template <Scalar T>
Vec<T> hadamard(const Vec<T>& x, const Vec<T>& y) {
    if (x.size() != y.size()) throw_size_mismatch("hadamard", x.size(), y.size());
    Vec<T> out(x.size(), uninitialised);
    if (!x.empty()) {
        zip_kernel(aligned(out.data()), aligned(x.data()), aligned(y.data()), x.size(),
                   [](T p, T q) { return p * q; });
    }
    return out;
}

template <Scalar T>
Vec<T> cross(const Vec<T>& x, const Vec<T>& y) {
    if (x.size() != 3) throw WrongSizeError("cross", x.size(), 3);
    if (y.size() != 3) throw WrongSizeError("cross", y.size(), 3);
    return Vec<T>{x[1] * y[2] - x[2] * y[1],
                  x[2] * y[0] - x[0] * y[2],
                  x[0] * y[1] - x[1] * y[0]};
}

template <Scalar T>
T angle(const Vec<T>& x, const Vec<T>& y) {
    if (x.size() != y.size()) throw_size_mismatch("angle", x.size(), y.size());
    const T nx = x.norm2();
    const T ny = y.norm2();
    if (nx == T{0} || ny == T{0}) throw ZeroVectorError("angle");
    const T c = std::clamp(x.dot(y) / (nx * ny), T{-1}, T{1});
    return std::acos(c);
}

template <Scalar T>
Vec<T> project(const Vec<T>& v, const Vec<T>& onto) {
    if (v.size() != onto.size()) throw_size_mismatch("project", v.size(), onto.size());
    const T uu = onto.dot(onto);
    if (uu == T{0}) throw ZeroVectorError("project");
    const T factor = onto.dot(v) / uu;
    Vec<T> out(onto.size(), uninitialised);
    map_kernel(aligned(out.data()), aligned(onto.data()), onto.size(),
               [factor](T p) { return p * factor; });
    return out;
}

template <Scalar T>
bool allclose(const Vec<T>& x, const Vec<T>& y, non_deduced_t<T> rtol,
              non_deduced_t<T> atol) noexcept {
    if (x.size() != y.size()) return false;
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!approx_equal(x[i], y[i], rtol, atol)) return false;
    }
    return true;
}

template <Scalar T>
bool Vec<T>::all_finite() const noexcept {
    return detail::count_not_finite(aligned(data_), size_) == 0;
}

template <Scalar T>
std::string to_string(const Vec<T>& v, int digits) {
    if (digits < 1) digits = 1;
    std::string out = "[";
    char buf[64];
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i != 0) out += ", ";
        std::snprintf(buf, sizeof buf, "%.*g", digits, static_cast<double>(v[i]));
        out += buf;
    }
    return out + "]";
}

template <Scalar T>
std::ostream& operator<<(std::ostream& os, const Vec<T>& v) {
    return os << to_string(v);
}

template <Scalar T>
Vec<T> Vec<T>::zeros(std::size_t n) {
    return Vec(n);
}

template <Scalar T>
Vec<T> Vec<T>::ones(std::size_t n) {
    return Vec(n, T{1});
}

template <Scalar T>
Vec<T> Vec<T>::full(std::size_t n, T value) {
    return Vec(n, value);
}

template <Scalar T>
Vec<T> Vec<T>::arange(T start, T stop, T step) {
    if (!std::isfinite(start) || !std::isfinite(stop) || !std::isfinite(step)) {
        throw InvalidArgumentError("Vec::arange", "start, stop and step must be finite numbers.");
    }
    if (step == T{0}) throw InvalidArgumentError("Vec::arange", "the step must not be 0.");
    const T steps = std::ceil((stop - start) / step);
    if (!(steps > T{0})) return Vec();
    if (!(steps < static_cast<T>(std::numeric_limits<std::size_t>::max() / sizeof(T)))) {
        throw AllocationSizeError(std::numeric_limits<std::size_t>::max(), sizeof(T));
    }
    const std::size_t n = static_cast<std::size_t>(steps);
    Vec out(n, uninitialised);
    T* o = out.data_;
    detail::for_each_index(n, [o, start, step](std::size_t k) {
        o[k] = start + static_cast<T>(k) * step;
    });
    return out;
}

template <Scalar T>
Vec<T> Vec<T>::random(std::size_t n, std::uint64_t seed, T low, T high) {
    if (!(low < high) || !std::isfinite(low) || !std::isfinite(high) ||
        !std::isfinite(high - low)) {
        throw InvalidArgumentError("Vec::random",
                                   "need finite bounds with low < high and a finite high - low.");
    }
    std::mt19937_64 engine(seed);
    std::uniform_real_distribution<T> draw(low, high);
    Vec out(n, uninitialised);
    for (std::size_t i = 0; i < n; ++i) out.data_[i] = draw(engine);
    return out;
}

template <Scalar T>
Vec<T> Vec<T>::unit(std::size_t n, std::size_t k) {
    if (k >= n) throw IndexError("Vec::unit", k, n);
    Vec e(n);
    e.data_[k] = T{1};
    return e;
}

template <Scalar T>
Vec<T> Vec<T>::linspace(T a, T b, std::size_t n) {
    Vec out(n, uninitialised);
    if (n == 0) return out;
    if (n == 1) {
        out.data_[0] = a;
        return out;
    }
    const T step = (b - a) / static_cast<T>(n - 1);
    T* o = aligned(out.data_);
    detail::for_each_index(n - 1, [o, a, step](std::size_t i) {
        o[i] = a + static_cast<T>(i) * step;
    });
    o[n - 1] = b;
    return out;
}

template <Scalar T>
std::size_t Vec<T>::argmin() const {
    if (size_ == 0) throw EmptyVectorError("Vec::argmin");
    std::size_t best = 0;
    for (std::size_t i = 0; i < size_; ++i) {
        if (std::isnan(data_[i])) return i;
        if (data_[i] < data_[best]) best = i;
    }
    return best;
}

template <Scalar T>
std::size_t Vec<T>::argmax() const {
    if (size_ == 0) throw EmptyVectorError("Vec::argmax");
    std::size_t best = 0;
    for (std::size_t i = 0; i < size_; ++i) {
        if (std::isnan(data_[i])) return i;
        if (data_[i] > data_[best]) best = i;
    }
    return best;
}

template <Scalar T>
T Vec<T>::prod() const noexcept {
    return detail::prod_kernel(aligned(data_), size_);
}

template <Scalar T>
T Vec<T>::variance(bool sample) const {
    if (size_ == 0) throw EmptyVectorError("Vec::variance");
    if (sample && size_ < 2) throw WrongSizeError("Vec::variance (sample)", size_, 2);
    const T m = mean();
    const T ss = sum_map_kernel(aligned(data_), size_, [m](T v) { return (v - m) * (v - m); });
    return ss / static_cast<T>(sample ? size_ - 1 : size_);
}

template <Scalar T>
T Vec<T>::stddev(bool sample) const {
    return std::sqrt(variance(sample));
}

template <Scalar T>
void Vec<T>::normalise() {
    const T n = norm2();
    if (n == T{0}) throw ZeroVectorError("Vec::normalise");
    *this /= n;
}

template <Scalar T>
Vec<T> Vec<T>::normalised() const {
    const T n = norm2();
    if (n == T{0}) throw ZeroVectorError("Vec::normalised");
    return *this / n;
}

template <Scalar T>
std::size_t Vec<T>::count_nonzero(T tol) const noexcept {
    const T* p = aligned(data_);
    return detail::count_kernel(size_, [p, tol](std::size_t i) { return std::fabs(p[i]) > tol; });
}

template <Scalar T>
bool Vec<T>::has_nan() const noexcept {
    return detail::count_nan(aligned(data_), size_) != 0;
}

template <Scalar T>
Vec<T> lincomb(non_deduced_t<T> alpha, const Vec<T>& u, non_deduced_t<T> beta,
               const Vec<T>& v) {
    if (u.size() != v.size()) throw_size_mismatch("lincomb", u.size(), v.size());
    Vec<T> out(u.size(), uninitialised);
    if (!u.empty()) {
        zip_kernel(aligned(out.data()), aligned(u.data()), aligned(v.data()), u.size(),
                   [alpha, beta](T p, T q) { return alpha * p + beta * q; });
    }
    return out;
}

template <Scalar T>
Vec<T> lerp(const Vec<T>& u, const Vec<T>& v, non_deduced_t<T> t) {
    if (u.size() != v.size()) throw_size_mismatch("lerp", u.size(), v.size());
    return lincomb(T{1} - t, u, t, v);
}

template <Scalar T>
T distance(const Vec<T>& x, const Vec<T>& y) {
    if (x.size() != y.size()) throw_size_mismatch("distance", x.size(), y.size());
    if (x.empty()) return T{0};
    const T ss = sum_zip_kernel(aligned(x.data()), aligned(y.data()), x.size(),
                                [](T p, T q) { return (p - q) * (p - q); });
    constexpr T lowest_safe =
        std::numeric_limits<T>::min() / std::numeric_limits<T>::epsilon();
    if (std::isfinite(ss) && ss >= lowest_safe) return std::sqrt(ss);
    if (ss == T{0} && distance_inf(x, y) == T{0}) return T{0};
    return (x - y).norm2();
}

template <Scalar T>
T distance1(const Vec<T>& x, const Vec<T>& y) {
    if (x.size() != y.size()) throw_size_mismatch("distance1", x.size(), y.size());
    if (x.empty()) return T{0};
    return sum_zip_kernel(aligned(x.data()), aligned(y.data()), x.size(),
                          [](T p, T q) { return std::fabs(p - q); });
}

template <Scalar T>
T distance_inf(const Vec<T>& x, const Vec<T>& y) {
    if (x.size() != y.size()) throw_size_mismatch("distance_inf", x.size(), y.size());
    return detail::max_abs_diff_kernel(aligned(x.data()), aligned(y.data()), x.size());
}

template <Scalar T>
T cosine_similarity(const Vec<T>& u, const Vec<T>& v) {
    if (u.size() != v.size()) throw_size_mismatch("cosine_similarity", u.size(), v.size());
    const T nu = u.norm2();
    const T nv = v.norm2();
    if (nu == T{0} || nv == T{0}) throw ZeroVectorError("cosine_similarity");
    return std::clamp(u.dot(v) / (nu * nv), T{-1}, T{1});
}

template <Scalar T>
bool operator==(const Vec<T>& x, const Vec<T>& y) noexcept {
    if (x.size() != y.size()) return false;
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (x[i] != y[i]) return false;
    }
    return true;
}

template class Vec<float>;
template class Vec<double>;
template class VecView<float>;
template class VecView<double>;
template class VecView<const float>;
template class VecView<const double>;
template Vec<double> Vec<float>::cast<double>() const;
template Vec<float>  Vec<float>::cast<float>() const;
template Vec<float>  Vec<double>::cast<float>() const;
template Vec<double> Vec<double>::cast<double>() const;
template Vec<float> operator+<float>(const Vec<float>&, const Vec<float>&);
template Vec<float> operator-<float>(const Vec<float>&, const Vec<float>&);
template Vec<float> operator-<float>(const Vec<float>&);
template Vec<float> operator*<float>(const Vec<float>&, float);
template Vec<float> operator*<float>(float, const Vec<float>&);
template Vec<float> operator/<float>(const Vec<float>&, float);
template Vec<double> operator+<double>(const Vec<double>&, const Vec<double>&);
template Vec<double> operator-<double>(const Vec<double>&, const Vec<double>&);
template Vec<double> operator-<double>(const Vec<double>&);
template Vec<double> operator*<double>(const Vec<double>&, double);
template Vec<double> operator*<double>(double, const Vec<double>&);
template Vec<double> operator/<double>(const Vec<double>&, double);
template Vec<float>  hadamard<float>(const Vec<float>&, const Vec<float>&);
template Vec<double> hadamard<double>(const Vec<double>&, const Vec<double>&);
template Vec<float>  cross<float>(const Vec<float>&, const Vec<float>&);
template Vec<double> cross<double>(const Vec<double>&, const Vec<double>&);
template float  angle<float>(const Vec<float>&, const Vec<float>&);
template double angle<double>(const Vec<double>&, const Vec<double>&);
template Vec<float>  project<float>(const Vec<float>&, const Vec<float>&);
template Vec<double> project<double>(const Vec<double>&, const Vec<double>&);
template bool allclose<float>(const Vec<float>&, const Vec<float>&, float, float) noexcept;
template bool allclose<double>(const Vec<double>&, const Vec<double>&, double, double) noexcept;
template std::string to_string<float>(const Vec<float>&, int);
template std::string to_string<double>(const Vec<double>&, int);
template std::ostream& operator<< <float>(std::ostream&, const Vec<float>&);
template std::ostream& operator<< <double>(std::ostream&, const Vec<double>&);

template Vec<float> lincomb<float>(float, const Vec<float>&, float, const Vec<float>&);
template Vec<float> lerp<float>(const Vec<float>&, const Vec<float>&, float);
template float distance<float>(const Vec<float>&, const Vec<float>&);
template float distance1<float>(const Vec<float>&, const Vec<float>&);
template float distance_inf<float>(const Vec<float>&, const Vec<float>&);
template float cosine_similarity<float>(const Vec<float>&, const Vec<float>&);
template bool operator==<float>(const Vec<float>&, const Vec<float>&) noexcept;
template Vec<double> lincomb<double>(double, const Vec<double>&, double, const Vec<double>&);
template Vec<double> lerp<double>(const Vec<double>&, const Vec<double>&, double);
template double distance<double>(const Vec<double>&, const Vec<double>&);
template double distance1<double>(const Vec<double>&, const Vec<double>&);
template double distance_inf<double>(const Vec<double>&, const Vec<double>&);
template double cosine_similarity<double>(const Vec<double>&, const Vec<double>&);
template bool operator==<double>(const Vec<double>&, const Vec<double>&) noexcept;

#define YATRICES_INSTANTIATE_NEW(T)                                         \
    template Vec<T> operator+ <T>(const Vec<T>&, T);                         \
    template Vec<T> operator+ <T>(T, const Vec<T>&);                         \
    template Vec<T> operator- <T>(const Vec<T>&, T);                         \
    template Vec<T> operator- <T>(T, const Vec<T>&);                         \
    template Vec<T> concat<T>(const Vec<T>&, const Vec<T>&);                 \
    template Vec<T> abs<T>(const Vec<T>&);                                   \
    template Vec<T> sqrt<T>(const Vec<T>&);                                  \
    template Vec<T> exp<T>(const Vec<T>&);                                   \
    template Vec<T> log<T>(const Vec<T>&);                                   \
    template Vec<T> square<T>(const Vec<T>&);                                \
    template Vec<T> pow<T>(const Vec<T>&, T);                                \
    template Vec<T> clip<T>(const Vec<T>&, T, T);                            \
    template Vec<T> sign<T>(const Vec<T>&);                                  \
    template T logsumexp<T>(const Vec<T>&);                                  \
    template Vec<T> softmax<T>(const Vec<T>&);                               \
    template Vec<T> log_softmax<T>(const Vec<T>&);                           \
    template Vec<T> sigmoid<T>(const Vec<T>&);

YATRICES_INSTANTIATE_NEW(float)
YATRICES_INSTANTIATE_NEW(double)
#undef YATRICES_INSTANTIATE_NEW

}
