#pragma once

#include <cstddef>
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <initializer_list>
#include <iosfwd>
#include <iterator>
#include <limits>
#include <ranges>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace yatrices {

struct UninitialisedTag {
    explicit UninitialisedTag() = default;
};
inline constexpr UninitialisedTag uninitialised{};

template <typename T>
concept Scalar = std::same_as<T, float> || std::same_as<T, double>;

// Debug bounds checks (roadmap E4).
// Build with -DYATRICES_DEBUG (CMake: -DYATRICES_DEBUG=ON) and v[i], VecView[i], A(i, j),
// row_data, swap_rows, scale_row and add_row_multiple check their indices and throw
// IndexError. In a normal build the macros expand to nothing, so release code pays nothing.
namespace detail {
[[noreturn]] void debug_index_error(const char* where, std::size_t index, std::size_t size);
[[noreturn]] void debug_axis_error(const char* where, const char* axis, std::size_t index,
                                   std::size_t size);
}

#ifdef YATRICES_DEBUG
#define YATRICES_INDEX_NOEXCEPT
#define YATRICES_CHECK_INDEX(where, i, n) \
    ((i) < (n) ? (void)0 : ::yatrices::detail::debug_index_error(where, i, n))
#define YATRICES_CHECK_AXIS(where, axis, i, n) \
    ((i) < (n) ? (void)0 : ::yatrices::detail::debug_axis_error(where, axis, i, n))
#else
#define YATRICES_INDEX_NOEXCEPT noexcept
#define YATRICES_CHECK_INDEX(where, i, n) ((void)0)
#define YATRICES_CHECK_AXIS(where, axis, i, n) ((void)0)
#endif


template <typename T>
using non_deduced_t = std::type_identity_t<T>;

template <Scalar T>
class Vec;

template <typename E>
    requires Scalar<std::remove_const_t<E>>
class VecView {
public:
    using value_type = std::remove_const_t<E>;
    static constexpr bool is_const = std::is_const_v<E>;

    VecView() noexcept = default;
    VecView(E* data, std::size_t n) noexcept : data_(data), size_(n) {}

    operator VecView<const value_type>() const noexcept
        requires(!is_const)
    {
        return VecView<const value_type>(data_, size_);
    }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    E& operator[](std::size_t i) const YATRICES_INDEX_NOEXCEPT {
        YATRICES_CHECK_INDEX("VecView[]", i, size_);
        return data_[i];
    }
    E& at(std::size_t i) const;

    E* data() const noexcept { return data_; }
    E* begin() const noexcept { return data_; }
    E* end() const noexcept { return data_ + size_; }

    [[nodiscard]] VecView subview(std::size_t first, std::size_t last) const;
    [[nodiscard]] Vec<value_type> to_vec() const;

    [[nodiscard]] value_type sum() const noexcept;
    [[nodiscard]] value_type dot(VecView<const value_type> other) const;
    [[nodiscard]] value_type norm2() const noexcept;

    void fill(value_type value) const noexcept
        requires(!is_const);
    void scale(value_type alpha) const noexcept
        requires(!is_const);
    void assign(VecView<const value_type> source) const
        requires(!is_const);
    void axpy(value_type alpha, VecView<const value_type> x) const
        requires(!is_const);
    const VecView& operator+=(VecView<const value_type> other) const
        requires(!is_const);
    const VecView& operator-=(VecView<const value_type> other) const
        requires(!is_const);

private:
    E* data_ = nullptr;
    std::size_t size_ = 0;
};

template <Scalar T>
class Vec {
public:
    using value_type = T;
    static constexpr std::size_t alignment = 64;

    Vec() noexcept = default;
    explicit Vec(std::size_t n);
    Vec(std::size_t n, T value);
    Vec(std::size_t n, UninitialisedTag);
    Vec(std::initializer_list<T> xs);

    template <std::input_iterator It, std::sentinel_for<It> S>
        requires std::convertible_to<std::iter_value_t<It>, T>
    Vec(It first, S last) : Vec() {
        if constexpr (std::forward_iterator<It>) {
            const auto n = static_cast<std::size_t>(std::ranges::distance(first, last));
            reserve(n);
            for (; first != last; ++first) data_[size_++] = static_cast<T>(*first);
        } else {
            for (; first != last; ++first) push_back(static_cast<T>(*first));
        }
    }

    template <std::ranges::input_range R>
        requires std::convertible_to<std::ranges::range_value_t<R>, T>
    [[nodiscard]] static Vec from_range(R&& r) {
        return Vec(std::ranges::begin(r), std::ranges::end(r));
    }

    Vec(const Vec& other);
    Vec(Vec&& other) noexcept;
    Vec& operator=(const Vec& other);
    Vec& operator=(Vec&& other) noexcept;
    ~Vec();

    void swap(Vec& other) noexcept;

    [[nodiscard]] static Vec zeros(std::size_t n);
    [[nodiscard]] static Vec ones(std::size_t n);
    [[nodiscard]] static Vec full(std::size_t n, T value);
    [[nodiscard]] static Vec unit(std::size_t n, std::size_t k);
    [[nodiscard]] static Vec linspace(T a, T b, std::size_t n);
    [[nodiscard]] static Vec arange(T start, T stop, T step = T{1});
    [[nodiscard]] static Vec random(std::size_t n, std::uint64_t seed, T low = T{0},
                                    T high = T{1});

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

    void reserve(std::size_t n);
    void resize(std::size_t n, T value = T{0});
    void push_back(T value);
    void pop_back();
    void append(const Vec& other);
    void clear() noexcept { size_ = 0; }
    // insert(i, x) puts x at position i and shifts the rest right; i may equal size().
    void insert(std::size_t i, T value);
    void insert(std::size_t i, const Vec& values);
    // erase(i) removes element i; erase(first, last) removes first to last - 1.
    void erase(std::size_t i);
    void erase(std::size_t first, std::size_t last);
    void shrink_to_fit();

    T& operator[](std::size_t i) YATRICES_INDEX_NOEXCEPT {
        YATRICES_CHECK_INDEX("Vec[]", i, size_);
        return data_[i];
    }
    const T& operator[](std::size_t i) const YATRICES_INDEX_NOEXCEPT {
        YATRICES_CHECK_INDEX("Vec[]", i, size_);
        return data_[i];
    }
    T&       at(std::size_t i);
    const T& at(std::size_t i) const;

    T*       data() noexcept       { return data_; }
    const T* data() const noexcept { return data_; }
    T*       begin() noexcept       { return data_; }
    T*       end() noexcept         { return data_ + size_; }
    const T* begin() const noexcept { return data_; }
    const T* end() const noexcept   { return data_ + size_; }

    [[nodiscard]] VecView<T>       view() noexcept       { return VecView<T>(data_, size_); }
    [[nodiscard]] VecView<const T> view() const noexcept { return VecView<const T>(data_, size_); }
    [[nodiscard]] VecView<T>       view(std::size_t first, std::size_t last);
    [[nodiscard]] VecView<const T> view(std::size_t first, std::size_t last) const;
    operator VecView<const T>() const noexcept { return view(); }

    [[nodiscard]] Vec slice(std::size_t first, std::size_t last, std::size_t step = 1) const;
    [[nodiscard]] Vec head(std::size_t n) const;
    [[nodiscard]] Vec tail(std::size_t n) const;
    [[nodiscard]] Vec reversed() const;
    void reverse() noexcept;

    template <Scalar U>
    [[nodiscard]] Vec<U> cast() const;
    [[nodiscard]] std::vector<T> to_std_vector() const { return std::vector<T>(begin(), end()); }

    void fill(T value) noexcept;
    void scale(T alpha) noexcept;
    void axpy(T alpha, const Vec& x);
    [[nodiscard]] T dot(const Vec& other) const;

    Vec& operator+=(const Vec& other);
    Vec& operator-=(const Vec& other);
    Vec& operator*=(T alpha) noexcept;
    Vec& operator/=(T alpha) noexcept;
    Vec& operator+=(T k) noexcept;
    Vec& operator-=(T k) noexcept;
    // Element by element, in place: self[i] *= other[i] and self[i] /= other[i].
    Vec& operator*=(const Vec& other);
    Vec& operator/=(const Vec& other);

    template <std::invocable<T> F>
    Vec& apply(F f) {
        for (std::size_t i = 0; i < size_; ++i) data_[i] = static_cast<T>(f(data_[i]));
        return *this;
    }

    [[nodiscard]] T norm1() const noexcept;
    [[nodiscard]] T norm2() const noexcept;
    [[nodiscard]] T norm_inf() const noexcept;

    [[nodiscard]] T sum() const noexcept;
    [[nodiscard]] T mean() const;
    [[nodiscard]] T min() const;
    [[nodiscard]] T max() const;
    [[nodiscard]] std::size_t argmin() const;
    [[nodiscard]] std::size_t argmax() const;
    [[nodiscard]] T prod() const noexcept;
    [[nodiscard]] T variance(bool sample = true) const;
    [[nodiscard]] T stddev(bool sample = true) const;

    void normalise();
    [[nodiscard]] Vec normalised() const;

    [[nodiscard]] std::size_t count_nonzero(T tol = T{0}) const noexcept;
    [[nodiscard]] bool has_nan() const noexcept;

    [[nodiscard]] bool all_finite() const noexcept;

private:
    void reallocate(std::size_t new_capacity);
    [[nodiscard]] std::size_t grown_capacity(std::size_t needed) const noexcept;

    T* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
};

template <Scalar T> [[nodiscard]] Vec<T> operator+(const Vec<T>& a, const Vec<T>& b);
template <Scalar T> [[nodiscard]] Vec<T> operator-(const Vec<T>& a, const Vec<T>& b);
template <Scalar T> [[nodiscard]] Vec<T> operator-(const Vec<T>& a);
template <Scalar T> [[nodiscard]] Vec<T> operator*(const Vec<T>& a, non_deduced_t<T> alpha);
template <Scalar T> [[nodiscard]] Vec<T> operator*(non_deduced_t<T> alpha, const Vec<T>& a);
template <Scalar T> [[nodiscard]] Vec<T> operator/(const Vec<T>& a, non_deduced_t<T> alpha);
template <Scalar T> [[nodiscard]] Vec<T> operator+(const Vec<T>& a, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Vec<T> operator+(non_deduced_t<T> k, const Vec<T>& a);
template <Scalar T> [[nodiscard]] Vec<T> operator-(const Vec<T>& a, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Vec<T> operator-(non_deduced_t<T> k, const Vec<T>& a);

template <Scalar T> [[nodiscard]] inline Vec<T> operator+(Vec<T>&& a, const Vec<T>& b) { a += b;        return std::move(a); }
template <Scalar T> [[nodiscard]] inline Vec<T> operator+(const Vec<T>& a, Vec<T>&& b) { b += a;        return std::move(b); }
template <Scalar T> [[nodiscard]] inline Vec<T> operator+(Vec<T>&& a, Vec<T>&& b)      { a += b;        return std::move(a); }
template <Scalar T> [[nodiscard]] inline Vec<T> operator-(Vec<T>&& a, const Vec<T>& b) { a -= b;        return std::move(a); }
template <Scalar T> [[nodiscard]] inline Vec<T> operator-(Vec<T>&& a)                  { a.scale(T{-1}); return std::move(a); }
template <Scalar T> [[nodiscard]] inline Vec<T> operator*(Vec<T>&& a, non_deduced_t<T> alpha)         { a *= alpha;     return std::move(a); }
template <Scalar T> [[nodiscard]] inline Vec<T> operator*(non_deduced_t<T> alpha, Vec<T>&& a)         { a *= alpha;     return std::move(a); }
template <Scalar T> [[nodiscard]] inline Vec<T> operator/(Vec<T>&& a, non_deduced_t<T> alpha)         { a /= alpha;     return std::move(a); }
template <Scalar T> [[nodiscard]] inline Vec<T> operator+(Vec<T>&& a, non_deduced_t<T> k)             { a += k;         return std::move(a); }
template <Scalar T> [[nodiscard]] inline Vec<T> operator+(non_deduced_t<T> k, Vec<T>&& a)             { a += k;         return std::move(a); }
template <Scalar T> [[nodiscard]] inline Vec<T> operator-(Vec<T>&& a, non_deduced_t<T> k)             { a -= k;         return std::move(a); }

template <Scalar T> [[nodiscard]] Vec<T> concat(const Vec<T>& a, const Vec<T>& b);

template <Scalar T> [[nodiscard]] Vec<T> abs(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> sqrt(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> exp(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> log(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> square(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> pow(const Vec<T>& v, non_deduced_t<T> p);
template <Scalar T> [[nodiscard]] Vec<T> clip(const Vec<T>& v, non_deduced_t<T> low, non_deduced_t<T> high);
template <Scalar T> [[nodiscard]] Vec<T> sign(const Vec<T>& v);

template <Scalar T> [[nodiscard]] T logsumexp(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> softmax(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> log_softmax(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> sigmoid(const Vec<T>& v);

template <Scalar T>
[[nodiscard]] Vec<T> hadamard(const Vec<T>& x, const Vec<T>& y);

template <Scalar T>
[[nodiscard]] Vec<T> cross(const Vec<T>& x, const Vec<T>& y);  

template <Scalar T>
[[nodiscard]] T angle(const Vec<T>& x, const Vec<T>& y); 

template <Scalar T>
[[nodiscard]] Vec<T> project(const Vec<T>& v, const Vec<T>& onto);

template <Scalar T>
[[nodiscard]] Vec<T> lincomb(non_deduced_t<T> alpha, const Vec<T>& u, non_deduced_t<T> beta,
                             const Vec<T>& v);

template <Scalar T>
[[nodiscard]] Vec<T> lerp(const Vec<T>& u, const Vec<T>& v, non_deduced_t<T> t);

template <Scalar T> [[nodiscard]] T distance(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] T distance1(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] T distance_inf(const Vec<T>& x, const Vec<T>& y);

template <Scalar T>
[[nodiscard]] T cosine_similarity(const Vec<T>& u, const Vec<T>& v);

template <Scalar T> [[nodiscard]] bool operator==(const Vec<T>& x, const Vec<T>& y) noexcept;

template <std::floating_point T>
constexpr T default_tolerance() noexcept {
    return T(1000) * std::numeric_limits<T>::epsilon();
}

template <typename A, typename B>
    requires std::floating_point<std::common_type_t<A, B>>
[[nodiscard]] inline bool approx_equal(
        A a_in, B b_in,
        non_deduced_t<std::common_type_t<A, B>> rtol = default_tolerance<std::common_type_t<A, B>>(),
        non_deduced_t<std::common_type_t<A, B>> atol = default_tolerance<std::common_type_t<A, B>>()) noexcept {
    using T = std::common_type_t<A, B>;
    const T a = static_cast<T>(a_in);
    const T b = static_cast<T>(b_in);
    if (a == b) return true;
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    const T diff  = std::fabs(a - b);
    const T scale = std::max(std::fabs(a), std::fabs(b));
    return diff <= std::max(atol, rtol * scale);
}

template <Scalar T>
[[nodiscard]] bool allclose(const Vec<T>& x, const Vec<T>& y,
                            non_deduced_t<T> rtol = default_tolerance<T>(),
                            non_deduced_t<T> atol = default_tolerance<T>()) noexcept;

template <Scalar T>
[[nodiscard]] std::string to_string(const Vec<T>& v,
                                    int digits = std::numeric_limits<T>::digits10);

template <Scalar T>
std::ostream& operator<<(std::ostream& os, const Vec<T>& v);

extern template class Vec<float>;
extern template class Vec<double>;
extern template class VecView<float>;
extern template class VecView<double>;
extern template class VecView<const float>;
extern template class VecView<const double>;

using Vecf = Vec<float>;
using Vecd = Vec<double>;

}
