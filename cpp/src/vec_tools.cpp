#include "yatrices/vec_tools.hpp"

#include "yatrices/errors.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>

namespace yatrices {
namespace {

template <Scalar T>
void check_same_size(const char* who, const Vec<T>& x, const Vec<T>& y) {
    if (x.size() != y.size()) throw SizeMismatchError(who, x.size(), y.size());
}

template <Scalar T>
void check_mask(const char* who, const Vec<T>& v, const Mask& m) {
    if (m.ndim() != 1) {
        throw InvalidArgumentError(who, "a vector needs a 1-D mask, but this mask is 2-D (" +
                                            std::to_string(m.rows()) + " x " +
                                            std::to_string(m.cols()) + ").");
    }
    if (m.size() != v.size()) throw SizeMismatchError(who, v.size(), m.size());
}

void check_position(const char* who, std::size_t p, std::size_t n) {
    if (p >= n) throw IndexError(who, p, n);
}

template <Scalar T, typename Op>
Vec<T> map_new(const Vec<T>& v, Op op) {
    Vec<T> out(v.size(), uninitialised);
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<T>(op(v[i]));
    return out;
}

template <Scalar T, typename Op>
Vec<T> zip_new(const char* who, const Vec<T>& x, const Vec<T>& y, Op op) {
    check_same_size(who, x, y);
    Vec<T> out(x.size(), uninitialised);
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = static_cast<T>(op(x[i], y[i]));
    return out;
}

template <Scalar T, typename Pred>
Mask compare(const char* who, const Vec<T>& x, const Vec<T>& y, Pred pred) {
    check_same_size(who, x, y);
    Mask m(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) m.set(i, pred(x[i], y[i]));
    return m;
}

template <Scalar T, typename Pred>
Mask compare_scalar(const Vec<T>& x, Pred pred) {
    Mask m(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) m.set(i, pred(x[i]));
    return m;
}

// Order used by sort: NaN after every number, in both directions.
template <Scalar T>
bool before(T a, T b, bool descending) noexcept {
    const bool a_nan = std::isnan(a);
    const bool b_nan = std::isnan(b);
    if (a_nan || b_nan) return !a_nan && b_nan;
    return descending ? a > b : a < b;
}

template <Scalar T>
T floor_div(T a, T b) noexcept { return std::floor(a / b); }

template <Scalar T>
T python_mod(T a, T b) noexcept {
    if (b == T{0}) return std::numeric_limits<T>::quiet_NaN();
    T r = std::fmod(a, b);
    if (r != T{0} && ((r < T{0}) != (b < T{0}))) r += b;
    return r;
}

}

// ---- Ordering --------------------------------------------------------------------------

template <Scalar T>
void sort(Vec<T>& v, bool descending) {
    std::stable_sort(v.begin(), v.end(),
                     [descending](T a, T b) { return before(a, b, descending); });
}

template <Scalar T>
Vec<T> sorted(const Vec<T>& v, bool descending) {
    Vec<T> out(v);
    sort(out, descending);
    return out;
}

template <Scalar T>
std::vector<std::size_t> argsort(const Vec<T>& v, bool descending) {
    std::vector<std::size_t> order(v.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&v, descending](std::size_t a, std::size_t b) {
        return before(v[a], v[b], descending);
    });
    return order;
}

template <Scalar T>
Vec<T> cumsum(const Vec<T>& v) {
    Vec<T> out(v.size(), uninitialised);
    T running{0};
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = running += v[i];
    return out;
}

template <Scalar T>
Vec<T> cumprod(const Vec<T>& v) {
    Vec<T> out(v.size(), uninitialised);
    T running{1};
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = running *= v[i];
    return out;
}

template <Scalar T>
Vec<T> diff(const Vec<T>& v) {
    if (v.size() < 2) return Vec<T>();
    Vec<T> out(v.size() - 1, uninitialised);
    for (std::size_t i = 0; i + 1 < v.size(); ++i) out[i] = v[i + 1] - v[i];
    return out;
}

template <Scalar T>
Vec<T> unique(const Vec<T>& v) {
    Vec<T> s = sorted(v);
    Vec<T> out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (out.empty()) {
            out.push_back(s[i]);
            continue;
        }
        const T last = out[out.size() - 1];
        const bool same = (last == s[i]) || (std::isnan(last) && std::isnan(s[i]));
        if (!same) out.push_back(s[i]);
    }
    return out;
}

template <Scalar T>
T percentile(const Vec<T>& v, non_deduced_t<T> q) {
    if (v.empty()) throw EmptyVectorError("percentile");
    if (!(q >= T{0} && q <= T{100})) {
        throw InvalidArgumentError("percentile", "q must be between 0 and 100, got " +
                                                     std::to_string(q) + ".");
    }
    if (std::any_of(v.begin(), v.end(), [](T x) { return std::isnan(x); })) {
        return std::numeric_limits<T>::quiet_NaN();
    }
    // nth_element puts the right value at `below` without sorting the rest.
    Vec<T> s = v;
    const T position = q / T{100} * static_cast<T>(s.size() - 1);
    const auto below = static_cast<std::size_t>(std::floor(position));
    std::nth_element(s.begin(), s.begin() + below, s.end());
    if (below + 1 == s.size()) return s[below];
    const T above = *std::min_element(s.begin() + below + 1, s.end());
    const T fraction = position - static_cast<T>(below);
    return s[below] + fraction * (above - s[below]);
}

template <Scalar T>
T median(const Vec<T>& v) {
    if (v.empty()) throw EmptyVectorError("median");
    return percentile(v, T{50});
}

// ---- Comparing ---------------------------------------------------------------------------

template <Scalar T> Mask less(const Vec<T>& x, const Vec<T>& y) {
    return compare("less", x, y, [](T a, T b) { return a < b; });
}
template <Scalar T> Mask less_equal(const Vec<T>& x, const Vec<T>& y) {
    return compare("less_equal", x, y, [](T a, T b) { return a <= b; });
}
template <Scalar T> Mask greater(const Vec<T>& x, const Vec<T>& y) {
    return compare("greater", x, y, [](T a, T b) { return a > b; });
}
template <Scalar T> Mask greater_equal(const Vec<T>& x, const Vec<T>& y) {
    return compare("greater_equal", x, y, [](T a, T b) { return a >= b; });
}
template <Scalar T> Mask equal(const Vec<T>& x, const Vec<T>& y) {
    return compare("equal", x, y, [](T a, T b) { return a == b; });
}
template <Scalar T> Mask not_equal(const Vec<T>& x, const Vec<T>& y) {
    return compare("not_equal", x, y, [](T a, T b) { return a != b; });
}
template <Scalar T> Mask less(const Vec<T>& x, non_deduced_t<T> k) {
    return compare_scalar(x, [k](T a) { return a < k; });
}
template <Scalar T> Mask less_equal(const Vec<T>& x, non_deduced_t<T> k) {
    return compare_scalar(x, [k](T a) { return a <= k; });
}
template <Scalar T> Mask greater(const Vec<T>& x, non_deduced_t<T> k) {
    return compare_scalar(x, [k](T a) { return a > k; });
}
template <Scalar T> Mask greater_equal(const Vec<T>& x, non_deduced_t<T> k) {
    return compare_scalar(x, [k](T a) { return a >= k; });
}
template <Scalar T> Mask equal(const Vec<T>& x, non_deduced_t<T> k) {
    return compare_scalar(x, [k](T a) { return a == k; });
}
template <Scalar T> Mask not_equal(const Vec<T>& x, non_deduced_t<T> k) {
    return compare_scalar(x, [k](T a) { return a != k; });
}
template <Scalar T> Mask isnan(const Vec<T>& v) {
    return compare_scalar(v, [](T a) { return std::isnan(a); });
}
template <Scalar T> Mask isfinite(const Vec<T>& v) {
    return compare_scalar(v, [](T a) { return std::isfinite(a); });
}

// ---- Picking -----------------------------------------------------------------------------

template <Scalar T>
Vec<T> where(const Mask& m, const Vec<T>& a, const Vec<T>& b) {
    check_same_size("where", a, b);
    check_mask("where", a, m);
    Vec<T> out(a.size(), uninitialised);
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = m[i] ? a[i] : b[i];
    return out;
}

template <Scalar T>
Vec<T> where(const Mask& m, const Vec<T>& a, non_deduced_t<T> b) {
    check_mask("where", a, m);
    Vec<T> out(a.size(), uninitialised);
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = m[i] ? a[i] : b;
    return out;
}

template <Scalar T>
Vec<T> where(const Mask& m, non_deduced_t<T> a, const Vec<T>& b) {
    check_mask("where", b, m);
    Vec<T> out(b.size(), uninitialised);
    for (std::size_t i = 0; i < b.size(); ++i) out[i] = m[i] ? a : b[i];
    return out;
}

template <Scalar T>
Vec<T> select(const Vec<T>& v, const Mask& m) {
    check_mask("select", v, m);
    Vec<T> out(m.count(), uninitialised);
    std::size_t k = 0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (m[i]) out[k++] = v[i];
    }
    return out;
}

template <Scalar T>
void assign_where(Vec<T>& v, const Mask& m, non_deduced_t<T> value) {
    check_mask("assign_where", v, m);
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (m[i]) v[i] = value;
    }
}

template <Scalar T>
void assign_where(Vec<T>& v, const Mask& m, const Vec<T>& values) {
    check_mask("assign_where", v, m);
    if (values.size() != m.count()) {
        throw SizeMismatchError("assign_where (true entries vs values)", m.count(), values.size());
    }
    std::size_t k = 0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (m[i]) v[i] = values[k++];
    }
}

template <Scalar T>
Vec<T> take(const Vec<T>& v, const std::vector<std::size_t>& positions) {
    Vec<T> out(positions.size(), uninitialised);
    for (std::size_t k = 0; k < positions.size(); ++k) {
        check_position("take", positions[k], v.size());
        out[k] = v[positions[k]];
    }
    return out;
}

template <Scalar T>
void put(Vec<T>& v, const std::vector<std::size_t>& positions, non_deduced_t<T> value) {
    for (std::size_t p : positions) check_position("put", p, v.size());
    for (std::size_t p : positions) v[p] = value;
}

template <Scalar T>
void put(Vec<T>& v, const std::vector<std::size_t>& positions, const Vec<T>& values) {
    if (values.size() != positions.size()) {
        throw SizeMismatchError("put (positions vs values)", positions.size(), values.size());
    }
    for (std::size_t p : positions) check_position("put", p, v.size());
    for (std::size_t k = 0; k < positions.size(); ++k) v[positions[k]] = values[k];
}

template <Scalar T>
std::size_t find(const Vec<T>& v, non_deduced_t<T> x) noexcept {
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (v[i] == x) return i;
    }
    return npos;
}

template <Scalar T>
bool contains(const Vec<T>& v, non_deduced_t<T> x) noexcept {
    return find(v, x) != npos;
}

template <Scalar T>
std::size_t count(const Vec<T>& v, non_deduced_t<T> x) noexcept {
    std::size_t c = 0;
    for (std::size_t i = 0; i < v.size(); ++i) c += (v[i] == x) ? 1 : 0;
    return c;
}

// ---- Element by element ------------------------------------------------------------------

template <Scalar T> Vec<T> divide(const Vec<T>& x, const Vec<T>& y) {
    return zip_new("divide", x, y, [](T a, T b) { return a / b; });
}
template <Scalar T> Vec<T> maximum(const Vec<T>& x, const Vec<T>& y) {
    return zip_new("maximum", x, y, [](T a, T b) { return (a != a || a >= b) ? a : b; });
}
template <Scalar T> Vec<T> minimum(const Vec<T>& x, const Vec<T>& y) {
    return zip_new("minimum", x, y, [](T a, T b) { return (a != a || a <= b) ? a : b; });
}
template <Scalar T> Vec<T> maximum(const Vec<T>& x, non_deduced_t<T> k) {
    return map_new(x, [k](T a) { return (a != a || a >= k) ? a : k; });
}
template <Scalar T> Vec<T> minimum(const Vec<T>& x, non_deduced_t<T> k) {
    return map_new(x, [k](T a) { return (a != a || a <= k) ? a : k; });
}
template <Scalar T> Vec<T> floor_divide(const Vec<T>& x, const Vec<T>& y) {
    return zip_new("floor_divide", x, y, [](T a, T b) { return floor_div(a, b); });
}
template <Scalar T> Vec<T> floor_divide(const Vec<T>& x, non_deduced_t<T> k) {
    return map_new(x, [k](T a) { return floor_div(a, k); });
}
template <Scalar T> Vec<T> mod(const Vec<T>& x, const Vec<T>& y) {
    return zip_new("mod", x, y, [](T a, T b) { return python_mod(a, b); });
}
template <Scalar T> Vec<T> mod(const Vec<T>& x, non_deduced_t<T> k) {
    return map_new(x, [k](T a) { return python_mod(a, k); });
}
template <Scalar T> Vec<T> operator/(non_deduced_t<T> k, const Vec<T>& v) {
    return map_new(v, [k](T a) { return k / a; });
}

// ---- Functions ---------------------------------------------------------------------------

template <Scalar T> Vec<T> sin(const Vec<T>& v) { return map_new(v, [](T a) { return std::sin(a); }); }
template <Scalar T> Vec<T> cos(const Vec<T>& v) { return map_new(v, [](T a) { return std::cos(a); }); }
template <Scalar T> Vec<T> tan(const Vec<T>& v) { return map_new(v, [](T a) { return std::tan(a); }); }
template <Scalar T> Vec<T> tanh(const Vec<T>& v) { return map_new(v, [](T a) { return std::tanh(a); }); }
template <Scalar T> Vec<T> floor(const Vec<T>& v) { return map_new(v, [](T a) { return std::floor(a); }); }
template <Scalar T> Vec<T> ceil(const Vec<T>& v) { return map_new(v, [](T a) { return std::ceil(a); }); }
template <Scalar T> Vec<T> relu(const Vec<T>& v) {
    return map_new(v, [](T a) { return a > T{0} ? a : (a != a ? a : T{0}); });
}
template <Scalar T> Vec<T> round(const Vec<T>& v, int decimals) {
    if (decimals == 0) return map_new(v, [](T a) { return std::round(a); });
    const T scale = std::pow(T{10}, static_cast<T>(decimals));
    return map_new(v, [scale](T a) { return std::round(a * scale) / scale; });
}

#define YATRICES_INSTANTIATE_VEC_TOOLS(T)                                                  \
    template void sort<T>(Vec<T>&, bool);                                                  \
    template Vec<T> sorted<T>(const Vec<T>&, bool);                                        \
    template std::vector<std::size_t> argsort<T>(const Vec<T>&, bool);                     \
    template Vec<T> cumsum<T>(const Vec<T>&);                                              \
    template Vec<T> cumprod<T>(const Vec<T>&);                                             \
    template Vec<T> diff<T>(const Vec<T>&);                                                \
    template Vec<T> unique<T>(const Vec<T>&);                                              \
    template T median<T>(const Vec<T>&);                                                   \
    template T percentile<T>(const Vec<T>&, T);                                            \
    template Mask less<T>(const Vec<T>&, const Vec<T>&);                                   \
    template Mask less_equal<T>(const Vec<T>&, const Vec<T>&);                             \
    template Mask greater<T>(const Vec<T>&, const Vec<T>&);                                \
    template Mask greater_equal<T>(const Vec<T>&, const Vec<T>&);                          \
    template Mask equal<T>(const Vec<T>&, const Vec<T>&);                                  \
    template Mask not_equal<T>(const Vec<T>&, const Vec<T>&);                              \
    template Mask less<T>(const Vec<T>&, T);                                               \
    template Mask less_equal<T>(const Vec<T>&, T);                                         \
    template Mask greater<T>(const Vec<T>&, T);                                            \
    template Mask greater_equal<T>(const Vec<T>&, T);                                      \
    template Mask equal<T>(const Vec<T>&, T);                                              \
    template Mask not_equal<T>(const Vec<T>&, T);                                          \
    template Mask isnan<T>(const Vec<T>&);                                                 \
    template Mask isfinite<T>(const Vec<T>&);                                              \
    template Vec<T> where<T>(const Mask&, const Vec<T>&, const Vec<T>&);                   \
    template Vec<T> where<T>(const Mask&, const Vec<T>&, T);                               \
    template Vec<T> where<T>(const Mask&, T, const Vec<T>&);                               \
    template Vec<T> select<T>(const Vec<T>&, const Mask&);                                 \
    template void assign_where<T>(Vec<T>&, const Mask&, T);                                \
    template void assign_where<T>(Vec<T>&, const Mask&, const Vec<T>&);                    \
    template Vec<T> take<T>(const Vec<T>&, const std::vector<std::size_t>&);               \
    template void put<T>(Vec<T>&, const std::vector<std::size_t>&, T);                     \
    template void put<T>(Vec<T>&, const std::vector<std::size_t>&, const Vec<T>&);         \
    template std::size_t find<T>(const Vec<T>&, T) noexcept;                               \
    template bool contains<T>(const Vec<T>&, T) noexcept;                                  \
    template std::size_t count<T>(const Vec<T>&, T) noexcept;                              \
    template Vec<T> divide<T>(const Vec<T>&, const Vec<T>&);                               \
    template Vec<T> maximum<T>(const Vec<T>&, const Vec<T>&);                              \
    template Vec<T> minimum<T>(const Vec<T>&, const Vec<T>&);                              \
    template Vec<T> maximum<T>(const Vec<T>&, T);                                          \
    template Vec<T> minimum<T>(const Vec<T>&, T);                                          \
    template Vec<T> floor_divide<T>(const Vec<T>&, const Vec<T>&);                         \
    template Vec<T> floor_divide<T>(const Vec<T>&, T);                                     \
    template Vec<T> mod<T>(const Vec<T>&, const Vec<T>&);                                  \
    template Vec<T> mod<T>(const Vec<T>&, T);                                              \
    template Vec<T> operator/ <T>(T, const Vec<T>&);                                       \
    template Vec<T> sin<T>(const Vec<T>&);                                                 \
    template Vec<T> cos<T>(const Vec<T>&);                                                 \
    template Vec<T> tan<T>(const Vec<T>&);                                                 \
    template Vec<T> tanh<T>(const Vec<T>&);                                                \
    template Vec<T> floor<T>(const Vec<T>&);                                               \
    template Vec<T> ceil<T>(const Vec<T>&);                                                \
    template Vec<T> round<T>(const Vec<T>&, int);                                          \
    template Vec<T> relu<T>(const Vec<T>&);

YATRICES_INSTANTIATE_VEC_TOOLS(float)
YATRICES_INSTANTIATE_VEC_TOOLS(double)
#undef YATRICES_INSTANTIATE_VEC_TOOLS

}
