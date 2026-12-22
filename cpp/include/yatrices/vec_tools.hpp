#pragma once

// Everyday tools for Vec that are not maths in themselves:
//   ordering   sort, sorted, argsort, cumsum, cumprod, diff, unique, median, percentile
//   comparing  less, greater, equal, ... (each gives a Mask), isnan, isfinite
//   picking    where, select, assign_where, take, put, find, contains, count
//   element    divide, maximum, minimum, floor_divide, mod, k / v
//   functions  sin, cos, tan, tanh, floor, ceil, round, relu

#include <cstddef>
#include <vector>

#include "yatrices/mask.hpp"
#include "yatrices/vector.hpp"

namespace yatrices {

// "Not found", returned by find.
inline constexpr std::size_t npos = static_cast<std::size_t>(-1);

// ---- Ordering --------------------------------------------------------------------------
// NaN always goes to the end, whatever the direction.
template <Scalar T> void sort(Vec<T>& v, bool descending = false);
template <Scalar T> [[nodiscard]] Vec<T> sorted(const Vec<T>& v, bool descending = false);
// Positions that would sort v. Equal values keep their original order (stable).
template <Scalar T>
[[nodiscard]] std::vector<std::size_t> argsort(const Vec<T>& v, bool descending = false);

template <Scalar T> [[nodiscard]] Vec<T> cumsum(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> cumprod(const Vec<T>& v);
// v[i + 1] - v[i]; one element shorter than v (empty when v has fewer than 2).
template <Scalar T> [[nodiscard]] Vec<T> diff(const Vec<T>& v);
// The distinct values, sorted. All NaNs count as one value, placed last.
template <Scalar T> [[nodiscard]] Vec<T> unique(const Vec<T>& v);
template <Scalar T> [[nodiscard]] T median(const Vec<T>& v);
// q from 0 to 100, with linear interpolation between neighbours (NumPy's default).
template <Scalar T> [[nodiscard]] T percentile(const Vec<T>& v, non_deduced_t<T> q);

// ---- Comparing (one answer per element) -------------------------------------------------
template <Scalar T> [[nodiscard]] Mask less(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] Mask less_equal(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] Mask greater(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] Mask greater_equal(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] Mask equal(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] Mask not_equal(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] Mask less(const Vec<T>& x, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask less_equal(const Vec<T>& x, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask greater(const Vec<T>& x, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask greater_equal(const Vec<T>& x, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask equal(const Vec<T>& x, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask not_equal(const Vec<T>& x, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Mask isnan(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Mask isfinite(const Vec<T>& v);

// ---- Picking -----------------------------------------------------------------------------
// where(m, a, b)[i] is a[i] when m[i] is true, b[i] otherwise.
template <Scalar T> [[nodiscard]] Vec<T> where(const Mask& m, const Vec<T>& a, const Vec<T>& b);
template <Scalar T> [[nodiscard]] Vec<T> where(const Mask& m, const Vec<T>& a, non_deduced_t<T> b);
template <Scalar T> [[nodiscard]] Vec<T> where(const Mask& m, non_deduced_t<T> a, const Vec<T>& b);
// The elements whose mask entry is true, in order (NumPy's v[m]).
template <Scalar T> [[nodiscard]] Vec<T> select(const Vec<T>& v, const Mask& m);
// v[m] = value.
template <Scalar T> void assign_where(Vec<T>& v, const Mask& m, non_deduced_t<T> value);
// v[m] = values, where values has one number per true entry.
template <Scalar T> void assign_where(Vec<T>& v, const Mask& m, const Vec<T>& values);
// The elements at the given positions (NumPy's v[[0, 2, 5]]).
template <Scalar T>
[[nodiscard]] Vec<T> take(const Vec<T>& v, const std::vector<std::size_t>& positions);
template <Scalar T>
void put(Vec<T>& v, const std::vector<std::size_t>& positions, non_deduced_t<T> value);
template <Scalar T>
void put(Vec<T>& v, const std::vector<std::size_t>& positions, const Vec<T>& values);
// First position of x, or npos. Exact comparison: use it for values you stored yourself.
template <Scalar T> [[nodiscard]] std::size_t find(const Vec<T>& v, non_deduced_t<T> x) noexcept;
template <Scalar T> [[nodiscard]] bool contains(const Vec<T>& v, non_deduced_t<T> x) noexcept;
template <Scalar T> [[nodiscard]] std::size_t count(const Vec<T>& v, non_deduced_t<T> x) noexcept;

// ---- Element by element ------------------------------------------------------------------
template <Scalar T> [[nodiscard]] Vec<T> divide(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] Vec<T> maximum(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] Vec<T> minimum(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] Vec<T> maximum(const Vec<T>& x, non_deduced_t<T> k);
template <Scalar T> [[nodiscard]] Vec<T> minimum(const Vec<T>& x, non_deduced_t<T> k);
// floor(x / y), like Python's //.
template <Scalar T> [[nodiscard]] Vec<T> floor_divide(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] Vec<T> floor_divide(const Vec<T>& x, non_deduced_t<T> k);
// x - floor(x / y) * y, like Python's %: the result has the sign of y.
template <Scalar T> [[nodiscard]] Vec<T> mod(const Vec<T>& x, const Vec<T>& y);
template <Scalar T> [[nodiscard]] Vec<T> mod(const Vec<T>& x, non_deduced_t<T> k);
// k / v[i] for every i.
template <Scalar T> [[nodiscard]] Vec<T> operator/(non_deduced_t<T> k, const Vec<T>& v);

// ---- Functions ---------------------------------------------------------------------------
template <Scalar T> [[nodiscard]] Vec<T> sin(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> cos(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> tan(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> tanh(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> floor(const Vec<T>& v);
template <Scalar T> [[nodiscard]] Vec<T> ceil(const Vec<T>& v);
// Rounded to `decimals` digits after the point; halves go away from zero.
template <Scalar T> [[nodiscard]] Vec<T> round(const Vec<T>& v, int decimals = 0);
// max(v[i], 0).
template <Scalar T> [[nodiscard]] Vec<T> relu(const Vec<T>& v);

}
