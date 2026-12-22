#pragma once


#define YATRICES_SPEED_SCALAR       1
#define YATRICES_SPEED_UNROLL       2
#define YATRICES_SPEED_ACCUMULATORS 3
#define YATRICES_SPEED_OMP_SIMD     4
#define YATRICES_SPEED_THREADS      5

#ifndef YATRICES_SPEED
#define YATRICES_SPEED YATRICES_SPEED_ACCUMULATORS
#endif

#ifndef YATRICES_THREAD_MIN
#define YATRICES_THREAD_MIN 65536
#endif
#ifndef YATRICES_MAX_THREADS
#define YATRICES_MAX_THREADS 64
#endif
#ifndef YATRICES_TILE
#define YATRICES_TILE 32
#endif
#ifndef YATRICES_COL_TILE
#define YATRICES_COL_TILE 256
#endif

#if !defined(YATRICES_SPEED) || (YATRICES_SPEED < 1) || (YATRICES_SPEED > 5)
#error "yatrices: select one speed method: set YATRICES_SPEED to 1, 2, 3, 4 or 5 at the top of cpp/src/internal.hpp"
#endif


#include "yatrices/errors.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <condition_variable>
#include <deque>
#include <latch>
#include <mutex>
#include <thread>
#include <vector>
#include <type_traits>
#include <utility>

#if defined(__GNUC__) || defined(__clang__)
#define YATRICES_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define YATRICES_RESTRICT __restrict
#else
#define YATRICES_RESTRICT
#endif

#define YATRICES_PRAGMA(x) _Pragma(#x)

#if YATRICES_SPEED == YATRICES_SPEED_OMP_SIMD
#define YATRICES_SIMD          YATRICES_PRAGMA(omp simd)
#define YATRICES_SIMD_SUM(var) YATRICES_PRAGMA(omp simd reduction(+ : var))
#else
#define YATRICES_SIMD
#define YATRICES_SIMD_SUM(var)
#endif

namespace yatrices {
namespace detail {


enum class Speed { scalar = 1, unroll = 2, accumulators = 3, omp_simd = 4, threads = 5 };

inline constexpr Speed kSpeed = static_cast<Speed>(YATRICES_SPEED);
inline constexpr std::size_t kThreadMin = YATRICES_THREAD_MIN;
inline constexpr unsigned kMaxThreads = YATRICES_MAX_THREADS;
inline constexpr std::size_t kTile = YATRICES_TILE;
inline constexpr std::size_t kColTile = YATRICES_COL_TILE;

static_assert(kThreadMin >= 64, "YATRICES_THREAD_MIN is too small to be worth a thread");
static_assert(kMaxThreads >= 1, "YATRICES_MAX_THREADS must be at least 1");
static_assert(kTile >= 1, "YATRICES_TILE must be at least 1");
static_assert(kColTile >= 1, "YATRICES_COL_TILE must be at least 1");

constexpr const char* speed_name() noexcept {
    switch (kSpeed) {
        case Speed::scalar:       return "SCALAR";
        case Speed::unroll:       return "UNROLL";
        case Speed::accumulators: return "ACCUMULATORS";
        case Speed::omp_simd:     return "OMP_SIMD";
        case Speed::threads:      return "THREADS";
    }
    return "UNKNOWN";
}


inline constexpr std::size_t kAlignment = 64;
inline constexpr std::align_val_t kAlign{kAlignment};

template <typename T>
inline T* aligned(T* p) noexcept {
    return std::assume_aligned<kAlignment>(p);
}

template <typename T>
T* allocate(std::size_t n) {
    if (n == 0) return nullptr;
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        throw AllocationSizeError(n, sizeof(T));
    }
    try {
        return static_cast<T*>(::operator new(n * sizeof(T), kAlign));
    } catch (const std::bad_alloc&) {
        throw OutOfMemoryError(n, sizeof(T));
    }
}

template <typename T>
std::size_t checked_count(std::size_t rows, std::size_t cols) {
    if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw AllocationSizeError(rows, cols, sizeof(T));
    }
    return rows * cols;
}

inline void release(void* p) noexcept {
    if (p != nullptr) ::operator delete(p, kAlign);
}

template <typename U>
inline constexpr std::size_t kLanes = 128 / sizeof(U);


inline thread_local bool tl_inside_part = false;

inline unsigned thread_parts(std::size_t work) noexcept {
    if constexpr (kSpeed != Speed::threads) {
        (void)work;
        return 1;
    } else {
        if (work < kThreadMin || tl_inside_part) return 1;
        static const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
        const std::size_t by_size = work / (kThreadMin / 4);
        const std::size_t parts =
            std::min<std::size_t>({cores, kMaxThreads, std::max<std::size_t>(by_size, 1)});
        return static_cast<unsigned>(parts);
    }
}

// A small thread pool, started once (roadmap E1).
//
// Before: every threaded call created and joined fresh std::jthreads, which costs tens of
// microseconds each time. Now the helper threads are created the first time they are needed
// and then wait for work, so a threaded call only pays for a lock and a wake-up.
//
// The pool is created with new and never deleted on purpose: on Windows, joining threads
// while a DLL (the Python module) is being unloaded can hang the process.
class ThreadPool {
public:
    struct Task {
        void (*call)(void* fn, unsigned part, std::size_t lo, std::size_t hi) noexcept;
        void* fn;
        unsigned part;
        std::size_t lo;
        std::size_t hi;
        std::latch* done;
    };

    explicit ThreadPool(unsigned helpers) {
        workers_.reserve(helpers);
        for (unsigned k = 0; k < helpers; ++k) {
            try {
                workers_.emplace_back([this] { work(); });
            } catch (...) {
                break;  // fewer helpers than asked: the caller still does its own part
            }
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    [[nodiscard]] std::size_t helpers() const noexcept { return workers_.size(); }

    // Queues a task. Returns false (and queues nothing) if memory runs out, so the caller can
    // run that part itself.
    bool submit(const Task& t) noexcept {
        try {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                queue_.push_back(t);
            }
            wake_.notify_one();
            return true;
        } catch (...) {
            return false;
        }
    }

    static ThreadPool& instance() {
        static ThreadPool* pool = new ThreadPool(
            std::min(kMaxThreads, std::max(1u, std::thread::hardware_concurrency())) - 1);
        return *pool;
    }

private:
    void work() noexcept {
        tl_inside_part = true;  // a helper never splits its own part again
        for (;;) {
            Task t;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [this] { return !queue_.empty(); });
                t = queue_.front();
                queue_.pop_front();
            }
            t.call(t.fn, t.part, t.lo, t.hi);
            t.done->count_down();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Task> queue_;
    std::vector<std::thread> workers_;
};

template <typename Fn>
void run_parts(std::size_t n, unsigned parts, Fn&& fn) noexcept {
    if (parts <= 1) {
        fn(0u, std::size_t{0}, n);
        return;
    }
    std::size_t chunk = (n + parts - 1) / parts;
    chunk = (chunk + 15) / 16 * 16;

    using F = std::remove_reference_t<Fn>;
    auto call = [](void* f, unsigned p, std::size_t lo, std::size_t hi) noexcept {
        (*static_cast<F*>(f))(p, lo, hi);
    };

    ThreadPool* pool = nullptr;
    try {
        pool = &ThreadPool::instance();
    } catch (...) {
        pool = nullptr;
    }

    // Count the parts that really have work, so the latch knows how many to wait for.
    unsigned helpers_used = 0;
    for (unsigned p = 1; p < parts; ++p) {
        const std::size_t lo = std::min(n, p * chunk);
        if (lo == std::min(n, lo + chunk)) break;
        ++helpers_used;
    }

    std::latch done(static_cast<std::ptrdiff_t>(helpers_used));
    for (unsigned p = 1; p <= helpers_used; ++p) {
        const std::size_t lo = std::min(n, p * chunk);
        const std::size_t hi = std::min(n, lo + chunk);
        const bool queued = pool != nullptr && pool->helpers() != 0 &&
                            pool->submit({call, const_cast<void*>(static_cast<const void*>(std::addressof(fn))),
                                          p, lo, hi, &done});
        if (!queued) {
            const bool was = std::exchange(tl_inside_part, true);
            fn(p, lo, hi);
            tl_inside_part = was;
            done.count_down();
        }
    }
    const bool was = std::exchange(tl_inside_part, true);
    fn(0u, std::size_t{0}, std::min(n, chunk));
    tl_inside_part = was;
    done.wait();
}

template <typename Fn>
void for_each_block(std::size_t blocks, std::size_t work, Fn&& fn) noexcept {
    const unsigned parts =
        static_cast<unsigned>(std::min<std::size_t>(thread_parts(work), blocks));
    run_parts(blocks, parts, [&fn](unsigned, std::size_t lo, std::size_t hi) { fn(lo, hi); });
}


template <typename Body>
inline void loop_range(std::size_t lo, std::size_t hi, Body& body) noexcept {
    if constexpr (kSpeed == Speed::unroll) {
        std::size_t i = lo;
        for (; i + 4 <= hi; i += 4) {
            body(i);
            body(i + 1);
            body(i + 2);
            body(i + 3);
        }
        for (; i < hi; ++i) body(i);
    } else {
        YATRICES_SIMD
        for (std::size_t i = lo; i < hi; ++i) body(i);
    }
}

template <typename Body>
void for_each_index(std::size_t n, Body body) noexcept {
    run_parts(n, thread_parts(n),
              [&body](unsigned, std::size_t lo, std::size_t hi) { loop_range(lo, hi, body); });
}

template <typename U, typename F, typename C>
U reduce_range(std::size_t lo, std::size_t hi, U init, F& f, C& combine) noexcept {
    if constexpr (kSpeed == Speed::scalar) {
        U acc = init;
        for (std::size_t i = lo; i < hi; ++i) acc = combine(acc, f(i));
        return acc;
    } else if constexpr (kSpeed == Speed::unroll) {
        U a0 = init, a1 = init, a2 = init, a3 = init;
        std::size_t i = lo;
        for (; i + 4 <= hi; i += 4) {
            a0 = combine(a0, f(i));
            a1 = combine(a1, f(i + 1));
            a2 = combine(a2, f(i + 2));
            a3 = combine(a3, f(i + 3));
        }
        for (; i < hi; ++i) a0 = combine(a0, f(i));
        return combine(combine(a0, a1), combine(a2, a3));
    } else {
        constexpr std::size_t K = kLanes<U>;
        U acc[K];
        for (std::size_t j = 0; j < K; ++j) acc[j] = init;
        std::size_t i = lo;
        for (; i + K <= hi; i += K) {
            YATRICES_SIMD
            for (std::size_t j = 0; j < K; ++j) acc[j] = combine(acc[j], f(i + j));
        }
        for (std::size_t w = K / 2; w > 0; w /= 2) {
            for (std::size_t j = 0; j < w; ++j) acc[j] = combine(acc[j], acc[j + w]);
        }
        U total = acc[0];
        for (; i < hi; ++i) total = combine(total, f(i));
        return total;
    }
}

template <typename U, typename F, typename C>
U reduce_index(std::size_t n, U init, F f, C combine) noexcept {
    const unsigned parts = thread_parts(n);
    if (parts <= 1) return reduce_range(0, n, init, f, combine);
    std::array<U, kMaxThreads> partial;
    partial.fill(init);
    run_parts(n, parts, [&](unsigned p, std::size_t lo, std::size_t hi) {
        partial[p] = reduce_range(lo, hi, init, f, combine);
    });
    U total = init;
    for (unsigned p = 0; p < parts; ++p) total = combine(total, partial[p]);
    return total;
}

template <typename U, typename F>
U sum_index(std::size_t n, F f) noexcept {
    if constexpr (kSpeed == Speed::omp_simd) {
        U s{0};
        YATRICES_SIMD_SUM(s)
        for (std::size_t i = 0; i < n; ++i) s += f(i);
        return s;
    } else {
        return reduce_index(n, U{0}, f, [](U a, U b) { return a + b; });
    }
}

template <typename T>
using bits_t = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;

template <typename T, typename F>
T max_abs_index(std::size_t n, F f) noexcept {
    using B = bits_t<T>;
    const B best = reduce_index(
        n, B{0}, [f](std::size_t i) { return std::bit_cast<B>(std::fabs(f(i))); },
        [](B p, B q) { return p > q ? p : q; });
    return std::bit_cast<T>(best);
}


template <typename T>
T dot_kernel(const T* YATRICES_RESTRICT a, const T* YATRICES_RESTRICT b,
             std::size_t n) noexcept {
    return sum_index<T>(n, [a, b](std::size_t i) { return a[i] * b[i]; });
}

template <typename T>
void axpy_kernel(T* YATRICES_RESTRICT y, const T* YATRICES_RESTRICT x, T alpha,
                 std::size_t n) noexcept {
    for_each_index(n, [y, x, alpha](std::size_t i) { y[i] += alpha * x[i]; });
}

template <typename T, typename Op>
void zip_kernel(T* YATRICES_RESTRICT out, const T* YATRICES_RESTRICT a,
                const T* YATRICES_RESTRICT b, std::size_t n, Op op) noexcept {
    for_each_index(n, [out, a, b, op](std::size_t i) { out[i] = op(a[i], b[i]); });
}

template <typename T, typename Op>
void update_kernel(T* YATRICES_RESTRICT a, const T* YATRICES_RESTRICT b, std::size_t n,
                   Op op) noexcept {
    for_each_index(n, [a, b, op](std::size_t i) { a[i] = op(a[i], b[i]); });
}

template <typename T, typename Op>
void map_kernel(T* YATRICES_RESTRICT out, const T* YATRICES_RESTRICT a, std::size_t n,
                Op op) noexcept {
    for_each_index(n, [out, a, op](std::size_t i) { out[i] = op(a[i]); });
}

template <typename T, typename Op>
void apply_kernel(T* a, std::size_t n, Op op) noexcept {
    for_each_index(n, [a, op](std::size_t i) { a[i] = op(a[i]); });
}

template <typename T>
void fill_kernel(T* a, std::size_t n, T value) noexcept {
    for_each_index(n, [a, value](std::size_t i) { a[i] = value; });
}

template <typename T, typename F>
T sum_map_kernel(const T* a, std::size_t n, F f) noexcept {
    return sum_index<T>(n, [a, f](std::size_t i) { return f(a[i]); });
}

template <typename T, typename F>
T sum_zip_kernel(const T* YATRICES_RESTRICT a, const T* YATRICES_RESTRICT b, std::size_t n,
                 F f) noexcept {
    return sum_index<T>(n, [a, b, f](std::size_t i) { return f(a[i], b[i]); });
}

template <typename T>
T prod_kernel(const T* a, std::size_t n) noexcept {
    return reduce_index(n, T{1}, [a](std::size_t i) { return a[i]; },
                        [](T p, T q) { return p * q; });
}

template <typename T>
T min_kernel(const T* a, std::size_t n) noexcept {
    return reduce_index(n, a[0], [a](std::size_t i) { return a[i]; },
                        [](T p, T q) { return (p != p || p <= q) ? p : q; });
}

template <typename T>
T max_kernel(const T* a, std::size_t n) noexcept {
    return reduce_index(n, a[0], [a](std::size_t i) { return a[i]; },
                        [](T p, T q) { return (p != p || p >= q) ? p : q; });
}

template <typename T>
T max_abs_kernel(const T* a, std::size_t n) noexcept {
    return max_abs_index<T>(n, [a](std::size_t i) { return a[i]; });
}

template <typename T>
T max_abs_diff_kernel(const T* a, const T* b, std::size_t n) noexcept {
    return max_abs_index<T>(n, [a, b](std::size_t i) { return a[i] - b[i]; });
}

template <typename Pred>
std::size_t count_kernel(std::size_t n, Pred pred) noexcept {
    return sum_index<std::size_t>(
        n, [pred](std::size_t i) { return pred(i) ? std::size_t{1} : std::size_t{0}; });
}

template <typename T>
std::size_t count_not_finite(const T* a, std::size_t n) noexcept {
    return count_kernel(n, [a](std::size_t i) { return !(a[i] - a[i] == T{0}); });
}

template <typename T>
std::size_t count_nan(const T* a, std::size_t n) noexcept {
    return count_kernel(n, [a](std::size_t i) { return a[i] != a[i]; });
}

}
}
