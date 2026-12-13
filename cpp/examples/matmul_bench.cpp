
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "yatrices/yatrices.hpp"

using yatrices::Matrixd;

namespace {

template <typename F>
double seconds(F&& f) {
    const auto start = std::chrono::steady_clock::now();
    f();
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(stop - start).count();
}

}

int main(int argc, char** argv) {
    const std::size_t n = argc > 1 ? static_cast<std::size_t>(std::atoi(argv[1])) : 512;
    const Matrixd A = Matrixd::random(n, n, 1, -1.0, 1.0);
    const Matrixd B = Matrixd::random(n, n, 2, -1.0, 1.0);

    Matrixd naive, blocked;
    const double t_naive = seconds([&] { naive = yatrices::matmul_naive(A, B); });
    const double t_blocked = seconds([&] { blocked = yatrices::matmul(A, B); });

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    std::printf("n = %zu\n", n);
    std::printf("naive   i-j-k : %8.3f s  %6.2f GFLOP/s\n", t_naive, flops / t_naive * 1e-9);
    std::printf("blocked i-k-j : %8.3f s  %6.2f GFLOP/s\n", t_blocked, flops / t_blocked * 1e-9);
    std::printf("speed-up      : %8.1fx\n", t_naive / t_blocked);
    std::printf("same answer   : %s\n", yatrices::allclose(naive, blocked, 1e-10, 1e-10) ? "yes" : "NO");
    return 0;
}
