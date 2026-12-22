#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>

#include "yatrices/yatrices.hpp"

using namespace yatrices;

int main() {
    std::printf("YatricesEngine %s\n\n", version().c_str());

    std::puts("1. Masks: one true/false answer per element");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Vecd temps{21.5, 19.0, nan, 30.2, 0.0, 25.1, 17.8};
    std::cout << "   temps        = " << temps << "\n";
    std::cout << "   temps > 20   = " << greater(temps, 20.0) << "\n";
    Mask broken = isnan(temps) | equal(temps, 0.0);
    std::cout << "   broken       = " << broken << "\n";
    std::printf("   broken.count() = %zu, any = %d, all = %d\n\n", broken.count(), broken.any(),
                broken.all());

    std::puts("2. Choosing, selecting and writing with a mask");
    assign_where(temps, broken, 20.0);
    std::cout << "   broken -> 20 = " << temps << "\n";
    assign_where(temps, greater(temps, 28.0), 28.0);
    std::cout << "   capped at 28 = " << temps << "\n";
    std::cout << "   select(temps > 20)         = " << select(temps, greater(temps, 20.0)) << "\n";
    std::cout << "   where(temps > 20, temps, 0) = " << where(greater(temps, 20.0), temps, 0.0)
              << "\n\n";

    std::puts("3. Sorting, searching and summarising");
    std::cout << "   sorted     = " << sorted(temps) << "\n";
    std::cout << "   argsort    =";
    for (std::size_t i : argsort(temps)) std::printf(" %zu", i);
    std::puts("");
    std::cout << "   cumsum     = " << cumsum(temps) << "\n";
    std::cout << "   diff       = " << diff(temps) << "\n";
    std::printf("   median     = %g, 75th percentile = %g\n", median(temps),
                percentile(temps, 75.0));
    std::cout << "   unique     = " << unique(Vecd{3, 1, 3, 2, 1}) << "\n";
    std::size_t at = find(temps, 25.1);
    std::printf("   find(25.1) = %zu, find(99) is npos: %d\n\n", at, find(temps, 99.0) == npos);

    std::puts("4. A matrix you can edit, stack and split");
    Matrixd A{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}};
    std::cout << "   A.block(0, 1, 2, 2) =\n" << A.block(0, 1, 2, 2) << "\n";
    A.set_row(1, Vecd{0, 0, 0, 0});
    A.set_col(3, Vecd{-1, -2, -3});
    std::cout << "   after set_row(1, zeros) and set_col(3, ...):\n" << A << "\n";
    Matrixd wide = hstack<double>({A, A});
    std::printf("   hstack shape = %zu x %zu\n", wide.rows(), wide.cols());
    auto [left, right] = hsplit(wide, 4);
    std::printf("   hsplit gives A back twice: %d\n", left == A && right == A);
    A.append_row(Vecd{7, 7, 7, 7});
    A.erase_col(0);
    std::printf("   append_row then erase_col(0) -> %zu x %zu\n\n", A.rows(), A.cols());

    std::puts("5. Statistics per row and per column");
    Matrixd X{{2, 4, 6}, {1, 1, 4}, {9, 3, 0}};
    std::cout << "   min_rows = " << X.min_rows() << ", max_cols = " << X.max_cols() << "\n";
    auto [row, col] = X.argmax();
    std::printf("   argmax = (%zu, %zu)\n", row, col);
    std::cout << "   std_cols = " << X.std_cols() << "\n";
    std::cout << "   row_norms = " << row_norms(X) << ", norm_fro = " << norm_fro(X) << "\n";
    std::cout << "   softmax_rows, rows add up to 1: " << softmax_rows(X).sum_rows() << "\n\n";

    std::puts("6. CSV round trip, and a FileError");
    auto path = std::filesystem::temp_directory_path() / "yatrices_features_tour.csv";
    save_csv(X, path.string());
    std::printf("   load_matrix_csv(save_csv(X)) == X: %d\n",
                load_matrix_csv<double>(path.string()) == X);
    std::filesystem::remove(path);
    try {
        Matrixd missing = load_matrix_csv<double>(path.string());
        std::printf("   (not reached) %zu\n", missing.rows());
    } catch (const FileError& e) {
        std::printf("   FileError: %s\n", e.what());
    }
}
