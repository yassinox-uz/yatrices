#pragma once

// Saving and loading as plain text (CSV), readable by Excel, NumPy and a text editor.
//   A Vec is written one number per line.
//   A Matrix is written one row per line, numbers separated by commas.
// Numbers are written with enough digits (max_digits10) to be read back exactly.
//   save_csv(v, "v.csv");            Vec<double> w = load_vec_csv<double>("v.csv");
//   save_csv(A, "A.csv");            Matrix<double> B = load_matrix_csv<double>("A.csv");

#include <string>

#include "yatrices/matrix.hpp"
#include "yatrices/vector.hpp"

namespace yatrices {

template <Scalar T> void save_csv(const Vec<T>& v, const std::string& path);
template <Scalar T> void save_csv(const Matrix<T>& A, const std::string& path);
template <Scalar T> [[nodiscard]] Vec<T> load_vec_csv(const std::string& path);
template <Scalar T> [[nodiscard]] Matrix<T> load_matrix_csv(const std::string& path);

}
