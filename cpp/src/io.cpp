#include "yatrices/io.hpp"

#include "yatrices/errors.hpp"

#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace yatrices {
namespace {

template <Scalar T>
std::ofstream open_out(const char* who, const std::string& path) {
    std::ofstream out(path);
    if (!out) throw FileError(who, path, "cannot open the file for writing.");
    out.precision(std::numeric_limits<T>::max_digits10);
    return out;
}

std::ifstream open_in(const char* who, const std::string& path) {
    std::ifstream in(path);
    if (!in) throw FileError(who, path, "cannot open the file for reading (does it exist?).");
    return in;
}

std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r");
    if (first == std::string::npos) return "";
    const auto last = s.find_last_not_of(" \t\r");
    return s.substr(first, last - first + 1);
}

template <Scalar T>
T parse_number(const char* who, const std::string& path, const std::string& text,
               std::size_t line) {
    const std::string t = trim(text);
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(t.c_str(), &end);
    if (t.empty() || end != t.c_str() + t.size()) {
        throw FileError(who, path, "line " + std::to_string(line) + ": '" + t +
                                       "' is not a number.");
    }
    return static_cast<T>(value);
}

void check_written(const char* who, const std::string& path, const std::ofstream& out) {
    if (!out) throw FileError(who, path, "writing failed (is the disk full?).");
}

}

template <Scalar T>
void save_csv(const Vec<T>& v, const std::string& path) {
    std::ofstream out = open_out<T>("save_csv", path);
    for (std::size_t i = 0; i < v.size(); ++i) out << v[i] << '\n';
    out.flush();
    check_written("save_csv", path, out);
}

template <Scalar T>
void save_csv(const Matrix<T>& A, const std::string& path) {
    std::ofstream out = open_out<T>("save_csv", path);
    for (std::size_t i = 0; i < A.rows(); ++i) {
        for (std::size_t j = 0; j < A.cols(); ++j) {
            if (j != 0) out << ',';
            out << A(i, j);
        }
        out << '\n';
    }
    out.flush();
    check_written("save_csv", path, out);
}

template <Scalar T>
Vec<T> load_vec_csv(const std::string& path) {
    std::ifstream in = open_in("load_vec_csv", path);
    Vec<T> v;
    std::string line;
    std::size_t number = 0;
    while (std::getline(in, line)) {
        ++number;
        if (trim(line).empty()) continue;
        v.push_back(parse_number<T>("load_vec_csv", path, line, number));
    }
    return v;
}

template <Scalar T>
Matrix<T> load_matrix_csv(const std::string& path) {
    std::ifstream in = open_in("load_matrix_csv", path);
    std::vector<T> values;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::string line;
    std::size_t number = 0;
    while (std::getline(in, line)) {
        ++number;
        if (trim(line).empty()) continue;
        std::stringstream cells(line);
        std::string cell;
        std::size_t count = 0;
        while (std::getline(cells, cell, ',')) {
            values.push_back(parse_number<T>("load_matrix_csv", path, cell, number));
            ++count;
        }
        if (rows == 0) {
            cols = count;
        } else if (count != cols) {
            throw FileError("load_matrix_csv", path,
                            "line " + std::to_string(number) + " has " + std::to_string(count) +
                                " numbers, but the first row has " + std::to_string(cols) + ".");
        }
        ++rows;
    }
    Matrix<T> A(rows, cols, uninitialised);
    for (std::size_t k = 0; k < values.size(); ++k) A.data()[k] = values[k];
    return A;
}

template void save_csv<float>(const Vec<float>&, const std::string&);
template void save_csv<double>(const Vec<double>&, const std::string&);
template void save_csv<float>(const Matrix<float>&, const std::string&);
template void save_csv<double>(const Matrix<double>&, const std::string&);
template Vec<float> load_vec_csv<float>(const std::string&);
template Vec<double> load_vec_csv<double>(const std::string&);
template Matrix<float> load_matrix_csv<float>(const std::string&);
template Matrix<double> load_matrix_csv<double>(const std::string&);

}
