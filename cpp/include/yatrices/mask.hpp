#pragma once

// Mask: a row of true/false answers, one per element of a Vec or a Matrix.
//
// Comparisons such as greater(v, 3.0) give a Mask; a Mask then picks elements
// (select(v, m)), chooses between two sources (where(m, a, b)) or is counted (m.count()).
// A Mask is 1-D (made from a Vec) or 2-D (made from a Matrix); two masks combine with
// &, | and ^ only when their shapes match.

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iosfwd>
#include <string>
#include <vector>

namespace yatrices {

class Mask {
public:
    Mask() noexcept = default;
    explicit Mask(std::size_t n, bool value = false);
    Mask(std::size_t rows, std::size_t cols, bool value);
    Mask(std::initializer_list<bool> values);

    [[nodiscard]] std::size_t size() const noexcept { return bits_.size(); }
    [[nodiscard]] bool empty() const noexcept { return bits_.empty(); }
    [[nodiscard]] int ndim() const noexcept { return ndim_; }
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }

    [[nodiscard]] bool operator[](std::size_t i) const noexcept { return bits_[i] != 0; }
    [[nodiscard]] bool operator()(std::size_t i, std::size_t j) const noexcept {
        return bits_[i * cols_ + j] != 0;
    }
    [[nodiscard]] bool at(std::size_t i) const;
    void set(std::size_t i, bool value) noexcept { bits_[i] = value ? 1 : 0; }

    std::uint8_t*       data() noexcept { return bits_.data(); }
    const std::uint8_t* data() const noexcept { return bits_.data(); }

    [[nodiscard]] bool any() const noexcept;
    [[nodiscard]] bool all() const noexcept;
    [[nodiscard]] std::size_t count() const noexcept;
    // Flat positions of the true entries, in order (row after row for a 2-D mask).
    [[nodiscard]] std::vector<std::size_t> indices() const;

    [[nodiscard]] bool same_shape(const Mask& other) const noexcept {
        return ndim_ == other.ndim_ && rows_ == other.rows_ && cols_ == other.cols_;
    }

    Mask& operator&=(const Mask& other);
    Mask& operator|=(const Mask& other);
    Mask& operator^=(const Mask& other);
    void flip() noexcept;

private:
    std::vector<std::uint8_t> bits_;
    std::size_t rows_ = 0;
    std::size_t cols_ = 1;
    int ndim_ = 1;
};

[[nodiscard]] Mask operator&(Mask a, const Mask& b);
[[nodiscard]] Mask operator|(Mask a, const Mask& b);
[[nodiscard]] Mask operator^(Mask a, const Mask& b);
[[nodiscard]] Mask operator~(Mask a);
[[nodiscard]] bool operator==(const Mask& a, const Mask& b) noexcept;

[[nodiscard]] std::string to_string(const Mask& m);
std::ostream& operator<<(std::ostream& os, const Mask& m);

}
