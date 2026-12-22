#include "yatrices/mask.hpp"

#include "yatrices/errors.hpp"

#include <algorithm>
#include <ostream>
#include <string>

namespace yatrices {
namespace {

void check_same(const char* who, const Mask& a, const Mask& b) {
    if (a.same_shape(b)) return;
    if (a.ndim() == 1 && b.ndim() == 1) throw SizeMismatchError(who, a.size(), b.size());
    throw ShapeMismatchError(who, a.rows(), a.cols(), b.rows(), b.cols(),
                             "both masks must have the same shape");
}

}

Mask::Mask(std::size_t n, bool value) : bits_(n, value ? 1 : 0), rows_(n), cols_(1), ndim_(1) {}

Mask::Mask(std::size_t rows, std::size_t cols, bool value)
    : bits_(rows * cols, value ? 1 : 0), rows_(rows), cols_(cols), ndim_(2) {}

Mask::Mask(std::initializer_list<bool> values) : rows_(values.size()), cols_(1), ndim_(1) {
    bits_.reserve(values.size());
    for (bool b : values) bits_.push_back(b ? 1 : 0);
}

bool Mask::at(std::size_t i) const {
    if (i >= bits_.size()) throw IndexError("Mask::at", i, bits_.size());
    return bits_[i] != 0;
}

bool Mask::any() const noexcept {
    return std::any_of(bits_.begin(), bits_.end(), [](std::uint8_t b) { return b != 0; });
}

bool Mask::all() const noexcept {
    return std::all_of(bits_.begin(), bits_.end(), [](std::uint8_t b) { return b != 0; });
}

std::size_t Mask::count() const noexcept {
    std::size_t c = 0;
    for (std::uint8_t b : bits_) c += b;
    return c;
}

std::vector<std::size_t> Mask::indices() const {
    std::vector<std::size_t> out;
    out.reserve(count());
    for (std::size_t i = 0; i < bits_.size(); ++i) {
        if (bits_[i]) out.push_back(i);
    }
    return out;
}

Mask& Mask::operator&=(const Mask& other) {
    check_same("Mask &", *this, other);
    for (std::size_t i = 0; i < bits_.size(); ++i) bits_[i] &= other.bits_[i];
    return *this;
}

Mask& Mask::operator|=(const Mask& other) {
    check_same("Mask |", *this, other);
    for (std::size_t i = 0; i < bits_.size(); ++i) bits_[i] |= other.bits_[i];
    return *this;
}

Mask& Mask::operator^=(const Mask& other) {
    check_same("Mask ^", *this, other);
    for (std::size_t i = 0; i < bits_.size(); ++i) bits_[i] ^= other.bits_[i];
    return *this;
}

void Mask::flip() noexcept {
    for (std::uint8_t& b : bits_) b ^= 1;
}

Mask operator&(Mask a, const Mask& b) { return a &= b; }
Mask operator|(Mask a, const Mask& b) { return a |= b; }
Mask operator^(Mask a, const Mask& b) { return a ^= b; }

Mask operator~(Mask a) {
    a.flip();
    return a;
}

bool operator==(const Mask& a, const Mask& b) noexcept {
    if (!a.same_shape(b)) return false;
    return std::equal(a.data(), a.data() + a.size(), b.data());
}

std::string to_string(const Mask& m) {
    auto word = [](bool b) { return b ? std::string("True") : std::string("False"); };
    std::string out = "[";
    if (m.ndim() == 1) {
        for (std::size_t i = 0; i < m.size(); ++i) {
            if (i != 0) out += ", ";
            out += word(m[i]);
        }
        return out + "]";
    }
    for (std::size_t i = 0; i < m.rows(); ++i) {
        if (i != 0) out += ",\n ";
        out += "[";
        for (std::size_t j = 0; j < m.cols(); ++j) {
            if (j != 0) out += ", ";
            out += word(m(i, j));
        }
        out += "]";
    }
    return out + "]";
}

std::ostream& operator<<(std::ostream& os, const Mask& m) { return os << to_string(m); }

}
