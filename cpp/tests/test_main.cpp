#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <ranges>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "yatrices/yatrices.hpp"

using namespace yatrices;

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(...)                                                               \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(__VA_ARGS__)) {                                                    \
            ++g_failures;                                                        \
            std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
        }                                                                        \
    } while (0)

#define CHECK_THROWS(expr, Error)                                                \
    do {                                                                         \
        ++g_checks;                                                              \
        bool thrown = false;                                                     \
        try {                                                                    \
            (void)(expr);                                                        \
        } catch (const Error&) {                                                 \
            thrown = true;                                                       \
        } catch (...) {                                                          \
        }                                                                        \
        if (!thrown) {                                                           \
            ++g_failures;                                                        \
            std::printf("FAILED %s:%d: %s did not throw %s\n", __FILE__, __LINE__, \
                        #expr, #Error);                                          \
        }                                                                        \
    } while (0)

template <typename T>
bool close(T a, T b) {
    return approx_equal(a, b);
}

template <typename T>
void test_vec_new_features() {
    using V = Vec<T>;

    CHECK((V::ones(3) == V{1, 1, 1}));
    CHECK((V::unit(4, 2) == V{0, 0, 1, 0}));
    CHECK_THROWS(V::unit(3, 3), IndexError);
    CHECK((V::linspace(0, 1, 5) == V{0, 0.25, 0.5, 0.75, 1}));
    CHECK(V::linspace(2, 7, 1).size() == 1 && V::linspace(2, 7, 0).empty());
    CHECK(V::linspace(T(0.1), T(0.7), 7)[6] == T(0.7));

    V v{3, -1, 4, -1, 5};
    CHECK(v.argmin() == 1);
    CHECK(v.argmax() == 4);
    CHECK_THROWS(V().argmax(), EmptyVectorError);
    CHECK(close(v.prod(), T(60)));
    CHECK(V().prod() == T(1));

    V w{2, 4, 4, 4, 5, 5, 7, 9};
    CHECK(close(w.variance(false), T(4)));
    CHECK(close(w.variance(true), T(32) / T(7)));
    CHECK(close(w.stddev(false), T(2)));
    CHECK_THROWS(V{1}.variance(true), WrongSizeError);
    CHECK(close(V{1}.variance(false), T(0)));

    V n{3, 4};
    CHECK(allclose(n.normalised(), V{0.6, 0.8}));
    n.normalise();
    CHECK(close(n.norm2(), T(1)));
    CHECK_THROWS(V(3).normalise(), ZeroVectorError);

    CHECK((V{0, 1e-9, -2, 0}.count_nonzero() == 2));
    CHECK((V{0, 1e-9, -2, 0}.count_nonzero(T(1e-6)) == 1));
    CHECK(!V{1, 2}.has_nan());
    CHECK((V{1, std::numeric_limits<T>::quiet_NaN()}.has_nan()));

    V a{1, 2, 3}, b{4, 6, 3};
    CHECK((lincomb(2, a, -1, b) == V{-2, -2, 3}));
    CHECK((lerp(a, b, 0) == a) && (lerp(a, b, 1) == b));
    CHECK(allclose(lerp(a, b, 0.5), V{2.5, 4, 3}));
    CHECK(close(distance(a, b), T(5)));
    CHECK(close(distance1(a, b), T(7)));
    CHECK(close(distance_inf(a, b), T(4)));
    CHECK(distance(a, a) == T(0));
    CHECK_THROWS(distance(a, V(2)), SizeMismatchError);

    const T big = std::numeric_limits<T>::max() / 4;
    CHECK(close(distance(V{big, 0}, V{0, 0}), big));
    const T tiny = std::numeric_limits<T>::min() * 4;
    CHECK(close(distance(V{tiny, 0}, V{0, 0}), tiny));

    CHECK(close(cosine_similarity(V{1, 0}, V{0, 5}), T(0)));
    CHECK(close(cosine_similarity(V{1, 1}, V{2, 2}), T(1)));
    CHECK_THROWS(cosine_similarity(V{0, 0}, V{1, 1}), ZeroVectorError);

    V sq{1, 2, 3};
    sq.apply([](T x) { return x * x; });
    CHECK((sq == V{1, 4, 9}));
    CHECK((V{1, 2} != V{1, 3}) && (V{1, 2} != V{1, 2, 3}));
}

template <typename T>
void test_matrix_construction() {
    using M = Matrix<T>;

    M z(2, 3);
    CHECK(z.rows() == 2 && z.cols() == 3 && z.size() == 6);
    CHECK(z.sum() == T(0) && !z.empty() && !z.is_square());
    CHECK(M(2, 2, 7).sum() == T(28));
    CHECK(M().empty() && M(0, 5).empty() && M(5, 0).empty());

    M A{{1, 2, 3},
        {4, 5, 6}};
    CHECK(A(0, 0) == 1 && A(0, 2) == 3 && A(1, 0) == 4 && A(1, 2) == 6);
    CHECK(A.data()[5] == 6);
    CHECK(A.row_data(1)[0] == 4);
    CHECK_THROWS((M{{1, 2}, {3}}), RaggedRowsError);

    CHECK(A.at(1, 2) == 6);
    CHECK_THROWS(A.at(2, 0), IndexError);
    CHECK_THROWS(A.at(0, 3), IndexError);

    CHECK(reinterpret_cast<std::uintptr_t>(M(3, 5).data()) % 64 == 0);

    M B = A;
    B(0, 0) = 100;
    CHECK(A(0, 0) == 1);
    M C = std::move(B);
    CHECK(C(0, 0) == 100 && B.data() == nullptr && B.rows() == 0);
    M D(3, 2);
    const T* before = D.data();
    D = A;
    CHECK(D.data() == before && D.rows() == 2 && D.cols() == 3 && allclose(D, A));
    M E(1, 1);
    E = A;
    CHECK(allclose(E, A));
    E = E;
    CHECK(allclose(E, A));

    M R = A;
    R.reshape(3, 2);
    CHECK(R.rows() == 3 && R(2, 1) == 6 && R(1, 0) == 3);
    CHECK_THROWS(R.reshape(4, 2), ShapeMismatchError);
    CHECK((A.flatten() == Vec<T>{1, 2, 3, 4, 5, 6}));
}

template <typename T>
void test_matrix_arithmetic() {
    using M = Matrix<T>;
    M A{{1, 2}, {3, 4}};
    M B{{10, 20}, {30, 40}};

    CHECK(allclose(A + B, M{{11, 22}, {33, 44}}));
    CHECK(allclose(B - A, M{{9, 18}, {27, 36}}));
    CHECK(allclose(-A, M{{-1, -2}, {-3, -4}}));
    CHECK(allclose(2 * A, M{{2, 4}, {6, 8}}));
    CHECK(allclose(A * 0.5, M{{0.5, 1}, {1.5, 2}}));
    CHECK(allclose(B / 10, M{{1, 2}, {3, 4}}));
    CHECK(allclose(A + B + A, M{{12, 24}, {36, 48}}));
    CHECK(allclose(hadamard(A, B), M{{10, 40}, {90, 160}}));
    CHECK_THROWS(A + M(2, 3), ShapeMismatchError);
    CHECK_THROWS(hadamard(A, M(3, 2)), ShapeMismatchError);

    M C = A;
    C += B;
    C -= A;
    CHECK(allclose(C, B));
    C *= 2;
    C /= 4;
    CHECK(allclose(C, M{{5, 10}, {15, 20}}));
    C += C;
    CHECK(allclose(C, M{{10, 20}, {30, 40}}));
    C -= C;
    CHECK(C.sum() == T(0));

    M F(2, 2);
    F.fill(3);
    F.apply([](T x) { return x * x; });
    CHECK(F.sum() == T(36));
}

template <typename T>
void test_matrix_transpose_and_diagonals() {
    using M = Matrix<T>;
    M A{{1, 2, 3},
        {4, 5, 6}};
    M At = A.transposed();
    CHECK(At.rows() == 3 && At.cols() == 2);
    CHECK(allclose(At, M{{1, 4}, {2, 5}, {3, 6}}));
    CHECK(allclose(At.transposed(), A));

    M L(70, 45, uninitialised);
    for (std::size_t i = 0; i < L.rows(); ++i)
        for (std::size_t j = 0; j < L.cols(); ++j) L(i, j) = T(i * 100 + j);
    M Lt = L.transposed();
    bool ok = true;
    for (std::size_t i = 0; i < L.rows(); ++i)
        for (std::size_t j = 0; j < L.cols(); ++j) ok = ok && Lt(j, i) == L(i, j);
    CHECK(ok);

    M S(67, 67, uninitialised);
    for (std::size_t k = 0; k < S.size(); ++k) S.data()[k] = T(k);
    M St = S.transposed();
    S.transpose_in_place();
    CHECK(allclose(S, St));
    CHECK_THROWS(A.transpose_in_place(), NotSquareError);

    M Q{{1, 2, 3},
        {4, 5, 6},
        {7, 8, 9}};
    CHECK(Q.trace() == T(15));
    CHECK_THROWS(A.trace(), NotSquareError);
    CHECK((Q.diagonal() == Vec<T>{1, 5, 9}));
    CHECK((Q.diagonal(1) == Vec<T>{2, 6}));
    CHECK((Q.diagonal(-1) == Vec<T>{4, 8}));
    CHECK((Q.diagonal(2) == Vec<T>{3}));
    CHECK(Q.diagonal(3).empty() && Q.diagonal(-7).empty());
    CHECK((A.diagonal() == Vec<T>{1, 5}));
    CHECK((A.diagonal(-1) == Vec<T>{4}));
    Q.set_diagonal(Vec<T>{0, 0, 0});
    CHECK(Q.trace() == T(0));
    Q.set_diagonal(Vec<T>{-1, -2}, -1);
    CHECK(Q(1, 0) == T(-1) && Q(2, 1) == T(-2));
    CHECK_THROWS(Q.set_diagonal(Vec<T>{1, 2}), WrongSizeError);
}

template <typename T>
void test_matrix_rows_and_reductions() {
    using M = Matrix<T>;
    M A{{1, 2, 3},
        {4, 5, 6}};

    M B = A;
    B.swap_rows(0, 1);
    CHECK(allclose(B, M{{4, 5, 6}, {1, 2, 3}}));
    B.scale_row(0, 0.5);
    CHECK(allclose(B, M{{2, 2.5, 3}, {1, 2, 3}}));
    B.add_row_multiple(1, 0, -0.5);
    CHECK(allclose(B, M{{2, 2.5, 3}, {0, 0.75, 1.5}}));
    B.add_row_multiple(0, 0, 1);
    CHECK(allclose(B, M{{4, 5, 6}, {0, 0.75, 1.5}}));

    CHECK(A.sum() == T(21) && close(A.mean(), T(3.5)));
    CHECK(A.min() == T(1) && A.max() == T(6));
    CHECK((M{{-7, 2}, {3, 4}}.max_abs() == T(7)));
    CHECK_THROWS(M().mean(), EmptyMatrixError);
    CHECK_THROWS(M(0, 3).max(), EmptyMatrixError);
    CHECK(A.all_finite());

    CHECK((A.sum_rows() == Vec<T>{6, 15}));
    CHECK((A.sum_cols() == Vec<T>{5, 7, 9}));
    CHECK(allclose(A.mean_rows(), Vec<T>{2, 5}));
    CHECK(allclose(A.mean_cols(), Vec<T>{2.5, 3.5, 4.5}));
    CHECK_THROWS(M(0, 3).mean_cols(), EmptyMatrixError);

    M C = A;
    add_to_rows(C, Vec<T>{10, 20, 30});
    CHECK(allclose(C, M{{11, 22, 33}, {14, 25, 36}}));
    subtract_from_rows(C, Vec<T>{10, 20, 30});
    CHECK(allclose(C, A));
    CHECK_THROWS(add_to_rows(C, Vec<T>{1, 2}), SizeMismatchError);

    Vec<T> means = centre_columns(C);
    CHECK(allclose(means, Vec<T>{2.5, 3.5, 4.5}));
    CHECK(allclose(C.mean_cols(), Vec<T>(3), T(0), T(1e-6)));
}

void test_printing() {
    Matrixd A{{1, 2.5}, {-3, 4}};
    CHECK(to_string(A) == "[[ 1, 2.5],\n [-3,   4]]");
    std::ostringstream os;
    os << Matrixd{{0.1 + 0.2}};
    CHECK(os.str() == "[[0.3]]");
    CHECK(to_string(Matrixd()) == "[]");
}

void test_errors_messages() {
    try {
        Matrixd(2, 3).at(5, 0);
    } catch (const IndexError& e) {
        CHECK(std::string(e.what()).find("row index 5") != std::string::npos);
        CHECK(e.index() == 5 && e.size() == 2);
    }
    try {
        (void)(Matrixd(2, 3) + Matrixd(3, 2));
    } catch (const ShapeMismatchError& e) {
        CHECK(std::string(e.what()).find("2 x 3 and 3 x 2") != std::string::npos);
        CHECK(e.left_rows() == 2 && e.right_cols() == 2);
    }
    const std::size_t huge = std::size_t(1) << 40;
    CHECK_THROWS(Matrixd(huge, huge), AllocationSizeError);
}


template <typename T>
void test_vec_growth_and_slices() {
    using V = Vec<T>;

    V v;
    CHECK(v.capacity() == 0);
    for (int k = 1; k <= 9; ++k) v.push_back(T(k));
    CHECK(v.size() == 9 && v.capacity() == 16);
    CHECK(v[0] == 1 && v[8] == 9);
    v.pop_back();
    CHECK(v.size() == 8 && v.capacity() == 16);
    v.shrink_to_fit();
    CHECK(v.capacity() == 8);
    v.clear();
    CHECK(v.empty() && v.capacity() == 8);
    CHECK_THROWS(v.pop_back(), EmptyVectorError);

    V w{1, 2};
    w.resize(4, T(7));
    CHECK((w == V{1, 2, 7, 7}));
    w.resize(1);
    CHECK((w == V{1}));
    w.append(V{5, 6});
    CHECK((w == V{1, 5, 6}));
    w.append(w);
    CHECK((w == V{1, 5, 6, 1, 5, 6}));
    CHECK((concat(V{1}, V{2, 3}) == V{1, 2, 3}));

    V copy_target(10);
    const V small{4, 5};
    copy_target = small;
    CHECK(copy_target.size() == 2 && copy_target.capacity() == 10);

    const V s{10, 11, 12, 13, 14, 15};
    CHECK((s.slice(1, 4) == V{11, 12, 13}));
    CHECK((s.slice(0, 6, 2) == V{10, 12, 14}));
    CHECK((s.slice(1, 6, 2) == V{11, 13, 15}));
    CHECK(s.slice(3, 3).empty());
    CHECK_THROWS(s.slice(0, 7), InvalidArgumentError);
    CHECK_THROWS(s.slice(4, 2), InvalidArgumentError);
    CHECK_THROWS(s.slice(0, 3, 0), InvalidArgumentError);
    CHECK((s.head(2) == V{10, 11}));
    CHECK((s.tail(2) == V{14, 15}));
    CHECK_THROWS(s.head(7), InvalidArgumentError);
    CHECK((s.reversed() == V{15, 14, 13, 12, 11, 10}));
    V r{1, 2, 3};
    r.reverse();
    CHECK((r == V{3, 2, 1}));
}

template <typename T>
void test_vec_constructors_and_scalars() {
    using V = Vec<T>;

    const std::vector<int> ints{1, 2, 3};
    CHECK((V::from_range(ints) == V{1, 2, 3}));
    CHECK((V(ints.begin(), ints.end()) == V{1, 2, 3}));
    std::istringstream in("4 5 6");
    CHECK((V(std::istream_iterator<T>(in), std::istream_iterator<T>()) == V{4, 5, 6}));
    CHECK((V::from_range(std::views::iota(0, 4)) == V{0, 1, 2, 3}));
    CHECK((V{1, 2}.to_std_vector() == std::vector<T>{1, 2}));

    CHECK((V::zeros(2) == V{0, 0}));
    CHECK((V::full(3, T(2.5)) == V{2.5, 2.5, 2.5}));
    CHECK((V::arange(0, 5) == V{0, 1, 2, 3, 4}));
    CHECK((V::arange(1, 2, T(0.25)) == V{1, 1.25, 1.5, 1.75}));
    CHECK((V::arange(5, 0, -2) == V{5, 3, 1}));
    CHECK(V::arange(0, 5, -1).empty());
    CHECK_THROWS(V::arange(0, 1, 0), InvalidArgumentError);

    const V a = V::random(1000, 42);
    const V b = V::random(1000, 42);
    CHECK(a == b);
    CHECK(a.min() >= 0 && a.max() < 1);
    CHECK(!(a == V::random(1000, 43)));
    CHECK_THROWS(V::random(3, 1, T(2), T(1)), InvalidArgumentError);

    const V x{1, 2, 3};
    CHECK((x + 1 == V{2, 3, 4}));
    CHECK((1 + x == V{2, 3, 4}));
    CHECK((x - 1 == V{0, 1, 2}));
    CHECK((10 - x == V{9, 8, 7}));
    CHECK((V{1, 2} + T(0.5) == V{1.5, 2.5}));
    V y = x;
    y += 2;
    y -= 1;
    CHECK((y == V{2, 3, 4}));

    const Vec<float> as_float = Vec<double>{1.5, -2}.cast<float>();
    CHECK((as_float == Vec<float>{1.5f, -2.0f}));
    CHECK((Vec<float>{0.5f}.cast<double>() == Vec<double>{0.5}));
}

template <typename T>
void test_vec_elementwise_and_softmax() {
    using V = Vec<T>;
    const T inf = std::numeric_limits<T>::infinity();

    CHECK((abs(V{-1, 2, -3}) == V{1, 2, 3}));
    CHECK((sqrt(V{4, 9}) == V{2, 3}));
    CHECK((square(V{-2, 3}) == V{4, 9}));
    CHECK((pow(V{2, 3}, 3) == V{8, 27}));
    CHECK((clip(V{-5, 0.5, 5}, 0, 1) == V{0, 0.5, 1}));
    CHECK((sign(V{-2, 0, 3}) == V{-1, 0, 1}));
    CHECK(std::isnan(sign(V{std::numeric_limits<T>::quiet_NaN()})[0]));
    CHECK_THROWS(clip(V{1}, 2, 1), InvalidArgumentError);
    CHECK(allclose(log(exp(V{0, 1, 2})), V{0, 1, 2}));

    CHECK(close(logsumexp(V{1000, 1000}), T(1000) + std::log(T(2))));
    CHECK(logsumexp(V{}) == -inf);
    CHECK(logsumexp(V{-inf, -inf}) == -inf);
    CHECK(logsumexp(V{1, inf}) == inf);

    const V p = softmax(V{1, 2, 3});
    CHECK(close(p.sum(), T(1)));
    CHECK(close(p[2] / p[1], std::exp(T(1))));
    CHECK(allclose(softmax(V{1000, 1000}), V{0.5, 0.5}));
    CHECK((softmax(V{inf, 1, inf}) == V{0.5, 0, 0.5}));
    CHECK(softmax(V{}).empty());
    CHECK(allclose(exp(log_softmax(V{1, 2, 3})), p));

    const V s = sigmoid(V{-1000, 0, 1000});
    CHECK(s.all_finite());
    CHECK((s == V{0, 0.5, 1}));
}

template <typename T>
void test_views() {
    using V = Vec<T>;

    V v{1, 2, 3, 4, 5};
    VecView<T> mid = v.view(1, 4);
    CHECK(mid.size() == 3 && mid[0] == 2);
    mid[0] = 20;
    CHECK(v[1] == 20);
    mid.scale(2);
    CHECK((v == V{1, 40, 6, 8, 5}));
    CHECK_THROWS(v.view(2, 6), InvalidArgumentError);
    CHECK_THROWS(mid.at(3), IndexError);
    CHECK((mid.subview(1, 3).to_vec() == V{6, 8}));

    const V& cv = v;
    VecView<const T> all = cv.view();
    CHECK(all.sum() == 60);
    CHECK(close(V{3, 4}.view().norm2(), T(5)));

    Matrix<T> A{{1, 2, 3}, {4, 5, 6}};
    A.row(1).scale(10);
    CHECK((A.row(1).to_vec() == V{40, 50, 60}));
    A.row(0) += A.row(1);
    CHECK((A.row(0).to_vec() == V{41, 52, 63}));
    A.row(1).assign(V{7, 8, 9});
    CHECK(A(1, 2) == 9);
    CHECK((A.col(1) == V{52, 8}));
    CHECK(A.row(0).dot(V{1, 0, 0}) == 41);
    CHECK_THROWS(A.row(2), IndexError);
    CHECK_THROWS(A.col(3), IndexError);
    CHECK_THROWS(A.row(0).assign(V{1, 2}), SizeMismatchError);

    V w{1, 2, 3, 4};
    w.view(1, 4).axpy(1, w.view(0, 3));
    CHECK((w == V{1, 3, 5, 7}));
    w.view(0, 3).assign(w.view(1, 4));
    CHECK((w == V{3, 5, 7, 7}));
}

template <typename T>
void test_fixes_0_0_7() {
    using V = Vec<T>;
    using M = Matrix<T>;
    const T nan = std::numeric_limits<T>::quiet_NaN();

    CHECK(std::isnan((V{1, nan, -3}).min()));
    CHECK(std::isnan((V{nan, 1, -3}).max()));
    CHECK(std::isnan((V{1, 2, nan}).max()));
    CHECK((V{4, -2, 9, 0}).min() == T(-2) && (V{4, -2, 9, 0}).max() == T(9));
    V big = V::arange(0, 1000);
    big[617] = T(-5);
    big[3] = T(5000);
    CHECK(big.min() == T(-5) && big.max() == T(5000));
    CHECK(std::isnan((M{{1, 2}, {nan, 4}}).min()));
    CHECK((M{{1, 2}, {-8, 4}}).min() == T(-8));

    V g;
    for (std::size_t k = 1; k <= 100; ++k) g.resize(k, T(1));
    CHECK(g.size() == 100 && g.capacity() >= 100 && g.capacity() <= 256);
    CHECK(g.sum() == T(100));

    CHECK_THROWS(V::arange(0, std::numeric_limits<T>::max(), T(1e-30)), AllocationSizeError);
    CHECK_THROWS(V::random(3, 1, -std::numeric_limits<T>::max(), std::numeric_limits<T>::max()),
                 InvalidArgumentError);

    const std::vector<T> src{1, 2, 3, 4, 5};
    const V from(src.begin(), src.end());
    CHECK(from.size() == 5 && from.capacity() == 5 && from[4] == T(5));

    V left{1, 2, 3};
    V right{10, 20, 30};
    const T* right_buffer = right.data();
    V sum = left + std::move(right);
    CHECK((sum == V{11, 22, 33}) && sum.data() == right_buffer);
    V r1{1, 1};
    V r2{2, 2};
    CHECK(((std::move(r1) + std::move(r2)) == V{3, 3}));

    CHECK((M{{1, 2}, {3, 4}} == M{{1, 2}, {3, 4}}));
    CHECK((M{{1, 2}, {3, 4}} != M{{1, 2}, {3, 5}}));
    CHECK((M(2, 3) != M(3, 2)));
}

template <typename T>
void test_matrix_factories() {
    using V = Vec<T>;
    using M = Matrix<T>;
    CHECK((M::identity(3) == M{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}));
    CHECK(M::identity(0).empty());
    CHECK((M::zeros(2, 2) == M{{0, 0}, {0, 0}}));
    CHECK((M::ones(1, 3) == M{{1, 1, 1}}));
    CHECK((M::full(2, 1, T(7)) == M{{7}, {7}}));
    CHECK((M::diag(V{2, 3}) == M{{2, 0}, {0, 3}}));
    const M R = M::random(4, 5, 42, T(-1), T(1));
    CHECK(R.rows() == 4 && R.cols() == 5 && R.min() >= T(-1) && R.max() < T(1));
    CHECK((R.flatten() == V::random(20, 42, T(-1), T(1))));
    CHECK((M::random(4, 5, 42, T(-1), T(1)) == R));
}

template <typename T>
void test_products() {
    using V = Vec<T>;
    using M = Matrix<T>;
    const T tol = std::is_same_v<T, float> ? T(1e-4) : T(1e-12);

    const M A{{1, 2, 3}, {4, 5, 6}};
    const V x{1, 0, -1};
    CHECK((matvec(A, x) == V{-2, -2}));
    CHECK((A * x == V{-2, -2}));
    CHECK((matvec_transposed(A, V{1, 1}) == V{5, 7, 9}));
    CHECK_THROWS(matvec(A, V{1, 2}), ShapeMismatchError);
    CHECK_THROWS(matvec_transposed(A, V{1, 2, 3}), ShapeMismatchError);
    CHECK((matvec(M(2, 0), V{}) == V{0, 0}));
    CHECK((matvec_transposed(M(0, 3), V{}) == V{0, 0, 0}));

    V y{1, 1};
    gemv(T(2), A, x, T(3), y);
    CHECK((y == V{-1, -1}));
    const T nan = std::numeric_limits<T>::quiet_NaN();
    V y_nan{nan, nan};
    gemv(T(1), A, x, T(0), y_nan);
    CHECK((y_nan == V{-2, -2}));
    const M S{{2, 0}, {1, 1}};
    V xy{1, 2};
    gemv(T(1), S, xy, T(1), xy);
    CHECK((xy == V{3, 5}));
    CHECK_THROWS(gemv(T(1), A, x, T(0), xy = V{1, 2, 3}), SizeMismatchError);

    const M B{{7, 8}, {9, 10}, {11, 12}};
    CHECK((matmul(A, B) == M{{58, 64}, {139, 154}}));
    CHECK((A * B == M{{58, 64}, {139, 154}}));
    CHECK_THROWS(matmul(A, A), ShapeMismatchError);
    CHECK((matmul(M(3, 0), M(0, 2)) == M::zeros(3, 2)));
    CHECK(matmul(M(0, 4), M(4, 5)).rows() == 0);

    const M P = M::random(37, 70, 1, T(-1), T(1));
    const M Q = M::random(70, 301, 2, T(-1), T(1));
    CHECK(allclose(matmul(P, Q), matmul_naive(P, Q), tol, tol));
    const V v = V::random(70, 3);
    CHECK(allclose(matvec(P, v), matmul_naive(P, M::random(70, 1, 3)).flatten(), tol, tol));
    CHECK(allclose(matvec_transposed(P, V::random(37, 4)),
                   matvec(P.transposed(), V::random(37, 4)), tol, tol));

    CHECK((outer(V{1, 2}, V{3, 4, 5}) == M{{3, 4, 5}, {6, 8, 10}}));
    CHECK(outer(V{}, V{1, 2}).rows() == 0);

    const M G = gram(P);
    CHECK(G.rows() == 70 && G.cols() == 70);
    CHECK(allclose(G, matmul_naive(P.transposed(), P), tol, tol));
    CHECK((G == G.transposed()));
    CHECK((gram(M(0, 3)) == M::zeros(3, 3)));

    const M F{{1, 1}, {1, 0}};
    CHECK((matrix_power(F, 0) == M::identity(2)));
    CHECK((matrix_power(F, 1) == F));
    CHECK((matrix_power(F, 10) == M{{89, 55}, {55, 34}}));
    CHECK((matrix_power(F, 13) == M{{377, 233}, {233, 144}}));
    CHECK_THROWS(matrix_power(A, 2), NotSquareError);
}

template <typename T>
void test_vec_tools() {
    using V = Vec<T>;
    const T nan = std::numeric_limits<T>::quiet_NaN();

    // insert / erase
    V v{1, 2, 3};
    v.insert(0, T(0));
    v.insert(4, T(4));
    CHECK((v == V{0, 1, 2, 3, 4}));
    v.insert(2, V{9, 9});
    CHECK((v == V{0, 1, 9, 9, 2, 3, 4}));
    v.insert(1, v);  // inserting a vector into itself must not read freed memory
    CHECK(v.size() == 14 && v[1] == T(0) && v[7] == T(4) && v[8] == T(1));
    v = V{0, 1, 2, 3, 4};
    v.erase(0);
    CHECK((v == V{1, 2, 3, 4}));
    v.erase(1, 3);
    CHECK((v == V{1, 4}));
    CHECK_THROWS(v.erase(2), IndexError);
    CHECK_THROWS(v.insert(3, T(1)), IndexError);
    CHECK_THROWS(v.erase(1, 5), InvalidArgumentError);

    // element-wise in place
    V a{2, 4, 6};
    a *= V{1, 2, 3};
    CHECK((a == V{2, 8, 18}));
    a /= V{2, 8, 9};
    CHECK((a == V{1, 1, 2}));
    CHECK_THROWS(a *= V{1}, SizeMismatchError);

    // ordering
    V s{3, nan, -1, 2, -1};
    CHECK((sorted(V{3, -1, 2}) == V{-1, 2, 3}));
    CHECK((sorted(V{3, -1, 2}, true) == V{3, 2, -1}));
    const V ss = sorted(s);
    CHECK(ss[0] == T(-1) && ss[3] == T(3) && std::isnan(ss[4]));
    CHECK((argsort(V{3, 1, 2}) == std::vector<std::size_t>{1, 2, 0}));
    CHECK((argsort(V{1, 1, 0}) == std::vector<std::size_t>{2, 0, 1}));  // stable
    CHECK((cumsum(V{1, 2, 3}) == V{1, 3, 6}));
    CHECK((cumprod(V{1, 2, 3}) == V{1, 2, 6}));
    CHECK((diff(V{1, 4, 9}) == V{3, 5}));
    CHECK(diff(V{1}).empty());
    CHECK((unique(V{3, 1, 3, 2, 1}) == V{1, 2, 3}));
    CHECK(unique(V{nan, 1, nan}).size() == 2);
    CHECK(close(median(V{5, 1, 3}), T(3)));
    CHECK(close(median(V{4, 1, 3, 2}), T(2.5)));
    CHECK(close(percentile(V{1, 2, 3, 4, 5}, 25), T(2)));
    CHECK(close(percentile(V{10, 20}, 30), T(13)));
    CHECK_THROWS(median(V()), EmptyVectorError);
    CHECK_THROWS(percentile(V{1}, 101), InvalidArgumentError);

    // comparing and picking
    const V x{1, 5, 3};
    const Mask big = greater(x, T(2));
    CHECK((big == Mask{false, true, true}));
    CHECK(big.count() == 2 && big.any() && !big.all());
    CHECK((less(x, V{2, 2, 2}) == Mask{true, false, false}));
    CHECK(((big & less(x, T(4))) == Mask{false, false, true}));
    CHECK(((~big) == Mask{true, false, false}));
    CHECK((select(x, big) == V{5, 3}));
    CHECK((where(big, x, T(0)) == V{0, 5, 3}));
    CHECK((where(big, T(9), x) == V{1, 9, 9}));
    CHECK((where(big, x, V{7, 7, 7}) == V{7, 5, 3}));
    V y = x;
    assign_where(y, big, T(-1));
    CHECK((y == V{1, -1, -1}));
    assign_where(y, big, V{8, 9});
    CHECK((y == V{1, 8, 9}));
    CHECK_THROWS(assign_where(y, big, V{1}), SizeMismatchError);
    CHECK_THROWS(select(x, Mask{true}), SizeMismatchError);
    CHECK((take(x, {2, 0, 0}) == V{3, 1, 1}));
    CHECK_THROWS(take(x, {3}), IndexError);
    y = x;
    put(y, {0, 2}, T(0));
    CHECK((y == V{0, 5, 0}));
    put(y, {0, 2}, V{4, 6});
    CHECK((y == V{4, 5, 6}));
    CHECK(find(x, T(3)) == 2 && find(x, T(4)) == npos);
    CHECK(contains(x, T(5)) && !contains(x, T(6)));
    CHECK(count(V{1, 2, 1}, T(1)) == 2);
    CHECK((isnan(V{1, nan}) == Mask{false, true}));
    CHECK((isfinite(V{1, nan}) == Mask{true, false}));

    // element by element
    CHECK((divide(V{6, 9}, V{3, 3}) == V{2, 3}));
    CHECK((maximum(V{1, 5}, V{3, 2}) == V{3, 5}));
    CHECK((minimum(V{1, 5}, T(2)) == V{1, 2}));
    CHECK((floor_divide(V{7, -7}, T(2)) == V{3, -4}));
    CHECK((mod(V{7, -7}, T(3)) == V{1, 2}));
    CHECK((mod(V{7}, T(-3)) == V{-2}));
    CHECK(((T(12) / V{3, 4}) == V{4, 3}));
    CHECK((relu(V{-1, 0, 2}) == V{0, 0, 2}));
    CHECK((floor(V{1.5, -1.5}) == V{1, -2}));
    CHECK((ceil(V{1.5, -1.5}) == V{2, -1}));
    CHECK((round(V{2.5, -2.5}) == V{3, -3}));
    CHECK(close(round(V{3.14159}, 2)[0], T(3.14)));
    CHECK(close(sin(V{0})[0], T(0)) && close(cos(V{0})[0], T(1)));
    CHECK(close(tanh(V{0})[0], T(0)) && close(tan(V{0})[0], T(0)));

    // ranges algorithms work on Vec, because begin() and end() are plain pointers
    V r{3, 1, 2};
    std::ranges::sort(r);
    CHECK((r == V{1, 2, 3}));
}

template <typename T>
void test_matrix_tools() {
    using M = Matrix<T>;
    using V = Vec<T>;
    const T nan = std::numeric_limits<T>::quiet_NaN();

    M A{{1, 2, 3}, {4, 5, 6}};
    CHECK((A.block(0, 1, 2, 2) == M{{2, 3}, {5, 6}}));
    CHECK(A.block(1, 3, 1, 0).size() == 0);
    CHECK_THROWS(A.block(1, 1, 2, 1), InvalidArgumentError);
    M B = A;
    B.set_block(0, 1, M{{0, 0}});
    CHECK((B == M{{1, 0, 0}, {4, 5, 6}}));
    B.set_row(1, V{7, 8, 9});
    B.set_col(0, V{-1, -2});
    CHECK((B == M{{-1, 0, 0}, {-2, 8, 9}}));
    CHECK_THROWS(B.set_row(0, V{1}), WrongSizeError);
    CHECK_THROWS(B.set_col(3, V{1, 2}), IndexError);

    M C = A;
    C.insert_row(1, V{0, 0, 0});
    CHECK((C == M{{1, 2, 3}, {0, 0, 0}, {4, 5, 6}}));
    C.erase_row(1);
    CHECK((C == A));
    C.insert_col(0, V{9, 9});
    CHECK((C == M{{9, 1, 2, 3}, {9, 4, 5, 6}}));
    C.erase_col(0);
    CHECK((C == A));
    C.append_row(V{7, 8, 9});
    C.append_col(V{0, 0, 0});
    CHECK((C == M{{1, 2, 3, 0}, {4, 5, 6, 0}, {7, 8, 9, 0}}));
    M empty;
    empty.append_row(V{1, 2});
    CHECK((empty == M{{1, 2}}));
    CHECK_THROWS(C.erase_row(3), IndexError);
    CHECK_THROWS(C.insert_row(0, V{1}), WrongSizeError);

    const M S{{3, 1, 2}, {0, 9, -4}};
    CHECK((S.min_rows() == V{1, -4}));
    CHECK((S.max_rows() == V{3, 9}));
    CHECK((S.min_cols() == V{0, 1, -4}));
    CHECK((S.max_cols() == V{3, 9, 2}));
    CHECK((S.argmin_rows() == std::vector<std::size_t>{1, 2}));
    CHECK((S.argmax_cols() == std::vector<std::size_t>{0, 1, 0}));
    CHECK((S.argmax() == std::pair<std::size_t, std::size_t>{1, 1}));
    CHECK((S.argmin() == std::pair<std::size_t, std::size_t>{1, 2}));
    CHECK(allclose(M{{1, 3}, {2, 4}}.var_rows(false), V{1, 1}));
    CHECK(allclose(M{{1, 3}, {3, 7}}.var_cols(true), V{2, 8}));
    CHECK(allclose(M{{1, 3}, {3, 7}}.std_cols(false), V{1, 2}));
    CHECK_THROWS(M(1, 3).var_cols(true), WrongSizeError);
    CHECK_THROWS(M(0, 3).argmax(), EmptyMatrixError);

    CHECK((hstack(std::vector<M>{M{{1}, {2}}, M{{3, 4}, {5, 6}}}) == M{{1, 3, 4}, {2, 5, 6}}));
    CHECK((vstack(std::vector<M>{M{{1, 2}}, M{{3, 4}}}) == M{{1, 2}, {3, 4}}));
    CHECK_THROWS(hstack(std::vector<M>{M(1, 1), M(2, 1)}), ShapeMismatchError);
    CHECK_THROWS(vstack(std::vector<M>{M(1, 1), M(1, 2)}), ShapeMismatchError);
    const auto [left, right] = hsplit(A, 1);
    CHECK((left == M{{1}, {4}}) && (right == M{{2, 3}, {5, 6}}));
    const auto [top, bottom] = vsplit(A, 2);
    CHECK((top == A) && bottom.rows() == 0 && bottom.cols() == 3);

    CHECK((abs(M{{-1, 2}}) == M{{1, 2}}));
    CHECK((relu(M{{-1, 2}}) == M{{0, 2}}));
    CHECK((clip(M{{-5, 5}}, -1, 1) == M{{-1, 1}}));
    CHECK((sign(M{{-5, 0, 5}}) == M{{-1, 0, 1}}));
    CHECK((square(M{{3}}) == M{{9}}) && (sqrt(M{{9}}) == M{{3}}));
    CHECK((round(M{{1.26}}, 1) == M{{T(1.3)}}) || close(round(M{{1.26}}, 1)(0, 0), T(1.3)));
    CHECK((divide(M{{6, 8}}, M{{2, 4}}) == M{{3, 2}}));
    CHECK((maximum(M{{1, 5}}, M{{3, 2}}) == M{{3, 5}}));
    CHECK((minimum(M{{1, 5}}, M{{3, 2}}) == M{{1, 2}}));
    CHECK(((A + T(1)) == M{{2, 3, 4}, {5, 6, 7}}));
    CHECK(((T(1) - A) == M{{0, -1, -2}, {-3, -4, -5}}));
    CHECK(((T(12) / M{{3, 4}}) == M{{4, 3}}));
    M D = A;
    D += T(1);
    D -= T(2);
    CHECK((D == A - T(1)));

    const M P = softmax_rows(M{{0, 0}, {1000, 1000}});
    CHECK(allclose(P, M{{0.5, 0.5}, {0.5, 0.5}}));
    CHECK(allclose(exp(log_softmax_rows(M{{1, 2, 3}})), softmax_rows(M{{1, 2, 3}})));
    M N{{3, 4}, {0, 0}};
    normalise_rows(N);
    CHECK(allclose(N, M{{0.6, 0.8}, {0, 0}}));
    M K{{3, 0}, {4, 0}};
    normalise_cols(K);
    CHECK(allclose(K, M{{0.6, 0}, {0.8, 0}}));

    const M Q{{1, -2}, {-3, 4}};
    CHECK(close(norm_fro(Q), std::sqrt(T(30))));
    CHECK(close(norm1(Q), T(6)));
    CHECK(close(norm_inf(Q), T(7)));
    CHECK(allclose(row_norms(M{{3, 4}}), V{5}));
    CHECK(allclose(col_norms(M{{3}, {4}}), V{5}));

    const Mask m = greater(A, T(3));
    CHECK(m.ndim() == 2 && m.rows() == 2 && m.cols() == 3 && m.count() == 3);
    CHECK((select(A, m) == V{4, 5, 6}));
    CHECK((where(m, A, T(0)) == M{{0, 0, 0}, {4, 5, 6}}));
    CHECK((where(m, A, -A) == M{{-1, -2, -3}, {4, 5, 6}}));
    M E = A;
    assign_where(E, less_equal(E, T(2)), T(0));
    CHECK((E == M{{0, 0, 3}, {4, 5, 6}}));
    CHECK(equal(A, A).all() && !not_equal(A, A).any());
    CHECK(isnan(M{{1, nan}}).count() == 1 && isfinite(M{{1, nan}}).count() == 1);
    CHECK_THROWS(select(A, Mask(6)), ShapeMismatchError);
    CHECK_THROWS(less(A, M(1, 1)), ShapeMismatchError);
    CHECK_THROWS((m & Mask(2, 2, true)), ShapeMismatchError);

    // the Matrix iterators are plain pointers too
    M R{{3, 1}, {2, 0}};
    std::ranges::sort(R);
    CHECK((R == M{{0, 1}, {2, 3}}));
}

template <typename T>
void test_io() {
    const Vec<T> v{1.5, -2.25, T(1) / T(3)};
    const Matrix<T> A{{1, 2, 3}, {T(0.1), -5, 1e-7}};
    save_csv(v, "yatrices_test_v.csv");
    save_csv(A, "yatrices_test_A.csv");
    CHECK((load_vec_csv<T>("yatrices_test_v.csv") == v));
    CHECK((load_matrix_csv<T>("yatrices_test_A.csv") == A));
    CHECK_THROWS(load_vec_csv<T>("no_such_file_here.csv"), FileError);
    std::remove("yatrices_test_v.csv");
    std::remove("yatrices_test_A.csv");
}

void test_engine_extras() {
    CHECK(version() == std::to_string(version_major) + "." + std::to_string(version_minor) + "." +
                           std::to_string(version_patch));
    CHECK(YATRICES_VERSION == version_major * 10000 + version_minor * 100 + version_patch);
#ifdef YATRICES_DEBUG
    Vec<double> v{1, 2};
    CHECK_THROWS(v[2], IndexError);
    Matrix<double> A(2, 2);
    CHECK_THROWS(A(0, 2), IndexError);
    CHECK_THROWS(A.swap_rows(0, 5), IndexError);
#endif
    // Big enough to be split into parts when the THREADS method is selected,
    // and run many times to exercise the pool.
    const Vec<double> big = Vec<double>::ones(1 << 20);
    bool all_good = true;
    for (int k = 0; k < 50; ++k) all_good = all_good && big.sum() == double(1 << 20);
    CHECK(all_good);
}

}

int main() {
    test_vec_new_features<double>();
    test_vec_new_features<float>();
    test_matrix_construction<double>();
    test_matrix_construction<float>();
    test_matrix_arithmetic<double>();
    test_matrix_arithmetic<float>();
    test_matrix_transpose_and_diagonals<double>();
    test_matrix_transpose_and_diagonals<float>();
    test_matrix_rows_and_reductions<double>();
    test_matrix_rows_and_reductions<float>();
    test_vec_growth_and_slices<double>();
    test_vec_growth_and_slices<float>();
    test_vec_constructors_and_scalars<double>();
    test_vec_constructors_and_scalars<float>();
    test_vec_elementwise_and_softmax<double>();
    test_vec_elementwise_and_softmax<float>();
    test_views<double>();
    test_views<float>();
    test_fixes_0_0_7<double>();
    test_fixes_0_0_7<float>();
    test_matrix_factories<double>();
    test_matrix_factories<float>();
    test_products<double>();
    test_products<float>();
    test_printing();
    test_errors_messages();
    test_vec_tools<double>();
    test_vec_tools<float>();
    test_matrix_tools<double>();
    test_matrix_tools<float>();
    test_io<double>();
    test_io<float>();
    test_engine_extras();

    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
