#ifndef YATRICES_CAPI_H
#define YATRICES_CAPI_H


#include <stddef.h>

#if defined(_WIN32)
#  if defined(YATRICES_C_BUILDING)
#    define YT_API __declspec(dllexport)
#  else
#    define YT_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define YT_API __attribute__((visibility("default")))
#else
#  define YT_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct yt_vec yt_vec;
typedef struct yt_mat yt_mat;

typedef enum yt_status {
    YT_OK = 0,
    YT_ERR_NULL_ARGUMENT = 1,
    YT_ERR_INDEX = 2,
    YT_ERR_SIZE_MISMATCH = 3,
    YT_ERR_EMPTY = 4,
    YT_ERR_WRONG_SIZE = 5,
    YT_ERR_ZERO_VECTOR = 6,
    YT_ERR_SHAPE_MISMATCH = 7,
    YT_ERR_NOT_SQUARE = 8,
    YT_ERR_OUT_OF_MEMORY = 9,
    YT_ERR_UNKNOWN = 10
} yt_status;


YT_API const char* yt_version(void);
YT_API const char* yt_speed_method(void);
YT_API const char* yt_status_name(yt_status s);
YT_API const char* yt_last_error(void);


YT_API yt_status yt_vec_new(size_t n, yt_vec** out);
YT_API yt_status yt_vec_full(size_t n, double value, yt_vec** out);
YT_API yt_status yt_vec_from(const double* xs, size_t n, yt_vec** out);
YT_API yt_status yt_vec_linspace(double a, double b, size_t n, yt_vec** out);
YT_API yt_status yt_vec_copy(const yt_vec* v, yt_vec** out);
YT_API void      yt_vec_free(yt_vec* v);


YT_API size_t    yt_vec_size(const yt_vec* v);
YT_API double*   yt_vec_data(yt_vec* v);
YT_API yt_status yt_vec_get(const yt_vec* v, size_t i, double* out);
YT_API yt_status yt_vec_set(yt_vec* v, size_t i, double value);
YT_API yt_status yt_vec_to_array(const yt_vec* v, double* dst, size_t capacity);


YT_API yt_status yt_vec_fill(yt_vec* v, double value);
YT_API yt_status yt_vec_scale(yt_vec* v, double alpha);
YT_API yt_status yt_vec_axpy(yt_vec* y, double alpha, const yt_vec* x);
YT_API yt_status yt_vec_add_inplace(yt_vec* a, const yt_vec* b);
YT_API yt_status yt_vec_sub_inplace(yt_vec* a, const yt_vec* b);
YT_API yt_status yt_vec_normalise(yt_vec* v);


YT_API yt_status yt_vec_add(const yt_vec* a, const yt_vec* b, yt_vec** out);
YT_API yt_status yt_vec_sub(const yt_vec* a, const yt_vec* b, yt_vec** out);
YT_API yt_status yt_vec_neg(const yt_vec* a, yt_vec** out);
YT_API yt_status yt_vec_mul_scalar(const yt_vec* a, double alpha, yt_vec** out);
YT_API yt_status yt_vec_div_scalar(const yt_vec* a, double alpha, yt_vec** out);
YT_API yt_status yt_vec_hadamard(const yt_vec* a, const yt_vec* b, yt_vec** out);
YT_API yt_status yt_vec_cross(const yt_vec* a, const yt_vec* b, yt_vec** out);
YT_API yt_status yt_vec_project(const yt_vec* v, const yt_vec* onto, yt_vec** out);
YT_API yt_status yt_vec_lincomb(double alpha, const yt_vec* u, double beta, const yt_vec* v,
                                yt_vec** out);
YT_API yt_status yt_vec_lerp(const yt_vec* u, const yt_vec* v, double t, yt_vec** out);


YT_API yt_status yt_vec_dot(const yt_vec* a, const yt_vec* b, double* out);
YT_API yt_status yt_vec_norm1(const yt_vec* v, double* out);
YT_API yt_status yt_vec_norm2(const yt_vec* v, double* out);
YT_API yt_status yt_vec_norm_inf(const yt_vec* v, double* out);
YT_API yt_status yt_vec_sum(const yt_vec* v, double* out);
YT_API yt_status yt_vec_prod(const yt_vec* v, double* out);
YT_API yt_status yt_vec_mean(const yt_vec* v, double* out);
YT_API yt_status yt_vec_min(const yt_vec* v, double* out);
YT_API yt_status yt_vec_max(const yt_vec* v, double* out);
YT_API yt_status yt_vec_argmin(const yt_vec* v, size_t* out);
YT_API yt_status yt_vec_argmax(const yt_vec* v, size_t* out);
YT_API yt_status yt_vec_variance(const yt_vec* v, int sample, double* out);
YT_API yt_status yt_vec_stddev(const yt_vec* v, int sample, double* out);
YT_API yt_status yt_vec_count_nonzero(const yt_vec* v, double tol, size_t* out);
YT_API yt_status yt_vec_angle(const yt_vec* a, const yt_vec* b, double* out);
YT_API yt_status yt_vec_cosine_similarity(const yt_vec* a, const yt_vec* b, double* out);
YT_API yt_status yt_vec_distance(const yt_vec* a, const yt_vec* b, double* out);
YT_API yt_status yt_vec_distance1(const yt_vec* a, const yt_vec* b, double* out);
YT_API yt_status yt_vec_distance_inf(const yt_vec* a, const yt_vec* b, double* out);


YT_API int yt_vec_equal(const yt_vec* a, const yt_vec* b);
YT_API int yt_vec_allclose(const yt_vec* a, const yt_vec* b, double rtol, double atol);
YT_API int yt_vec_all_finite(const yt_vec* v);
YT_API int yt_vec_has_nan(const yt_vec* v);

YT_API size_t yt_vec_to_string(const yt_vec* v, char* buf, size_t capacity);


YT_API yt_status yt_mat_new(size_t rows, size_t cols, yt_mat** out);
YT_API yt_status yt_mat_full(size_t rows, size_t cols, double value, yt_mat** out);
YT_API yt_status yt_mat_from(const double* data, size_t rows, size_t cols, yt_mat** out);
YT_API yt_status yt_mat_copy(const yt_mat* A, yt_mat** out);
YT_API void      yt_mat_free(yt_mat* A);


YT_API size_t    yt_mat_rows(const yt_mat* A);
YT_API size_t    yt_mat_cols(const yt_mat* A);
YT_API double*   yt_mat_data(yt_mat* A);
YT_API yt_status yt_mat_get(const yt_mat* A, size_t i, size_t j, double* out);
YT_API yt_status yt_mat_set(yt_mat* A, size_t i, size_t j, double value);
YT_API yt_status yt_mat_to_array(const yt_mat* A, double* dst, size_t capacity);
YT_API yt_status yt_mat_reshape(yt_mat* A, size_t rows, size_t cols);
YT_API yt_status yt_mat_flatten(const yt_mat* A, yt_vec** out);


YT_API yt_status yt_mat_fill(yt_mat* A, double value);
YT_API yt_status yt_mat_scale(yt_mat* A, double alpha);
YT_API yt_status yt_mat_add_inplace(yt_mat* A, const yt_mat* B);
YT_API yt_status yt_mat_sub_inplace(yt_mat* A, const yt_mat* B);
YT_API yt_status yt_mat_transpose_in_place(yt_mat* A);
YT_API yt_status yt_mat_set_diagonal(yt_mat* A, const yt_vec* d, ptrdiff_t k);
YT_API yt_status yt_mat_swap_rows(yt_mat* A, size_t i, size_t j);
YT_API yt_status yt_mat_scale_row(yt_mat* A, size_t i, double alpha);
YT_API yt_status yt_mat_add_row_multiple(yt_mat* A, size_t target, size_t source, double alpha);
YT_API yt_status yt_mat_add_to_rows(yt_mat* A, const yt_vec* v);
YT_API yt_status yt_mat_subtract_from_rows(yt_mat* A, const yt_vec* v);
YT_API yt_status yt_mat_centre_columns(yt_mat* A, yt_vec** out_means);


YT_API yt_status yt_mat_add(const yt_mat* A, const yt_mat* B, yt_mat** out);
YT_API yt_status yt_mat_sub(const yt_mat* A, const yt_mat* B, yt_mat** out);
YT_API yt_status yt_mat_neg(const yt_mat* A, yt_mat** out);
YT_API yt_status yt_mat_mul_scalar(const yt_mat* A, double alpha, yt_mat** out);
YT_API yt_status yt_mat_div_scalar(const yt_mat* A, double alpha, yt_mat** out);
YT_API yt_status yt_mat_hadamard(const yt_mat* A, const yt_mat* B, yt_mat** out);
YT_API yt_status yt_mat_transposed(const yt_mat* A, yt_mat** out);
YT_API yt_status yt_mat_diagonal(const yt_mat* A, ptrdiff_t k, yt_vec** out);
YT_API yt_status yt_mat_sum_rows(const yt_mat* A, yt_vec** out);
YT_API yt_status yt_mat_sum_cols(const yt_mat* A, yt_vec** out);
YT_API yt_status yt_mat_mean_rows(const yt_mat* A, yt_vec** out);
YT_API yt_status yt_mat_mean_cols(const yt_mat* A, yt_vec** out);


YT_API yt_status yt_mat_trace(const yt_mat* A, double* out);
YT_API yt_status yt_mat_sum(const yt_mat* A, double* out);
YT_API yt_status yt_mat_mean(const yt_mat* A, double* out);
YT_API yt_status yt_mat_min(const yt_mat* A, double* out);
YT_API yt_status yt_mat_max(const yt_mat* A, double* out);
YT_API yt_status yt_mat_max_abs(const yt_mat* A, double* out);
YT_API int       yt_mat_all_finite(const yt_mat* A);
YT_API int       yt_mat_allclose(const yt_mat* A, const yt_mat* B, double rtol, double atol);
YT_API size_t    yt_mat_to_string(const yt_mat* A, char* buf, size_t capacity);

#ifdef __cplusplus
}
#endif

#endif //HAt