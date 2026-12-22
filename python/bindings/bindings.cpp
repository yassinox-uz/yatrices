#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>



#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>



#include "yatrices/errors.hpp"
#include "yatrices/matrix.hpp"
#include "yatrices/products.hpp"
#include "yatrices/vector.hpp"
#include "yatrices/yatrices.hpp"

namespace py = pybind11;
using yatrices::Matrix;
using yatrices::Vec;
using yatrices::VecView;

namespace {

PyObject* E_base = nullptr;
PyObject* E_index = nullptr;
PyObject* E_mismatch = nullptr;
PyObject* E_empty = nullptr;
PyObject* E_wrong_size = nullptr;
PyObject* E_zero = nullptr;
PyObject* E_shape = nullptr;
PyObject* E_not_square = nullptr;
PyObject* E_ragged = nullptr;
PyObject* E_empty_matrix = nullptr;
PyObject* E_alloc = nullptr;
PyObject* E_memory = nullptr;
PyObject* E_invalid = nullptr;
PyObject* E_file = nullptr;

PyObject* make_error(py::module_& m, const char* name, const char* doc, PyObject* builtin) {
    const std::string qualified = std::string("yatricespy.") + name;
    py::object bases = builtin ? py::object(py::make_tuple(py::handle(E_base), py::handle(builtin)))
                               : py::reinterpret_borrow<py::object>(PyExc_Exception);
    PyObject* cls = PyErr_NewExceptionWithDoc(qualified.c_str(), doc, bases.ptr(), nullptr);
    if (cls == nullptr) throw py::error_already_set();
    m.add_object(name, py::handle(cls));
    return cls;
}

void bind_errors(py::module_& m) {
    E_base = make_error(m, "YatricesError", "Base class of every Yatrices error.", nullptr);
    E_index = make_error(m, "IndexError", "An index past the end of a vector.", PyExc_IndexError);
    E_mismatch = make_error(m, "SizeMismatchError",
                            "Two vectors that must have the same size do not.", PyExc_ValueError);
    E_empty = make_error(m, "EmptyVectorError",
                         "An operation with no meaning on an empty vector (mean, min, max).",
                         PyExc_ValueError);
    E_wrong_size = make_error(m, "WrongSizeError",
                              "A vector of the wrong size for the operation (cross needs size 3).",
                              PyExc_ValueError);
    E_zero = make_error(m, "ZeroVectorError",
                        "A vector of zeros where a direction is needed (angle, project).",
                        PyExc_ValueError);
    E_shape = make_error(m, "ShapeMismatchError",
                         "Two matrices whose shapes do not fit the operation.", PyExc_ValueError);
    E_not_square = make_error(m, "NotSquareError",
                              "A matrix that must be square (trace, transpose_in_place) is not.",
                              PyExc_ValueError);
    E_ragged = make_error(m, "RaggedRowsError",
                          "Rows of different lengths given to build a matrix.", PyExc_ValueError);
    E_empty_matrix = make_error(m, "EmptyMatrixError",
                                "An operation with no meaning on an empty matrix (mean, min, max).",
                                PyExc_ValueError);
    E_alloc = make_error(m, "AllocationSizeError",
                         "A size so large that its byte count does not fit in memory addresses.",
                         PyExc_ValueError);
    E_memory = make_error(m, "OutOfMemoryError", "The computer ran out of memory.",
                          PyExc_MemoryError);
    E_invalid = make_error(m, "InvalidArgumentError",
                           "An argument with a value the operation cannot use (a step of 0, "
                           "bounds in the wrong order, a slice end past the end).",
                           PyExc_ValueError);

    E_file = make_error(m, "FileError", "A file that cannot be opened, read or written, or holds "
                        "something that is not a number.", PyExc_OSError);

    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const yatrices::IndexError& e) {
            PyErr_SetString(E_index, e.what());
        } catch (const yatrices::SizeMismatchError& e) {
            PyErr_SetString(E_mismatch, e.what());
        } catch (const yatrices::EmptyVectorError& e) {
            PyErr_SetString(E_empty, e.what());
        } catch (const yatrices::WrongSizeError& e) {
            PyErr_SetString(E_wrong_size, e.what());
        } catch (const yatrices::ZeroVectorError& e) {
            PyErr_SetString(E_zero, e.what());
        } catch (const yatrices::ShapeMismatchError& e) {
            PyErr_SetString(E_shape, e.what());
        } catch (const yatrices::NotSquareError& e) {
            PyErr_SetString(E_not_square, e.what());
        } catch (const yatrices::RaggedRowsError& e) {
            PyErr_SetString(E_ragged, e.what());
        } catch (const yatrices::EmptyMatrixError& e) {
            PyErr_SetString(E_empty_matrix, e.what());
        } catch (const yatrices::AllocationSizeError& e) {
            PyErr_SetString(E_alloc, e.what());
        } catch (const yatrices::OutOfMemoryError& e) {
            PyErr_SetString(E_memory, e.what());
        } catch (const yatrices::InvalidArgumentError& e) {
            PyErr_SetString(E_invalid, e.what());
        } catch (const yatrices::FileError& e) {
            PyErr_SetString(E_file, e.what());
        }
    });
}

std::size_t python_index(py::ssize_t i, std::size_t size) {
    const py::ssize_t n = static_cast<py::ssize_t>(size);
    const py::ssize_t j = i < 0 ? i + n : i;
    if (j < 0 || j >= n) {
        std::string msg = "yatrices: Vec[]: index " + std::to_string(i) + " is out of range";
        if (n == 0) {
            msg += ", because the vector is empty, so no index is valid.";
        } else {
            msg += " for a vector of size " + std::to_string(n) + ". Valid indices are " +
                   std::to_string(-n) + " to " + std::to_string(n - 1) + ".";
        }
        PyErr_SetString(E_index, msg.c_str());
        throw py::error_already_set();
    }
    return static_cast<std::size_t>(j);
}

struct PySlice {
    std::size_t start = 0;
    std::size_t length = 0;
    py::ssize_t step = 1;
};

PySlice resolve_slice(const py::slice& s, std::size_t size) {
    py::ssize_t start = 0, stop = 0, step = 0, length = 0;
    if (!s.compute(static_cast<py::ssize_t>(size), &start, &stop, &step, &length)) {
        throw py::error_already_set();
    }
    return {static_cast<std::size_t>(start), static_cast<std::size_t>(length), step};
}

std::size_t slice_position(const PySlice& s, std::size_t k) {
    return static_cast<std::size_t>(static_cast<py::ssize_t>(s.start) +
                                    static_cast<py::ssize_t>(k) * s.step);
}

template <typename T>
Vec<T> get_slice(const Vec<T>& v, const py::slice& slice) {
    const PySlice s = resolve_slice(slice, v.size());
    if (s.length == 0) return Vec<T>();
    if (s.step > 0) {
        const std::size_t step = static_cast<std::size_t>(s.step);
        return v.slice(s.start, s.start + (s.length - 1) * step + 1, step);
    }
    Vec<T> out(s.length, yatrices::uninitialised);
    for (std::size_t k = 0; k < s.length; ++k) out[k] = v[slice_position(s, k)];
    return out;
}

template <typename T>
void set_slice(Vec<T>& v, const py::slice& slice, const T* values, std::size_t count,
               bool broadcast) {
    const PySlice s = resolve_slice(slice, v.size());
    if (!broadcast && count != s.length) {
        throw yatrices::SizeMismatchError("Vec[slice] = values", s.length, count);
    }
    std::vector<T> copy(values, values + (broadcast ? 1 : count));
    for (std::size_t k = 0; k < s.length; ++k) {
        v[slice_position(s, k)] = broadcast ? copy[0] : copy[k];
    }
}

py::object to_dtype(py::handle dtype) {
    std::string name;
    if (py::isinstance<py::str>(dtype)) {
        name = dtype.cast<std::string>();
    } else if (dtype.is(py::reinterpret_borrow<py::object>(reinterpret_cast<PyObject*>(&PyFloat_Type)))) {
        name = "float64";
    } else if (py::hasattr(dtype, "__name__")) {
        name = dtype.attr("__name__").cast<std::string>();
    } else if (py::hasattr(dtype, "name")) {
        name = dtype.attr("name").cast<std::string>();
    }
    if (name == "float64" || name == "f8" || name == "double") return py::str("float64");
    if (name == "float32" || name == "f4" || name == "single") return py::str("float32");
    PyErr_SetString(E_invalid, ("yatrices: astype: unknown dtype '" + py::str(dtype).cast<std::string>() +
                                "'. Use \"float32\" or \"float64\".").c_str());
    throw py::error_already_set();
}

template <typename E>
py::buffer_info view_buffer(E* data, std::size_t n, bool readonly) {
    using T = std::remove_const_t<E>;
    return py::buffer_info(const_cast<T*>(data), sizeof(T), py::format_descriptor<T>::format(), 1,
                           {static_cast<py::ssize_t>(n)},
                           {static_cast<py::ssize_t>(sizeof(T))}, readonly);
}

template <typename T>
void bind_view(py::module_& m, const char* name) {
    using V = Vec<T>;
    using W = VecView<T>;
    const std::string cls_name = name;

    py::class_<W>(m, name, py::buffer_protocol(),
                  "A window onto numbers that live in a Vec or a Matrix row.\n\n"
                  "It owns nothing: writing through it changes the original, and it keeps\n"
                  "the original alive. Make an independent copy with to_vec().")
        .def_buffer([](W& w) { return view_buffer(w.data(), w.size(), false); })
        .def("size", &W::size, "Number of elements in the window.")
        .def("empty", &W::empty, "True when the window has no elements.")
        .def("__len__", &W::size)
        .def("__getitem__",
             [](const W& w, py::ssize_t i) { return w[python_index(i, w.size())]; })
        .def("__setitem__",
             [](const W& w, py::ssize_t i, T value) { w[python_index(i, w.size())] = value; })
        .def("__iter__", [](const W& w) { return py::make_iterator(w.begin(), w.end()); },
             py::keep_alive<0, 1>())
        .def("tolist", [](const W& w) { return std::vector<T>(w.begin(), w.end()); },
             "A plain Python list with the same values.")
        .def("to_vec", &W::to_vec, "An independent copy, as a Vec.")
        .def("__repr__", [cls_name](const W& w) {
            return cls_name + "(" + yatrices::to_string(w.to_vec()) + ")";
        })
        .def("sum", &W::sum, "Sum of the elements in the window.")
        .def("norm2", &W::norm2, "Euclidean length of the window.")
        .def("dot", [](const W& a, const W& b) { return a.dot(b); }, py::arg("other"))
        .def("dot", [](const W& a, const V& b) { return a.dot(b); }, py::arg("other"),
             "Dot product with another view or a vector of the same size.")
        .def("fill", &W::fill, py::arg("value"), "Set every element of the window to value.")
        .def("scale", &W::scale, py::arg("alpha"), "Multiply every element of the window by alpha.")
        .def("assign", [](const W& w, const W& src) { w.assign(src); }, py::arg("source"))
        .def("assign", [](const W& w, const V& src) { w.assign(src); }, py::arg("source"),
             "Copy the values of source into the window (sizes must match).")
        .def("axpy", [](const W& w, T alpha, const W& x) { w.axpy(alpha, x); },
             py::arg("alpha"), py::arg("x"))
        .def("axpy", [](const W& w, T alpha, const V& x) { w.axpy(alpha, x); },
             py::arg("alpha"), py::arg("x"), "window += alpha * x.")
        .def("__iadd__", [](const W& w, const W& x) { w += x; return w; })
        .def("__iadd__", [](const W& w, const V& x) { w += x; return w; })
        .def("__isub__", [](const W& w, const W& x) { w -= x; return w; })
        .def("__isub__", [](const W& w, const V& x) { w -= x; return w; });
}

template <typename T>
void bind_vec_extras(py::module_& m, py::class_<Vec<T>>& cls);

template <typename T>
void bind_vec(py::module_& m, const char* name, const char* dtype, const char* view_name) {
    using V = Vec<T>;
    const std::string cls_name = name;

    bind_view<T>(m, view_name);

    py::class_<V> cls(m, name, py::buffer_protocol(),
                  "Vector stored in the C++ engine.\n\n"
                  "Build one from a list (Vec([1, 2, 3])), a size (Vec(3) gives zeros),\n"
                  "or a size and a value (Vec(3, 7.0)).");
    cls.def_buffer([](V& v) { return view_buffer(v.data(), v.size(), false); })
        .def(py::init<std::size_t>(), py::arg("n"), "n zeros.")
        .def(py::init<std::size_t, T>(), py::arg("n"), py::arg("value"), "n copies of value.")
        .def(py::init([](const std::vector<T>& values) {
                 V v(values.size(), yatrices::uninitialised);
                 for (std::size_t i = 0; i < values.size(); ++i) v[i] = values[i];
                 return v;
             }),
             py::arg("values"), "A copy of a list (or any sequence) of numbers.")

        .def("size", &V::size, "Number of elements.")
        .def("empty", &V::empty, "True when the vector has no elements.")
        .def("__len__", &V::size)
        .def("__getitem__",
             [](const V& v, py::ssize_t i) { return v[python_index(i, v.size())]; })
        .def("__getitem__", &get_slice<T>)
        .def("__setitem__",
             [](V& v, py::ssize_t i, T value) { v[python_index(i, v.size())] = value; })
        .def("__setitem__", [](V& v, const py::slice& s, T value) {
            set_slice(v, s, &value, 1, true);
        })
        .def("__setitem__", [](V& v, const py::slice& s, const V& values) {
            set_slice(v, s, values.data(), values.size(), false);
        })
        .def("__setitem__", [](V& v, const py::slice& s, const std::vector<T>& values) {
            set_slice(v, s, values.data(), values.size(), false);
        })
        .def("__iter__",
             [](const V& v) { return py::make_iterator(v.begin(), v.end()); },
             py::keep_alive<0, 1>())
        .def("tolist", [](const V& v) { return std::vector<T>(v.begin(), v.end()); },
             "A plain Python list with the same values.")
        .def("copy", [](const V& v) { return V(v); }, "An independent copy.")
        .def("__copy__", [](const V& v) { return V(v); })
        .def("__deepcopy__", [](const V& v, py::dict) { return V(v); }, py::arg("memo"))

        .def("__repr__", [cls_name](const V& v) { return cls_name + "(" + yatrices::to_string(v) + ")"; })
        .def("__str__", [](const V& v) { return yatrices::to_string(v); })

        .def("fill", &V::fill, py::arg("value"), "Set every element to value.")
        .def("scale", &V::scale, py::arg("alpha"), "Multiply every element by alpha.")
        .def("axpy", &V::axpy, py::arg("alpha"), py::arg("x"), "self += alpha * x.")

        .def("dot", &V::dot, py::arg("other"), "Dot product: sum of self[i] * other[i].")
        .def("__matmul__", &V::dot, py::is_operator())
        .def("norm1", &V::norm1, "Sum of absolute values.")
        .def("norm2", &V::norm2, "Euclidean length, safe against overflow.")
        .def("norm_inf", &V::norm_inf, "Largest absolute value.")
        .def("sum", &V::sum, "Sum of the elements (pairwise, for accuracy).")
        .def("mean", &V::mean, "Average of the elements. Raises EmptyVectorError if empty.")
        .def("min", &V::min, "Smallest element. Raises EmptyVectorError if empty.")
        .def("max", &V::max, "Largest element. Raises EmptyVectorError if empty.")
        .def("all_finite", &V::all_finite, "False if any element is NaN or infinite.")
        .def("argmin", &V::argmin, "Index of the smallest element (the first NaN wins).")
        .def("argmax", &V::argmax, "Index of the largest element (the first NaN wins).")
        .def("prod", &V::prod, "Product of the elements.")
        .def("variance", &V::variance, py::arg("sample") = true,
             "Variance. sample=True divides by n - 1, sample=False by n.")
        .def("stddev", &V::stddev, py::arg("sample") = true, "Square root of variance().")
        .def("normalise", &V::normalise, "Divide by norm2(), in place. Raises ZeroVectorError on zeros.")
        .def("normalised", &V::normalised, "A copy with length 1. Raises ZeroVectorError on zeros.")
        .def("count_nonzero", &V::count_nonzero, py::arg("tol") = T{0},
             "How many elements have |x| > tol.")
        .def("has_nan", &V::has_nan, "True if any element is NaN.")
        .def("head", &V::head, py::arg("n"), "The first n elements, as a new vector.")
        .def("tail", &V::tail, py::arg("n"), "The last n elements, as a new vector.")
        .def("reversed", &V::reversed, "A new vector with the elements in reverse order.")
        .def("reverse", &V::reverse, "Reverse the elements in place.")
        .def("view", [](V& v) { return v.view(); }, py::keep_alive<0, 1>(),
             "A view onto the whole vector: no copy, writes go to the vector.")
        .def("view", [](V& v, std::size_t first, std::size_t last) { return v.view(first, last); },
             py::arg("start"), py::arg("stop"), py::keep_alive<0, 1>(),
             "A view onto elements start to stop - 1: no copy, writes go to the vector.")
        .def("astype",
             [](const V& v, py::handle dtype) -> py::object {
                 if (to_dtype(dtype).cast<std::string>() == "float32") {
                     return py::cast(v.template cast<float>());
                 }
                 return py::cast(v.template cast<double>());
             },
             py::arg("dtype"), "A copy converted to \"float32\" (Vecf) or \"float64\" (Vec).")

        .def_static("zeros", &V::zeros, py::arg("n"), "n zeros.")
        .def_static("ones", &V::ones, py::arg("n"), "n ones.")
        .def_static("full", &V::full, py::arg("n"), py::arg("value"), "n copies of value.")
        .def_static("unit", &V::unit, py::arg("n"), py::arg("k"),
                    "n zeros with a 1 at index k.")
        .def_static("linspace", &V::linspace, py::arg("a"), py::arg("b"), py::arg("n"),
                    "n evenly spaced numbers from a to b, both included.")
        .def_static("arange", [](T stop) { return V::arange(T{0}, stop, T{1}); }, py::arg("stop"))
        .def_static("arange", &V::arange, py::arg("start"), py::arg("stop"),
                    py::arg("step") = T{1},
                    "start, start + step, ... up to but not including stop.")
        .def_static("random", &V::random, py::arg("n"), py::arg("seed"), py::arg("low") = T{0},
                    py::arg("high") = T{1},
                    "n uniform random numbers in [low, high). The same seed gives the same numbers.")

        .def("__add__", [](const V& a, const V& b) { return a + b; }, py::is_operator())
        .def("__add__", [](const V& a, T k) { return a + k; }, py::is_operator())
        .def("__radd__", [](const V& a, T k) { return k + a; }, py::is_operator())
        .def("__sub__", [](const V& a, T k) { return a - k; }, py::is_operator())
        .def("__rsub__", [](const V& a, T k) { return k - a; }, py::is_operator())
        .def("__iadd__", [](V& a, T k) -> V& { return a += k; }, py::is_operator())
        .def("__isub__", [](V& a, T k) -> V& { return a -= k; }, py::is_operator())
        .def("__eq__", [](const V& a, const V& b) { return a == b; }, py::is_operator())
        .def("__ne__", [](const V& a, const V& b) { return !(a == b); }, py::is_operator())
        .def("__abs__", [](const V& a) { return yatrices::abs(a); })
        .def("__pow__", [](const V& a, T p) { return yatrices::pow(a, p); }, py::is_operator())

        .def("__sub__", [](const V& a, const V& b) { return a - b; }, py::is_operator())
        .def("__neg__", [](const V& a) { return -a; })
        .def("__pos__", [](const V& a) { return V(a); })
        .def("__mul__", [](const V& a, T k) { return a * k; }, py::is_operator())
        .def("__rmul__", [](const V& a, T k) { return k * a; }, py::is_operator())
        .def("__truediv__", [](const V& a, T k) { return a / k; }, py::is_operator())
        .def(py::self += py::self)
        .def(py::self -= py::self)
        .def(py::self *= T())
        .def(py::self /= T())

        .def_property_readonly_static("dtype", [dtype](py::object) { return std::string(dtype); })
        .def_property_readonly_static("alignment", [](py::object) { return V::alignment; })
        .def_static("default_tolerance", &yatrices::default_tolerance<T>,
                    "Tolerance used by allclose when none is given.");

    bind_vec_extras<T>(m, cls);

    m.def("hadamard", [](const V& x, const V& y) { return yatrices::hadamard(x, y); },
          py::arg("x"), py::arg("y"), "Element-wise product: x[i] * y[i].");
    m.def("cross", [](const V& x, const V& y) { return yatrices::cross(x, y); },
          py::arg("x"), py::arg("y"), "Cross product of two vectors of size 3.");
    m.def("angle", [](const V& x, const V& y) { return yatrices::angle(x, y); },
          py::arg("x"), py::arg("y"), "Angle between x and y, in radians.");
    m.def("project", [](const V& v, const V& onto) { return yatrices::project(v, onto); },
          py::arg("v"), py::arg("onto"), "Projection of v onto the direction of onto.");
    m.def("allclose",
          [](const V& x, const V& y, T rtol, T atol) { return yatrices::allclose(x, y, rtol, atol); },
          py::arg("x"), py::arg("y"), py::arg("rtol") = yatrices::default_tolerance<T>(),
          py::arg("atol") = yatrices::default_tolerance<T>(),
          "True when every pair of elements is approximately equal.");

    m.def("distance", &yatrices::distance<T>, py::arg("x"), py::arg("y"),
          "Euclidean distance, the length of x - y.");
    m.def("distance1", &yatrices::distance1<T>, py::arg("x"), py::arg("y"),
          "Sum of |x[i] - y[i]|.");
    m.def("distance_inf", &yatrices::distance_inf<T>, py::arg("x"), py::arg("y"),
          "Largest |x[i] - y[i]|.");
    m.def("cosine_similarity", &yatrices::cosine_similarity<T>, py::arg("u"), py::arg("v"),
          "Cosine of the angle between u and v, from -1 to 1.");
    m.def("lincomb", &yatrices::lincomb<T>, py::arg("alpha"), py::arg("u"), py::arg("beta"),
          py::arg("v"), "alpha * u + beta * v, in one pass.");
    m.def("lerp", &yatrices::lerp<T>, py::arg("u"), py::arg("v"), py::arg("t"),
          "Linear interpolation: (1 - t) * u + t * v.");
    m.def("concat", &yatrices::concat<T>, py::arg("a"), py::arg("b"),
          "A new vector: the elements of a, then those of b.");

    m.def("abs", py::overload_cast<const V&>(&yatrices::abs<T>), py::arg("v"), "|v[i]| for every i.");
    m.def("sqrt", py::overload_cast<const V&>(&yatrices::sqrt<T>), py::arg("v"), "Square root of every element.");
    m.def("exp", py::overload_cast<const V&>(&yatrices::exp<T>), py::arg("v"), "e to the power of every element.");
    m.def("log", py::overload_cast<const V&>(&yatrices::log<T>), py::arg("v"), "Natural logarithm of every element.");
    m.def("square", py::overload_cast<const V&>(&yatrices::square<T>), py::arg("v"), "v[i] * v[i] for every i.");
    m.def("pow", py::overload_cast<const V&, T>(&yatrices::pow<T>), py::arg("v"), py::arg("p"), "v[i] to the power p.");
    m.def("clip", py::overload_cast<const V&, T, T>(&yatrices::clip<T>), py::arg("v"), py::arg("low"), py::arg("high"),
          "Every element forced into [low, high].");
    m.def("sign", py::overload_cast<const V&>(&yatrices::sign<T>), py::arg("v"), "-1, 0 or 1 for every element (NaN stays NaN).");

    m.def("logsumexp", &yatrices::logsumexp<T>, py::arg("v"),
          "log(sum(exp(v))), computed without overflow.");
    m.def("softmax", &yatrices::softmax<T>, py::arg("v"),
          "exp(v) / sum(exp(v)): positive numbers that add up to 1, without overflow.");
    m.def("log_softmax", &yatrices::log_softmax<T>, py::arg("v"),
          "log(softmax(v)), computed as v - logsumexp(v).");
    m.def("sigmoid", py::overload_cast<const V&>(&yatrices::sigmoid<T>), py::arg("v"),
          "1 / (1 + exp(-v[i])) for every i, without overflow.");
}


std::size_t python_axis_index(py::ssize_t i, std::size_t size, const char* where,
                              const char* axis) {
    const py::ssize_t n = static_cast<py::ssize_t>(size);
    const py::ssize_t j = i < 0 ? i + n : i;
    if (j < 0 || j >= n) {
        std::string msg = std::string("yatrices: ") + where + ": " + axis + " index " +
                          std::to_string(i) + " is out of range";
        if (n == 0) {
            msg += std::string(", because the matrix has no ") + axis + "s.";
        } else {
            msg += " for a matrix with " + std::to_string(n) + " " + axis + (n == 1 ? "" : "s") +
                   ". Valid " + axis + " indices are " + std::to_string(-n) + " to " +
                   std::to_string(n - 1) + ".";
        }
        PyErr_SetString(E_index, msg.c_str());
        throw py::error_already_set();
    }
    return static_cast<std::size_t>(j);
}

template <typename T>
Matrix<T> matrix_from_rows(const std::vector<std::vector<T>>& rows) {
    if (rows.empty()) return Matrix<T>();
    const std::size_t n = rows[0].size();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].size() != n) {
            throw yatrices::RaggedRowsError("Matrix([[...]])", i, rows[i].size(), n);
        }
    }
    Matrix<T> A(rows.size(), n, yatrices::uninitialised);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (std::size_t j = 0; j < n; ++j) A(i, j) = rows[i][j];
    }
    return A;
}

template <typename T>
std::vector<std::vector<T>> matrix_to_rows(const Matrix<T>& A) {
    std::vector<std::vector<T>> rows(A.rows());
    for (std::size_t i = 0; i < A.rows(); ++i) {
        rows[i].assign(A.row_data(i), A.row_data(i) + A.cols());
    }
    return rows;
}

std::string indent_lines(const std::string& text, std::size_t spaces) {
    std::string out;
    for (char c : text) {
        out += c;
        if (c == '\n') out.append(spaces, ' ');
    }
    return out;
}


// ============================================================================================
// Added in the "features" update: Mask, comparisons, fancy indexing, pickling, NumPy interop.
// ============================================================================================

bool is_bool_like(py::handle h) {
    if (py::isinstance<py::bool_>(h)) return true;
    const std::string type_name = py::str(py::type::handle_of(h).attr("__name__"));
    return type_name == "bool_" || type_name == "bool";
}

// A Python sequence used as an index: either all booleans (a mask) or all integers (positions).
struct SequenceKey {
    bool is_mask = false;
    std::vector<std::size_t> positions;
    yatrices::Mask mask;
};

SequenceKey read_sequence_key(const py::sequence& seq, std::size_t size) {
    SequenceKey key;
    const std::size_t n = seq.size();
    bool all_bool = n != 0;
    for (std::size_t k = 0; k < n && all_bool; ++k) all_bool = is_bool_like(seq[k]);
    if (all_bool) {
        if (n != size) throw yatrices::SizeMismatchError("Vec[mask]", size, n);
        key.is_mask = true;
        key.mask = yatrices::Mask(n);
        for (std::size_t k = 0; k < n; ++k) key.mask.set(k, seq[k].cast<bool>());
        return key;
    }
    key.positions.reserve(n);
    for (std::size_t k = 0; k < n; ++k) {
        key.positions.push_back(python_index(seq[k].cast<py::ssize_t>(), size));
    }
    return key;
}

std::string format_number(double x, const std::string& spec) {
    const py::object fmt = py::module_::import("builtins").attr("format");
    return fmt(py::float_(x), spec).cast<std::string>();
}

template <typename T>
std::string format_vec(const Vec<T>& v, const std::string& spec) {
    if (spec.empty()) return yatrices::to_string(v);
    std::string out = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i != 0) out += ", ";
        out += format_number(static_cast<double>(v[i]), spec);
    }
    return out + "]";
}

template <typename T>
std::string format_matrix(const Matrix<T>& A, const std::string& spec) {
    if (spec.empty()) return yatrices::to_string(A);
    std::string out = "[";
    for (std::size_t i = 0; i < A.rows(); ++i) {
        if (i != 0) out += ",\n ";
        out += "[";
        for (std::size_t j = 0; j < A.cols(); ++j) {
            if (j != 0) out += ", ";
            out += format_number(static_cast<double>(A(i, j)), spec);
        }
        out += "]";
    }
    return out + "]";
}

// NumPy array sharing the memory of self; `self` stays alive as long as the array does.
py::object numpy_view(py::object self, void* data, const std::vector<py::ssize_t>& shape,
                      const std::vector<py::ssize_t>& strides, const py::dtype& dt,
                      py::object dtype, py::object copy) {
    py::array arr(dt, shape, strides, data, self);
    if (!dtype.is_none()) arr = arr.attr("astype")(dtype);
    if (!copy.is_none() && copy.cast<bool>()) arr = arr.attr("copy")();
    return arr;
}

// Reads the key of A[i, j]. Only a real tuple of two integers is accepted: a std::pair parameter
// would also accept the list in A[[0, 2]] and quietly answer A[0, 2]. For any other key,
// reference_cast_error tells pybind11 to try the next overload (slices, for instance).
std::pair<py::ssize_t, py::ssize_t> read_int_pair(const py::tuple& key) {
    if (key.size() != 2) throw py::reference_cast_error();
    const py::object a = key[0];
    const py::object b = key[1];
    if (!PyIndex_Check(a.ptr()) || !PyIndex_Check(b.ptr())) throw py::reference_cast_error();
    if (is_bool_like(a) || is_bool_like(b)) throw py::reference_cast_error();
    return {a.cast<py::ssize_t>(), b.cast<py::ssize_t>()};
}

void bind_mask(py::module_& m) {
    using yatrices::Mask;
    py::class_<Mask>(m, "Mask", py::buffer_protocol(),
                     "True/False answers, one per element of a Vec (1-D) or a Matrix (2-D).\n\n"
                     "Comparisons give one: (v > 3) is a Mask. Use it to pick elements (v[m]),\n"
                     "to choose between two sources (where(m, a, b)) or to count (m.count()).\n"
                     "Combine masks with & (and), | (or), ^ (either but not both) and ~ (not).")
        .def(py::init([](const std::vector<bool>& values) {
                 Mask mk(values.size());
                 for (std::size_t i = 0; i < values.size(); ++i) mk.set(i, values[i]);
                 return mk;
             }),
             py::arg("values"), "A 1-D mask from a list of booleans.")
        .def(py::init([](const std::vector<std::vector<bool>>& rows) {
                 const std::size_t r = rows.size();
                 const std::size_t c = r == 0 ? 0 : rows[0].size();
                 Mask mk(r, c, false);
                 for (std::size_t i = 0; i < r; ++i) {
                     if (rows[i].size() != c) {
                         throw yatrices::RaggedRowsError("Mask([[...]])", i, rows[i].size(), c);
                     }
                     for (std::size_t j = 0; j < c; ++j) mk.set(i * c + j, rows[i][j]);
                 }
                 return mk;
             }),
             py::arg("rows"), "A 2-D mask from a list of rows of booleans.")
        .def_buffer([](Mask& mk) {
            if (mk.ndim() == 1) {
                return py::buffer_info(mk.data(), 1, "?", 1, {static_cast<py::ssize_t>(mk.size())},
                                       {py::ssize_t{1}});
            }
            return py::buffer_info(
                mk.data(), 1, "?", 2,
                {static_cast<py::ssize_t>(mk.rows()), static_cast<py::ssize_t>(mk.cols())},
                {static_cast<py::ssize_t>(mk.cols()), py::ssize_t{1}});
        })
        .def("__len__", [](const Mask& mk) { return mk.ndim() == 1 ? mk.size() : mk.rows(); })
        .def("size", &Mask::size, "Number of answers.")
        .def_property_readonly("ndim", &Mask::ndim, "1 for a vector mask, 2 for a matrix mask.")
        .def_property_readonly("shape", [](const Mask& mk) -> py::tuple {
            if (mk.ndim() == 1) return py::make_tuple(mk.size());
            return py::make_tuple(mk.rows(), mk.cols());
        }, "(n,) or (rows, cols).")
        .def("any", &Mask::any, "True if at least one answer is True.")
        .def("all", &Mask::all, "True if every answer is True (also True when empty).")
        .def("count", &Mask::count, "How many answers are True.")
        .def("indices", &Mask::indices,
             "Positions of the True answers (row after row for a 2-D mask).")
        .def("__getitem__", [](const Mask& mk, py::ssize_t i) {
            return mk[python_index(i, mk.size())];
        })
        .def("__getitem__", [](const Mask& mk, const py::tuple& key) {
            const auto ij = read_int_pair(key);
            if (mk.ndim() != 2) throw yatrices::InvalidArgumentError("Mask[i, j]", "this mask is 1-D.");
            const std::size_t i = python_axis_index(ij.first, mk.rows(), "Mask[]", "row");
            const std::size_t j = python_axis_index(ij.second, mk.cols(), "Mask[]", "column");
            return mk(i, j);
        })
        .def("tolist", [](const Mask& mk) -> py::list {
            py::list out;
            if (mk.ndim() == 1) {
                for (std::size_t i = 0; i < mk.size(); ++i) out.append(py::bool_(mk[i]));
                return out;
            }
            for (std::size_t i = 0; i < mk.rows(); ++i) {
                py::list row;
                for (std::size_t j = 0; j < mk.cols(); ++j) row.append(py::bool_(mk(i, j)));
                out.append(row);
            }
            return out;
        }, "A plain Python list (of lists, for a 2-D mask) of booleans.")
        .def("__iter__", [](py::object self) { return py::iter(self.attr("tolist")()); })
        .def("__and__", [](const Mask& a, const Mask& b) { return a & b; }, py::is_operator())
        .def("__or__", [](const Mask& a, const Mask& b) { return a | b; }, py::is_operator())
        .def("__xor__", [](const Mask& a, const Mask& b) { return a ^ b; }, py::is_operator())
        .def("__invert__", [](const Mask& a) { return ~a; })
        .def("__eq__", [](const Mask& a, const Mask& b) { return a == b; }, py::is_operator())
        .def("__ne__", [](const Mask& a, const Mask& b) { return !(a == b); }, py::is_operator())
        .def("__repr__", [](const Mask& mk) {
            return "Mask(" + indent_lines(yatrices::to_string(mk), 5) + ")";
        })
        .def(py::pickle(
            [](const Mask& mk) {
                return py::make_tuple(mk.ndim(), mk.rows(), mk.cols(),
                                      py::bytes(reinterpret_cast<const char*>(mk.data()), mk.size()));
            },
            [](const py::tuple& t) {
                const int nd = t[0].cast<int>();
                const std::size_t r = t[1].cast<std::size_t>();
                const std::size_t c = t[2].cast<std::size_t>();
                const std::string bytes = t[3].cast<std::string>();
                Mask mk = nd == 1 ? Mask(r) : Mask(r, c, false);
                for (std::size_t k = 0; k < bytes.size() && k < mk.size(); ++k) {
                    mk.set(k, bytes[k] != 0);
                }
                return mk;
            }));
}

// ---- Changed copies: v.inserted(...), A.appended_row(...), ... ----------------------------
// Each one allocates the result once and copies the old numbers around the change. The original
// object never moves, so NumPy arrays and views that share its memory stay valid.

template <typename T>
std::vector<T> read_values(py::handle value, bool& broadcast);

template <typename T>
Vec<T> vec_inserted(const Vec<T>& v, py::ssize_t i, const T* values, std::size_t count) {
    const py::ssize_t n = static_cast<py::ssize_t>(v.size());
    const auto at = static_cast<std::size_t>(std::clamp<py::ssize_t>(i < 0 ? i + n : i, 0, n));
    Vec<T> out(v.size() + count, yatrices::uninitialised);
    std::copy_n(v.data(), at, out.data());
    std::copy_n(values, count, out.data() + at);
    std::copy_n(v.data() + at, v.size() - at, out.data() + at + count);
    return out;
}

// Every argument may be a number, a list or a Vec: v.inserted(1, 7, [8, 9]).
template <typename T>
std::vector<T> flatten_args(const py::args& args) {
    std::vector<T> flat;
    for (const auto arg : args) {
        bool broadcast = false;
        const std::vector<T> part = read_values<T>(arg, broadcast);
        flat.insert(flat.end(), part.begin(), part.end());
    }
    return flat;
}

template <typename T>
Vec<T> vec_erased(const Vec<T>& v, std::size_t first, std::size_t last) {
    Vec<T> out(v.size() - (last - first), yatrices::uninitialised);
    std::copy_n(v.data(), first, out.data());
    std::copy_n(v.data() + last, v.size() - last, out.data() + first);
    return out;
}

// Where a new row or column goes: 0 to n, or -n to -1 counted from the end.
std::size_t insert_position(py::ssize_t i, std::size_t n, const char* where, const char* axis) {
    if (i == static_cast<py::ssize_t>(n)) return n;
    return python_axis_index(i, n, where, axis);
}

template <typename T>
Matrix<T> row_inserted(const Matrix<T>& A, std::size_t at, py::handle row, const char* where) {
    bool broadcast = false;
    const std::vector<T> x = read_values<T>(row, broadcast);
    const bool first = A.rows() == 0 && A.cols() == 0;  // an empty matrix takes the row's width
    const std::size_t cols = first ? x.size() : A.cols();
    if (!broadcast && x.size() != cols) throw yatrices::SizeMismatchError(where, cols, x.size());
    Matrix<T> out(A.rows() + 1, cols, yatrices::uninitialised);
    const std::size_t before = at * cols;
    std::copy_n(A.data(), before, out.data());
    if (broadcast) {
        std::fill_n(out.data() + before, cols, x[0]);
    } else {
        std::copy_n(x.data(), cols, out.data() + before);
    }
    std::copy_n(A.data() + before, A.size() - before, out.data() + before + cols);
    return out;
}

template <typename T>
Matrix<T> col_inserted(const Matrix<T>& A, std::size_t at, py::handle col, const char* where) {
    bool broadcast = false;
    const std::vector<T> x = read_values<T>(col, broadcast);
    const bool first = A.rows() == 0 && A.cols() == 0;  // an empty matrix takes the column's height
    const std::size_t rows = first ? x.size() : A.rows();
    const std::size_t n = A.cols();
    if (!broadcast && x.size() != rows) throw yatrices::SizeMismatchError(where, rows, x.size());
    Matrix<T> out(rows, n + 1, yatrices::uninitialised);
    for (std::size_t i = 0; i < rows; ++i) {
        const T* from = A.data() + i * n;
        T* to = out.data() + i * (n + 1);
        std::copy_n(from, at, to);
        to[at] = broadcast ? x[0] : x[i];
        std::copy_n(from + at, n - at, to + at + 1);
    }
    return out;
}

template <typename T>
Matrix<T> row_erased(const Matrix<T>& A, std::size_t at) {
    Matrix<T> out(A.rows() - 1, A.cols(), yatrices::uninitialised);
    const std::size_t before = at * A.cols();
    const std::size_t after = before + A.cols();
    std::copy_n(A.data(), before, out.data());
    std::copy_n(A.data() + after, A.size() - after, out.data() + before);
    return out;
}

template <typename T>
Matrix<T> col_erased(const Matrix<T>& A, std::size_t at) {
    const std::size_t n = A.cols();
    Matrix<T> out(A.rows(), n - 1, yatrices::uninitialised);
    for (std::size_t i = 0; i < A.rows(); ++i) {
        const T* from = A.data() + i * n;
        T* to = out.data() + i * (n - 1);
        std::copy_n(from, at, to);
        std::copy_n(from + at + 1, n - at - 1, to + at);
    }
    return out;
}

template <typename T>
void bind_vec_extras(py::module_& m, py::class_<Vec<T>>& cls) {
    using V = Vec<T>;
    using yatrices::Mask;

    cls
        // ---- Indexing with masks and lists of positions --------------------------------
        .def("__getitem__", [](const V& v, const Mask& mk) { return yatrices::select(v, mk); })
        .def("__getitem__", [](const V& v, const py::sequence& seq) {
            const SequenceKey key = read_sequence_key(seq, v.size());
            return key.is_mask ? yatrices::select(v, key.mask) : yatrices::take(v, key.positions);
        })
        .def("__setitem__", [](V& v, const Mask& mk, T value) { yatrices::assign_where(v, mk, value); })
        .def("__setitem__", [](V& v, const Mask& mk, const V& values) {
            yatrices::assign_where(v, mk, values);
        })
        .def("__setitem__", [](V& v, const py::sequence& seq, T value) {
            const SequenceKey key = read_sequence_key(seq, v.size());
            if (key.is_mask) yatrices::assign_where(v, key.mask, value);
            else yatrices::put(v, key.positions, value);
        })
        .def("__setitem__", [](V& v, const py::sequence& seq, const V& values) {
            const SequenceKey key = read_sequence_key(seq, v.size());
            if (key.is_mask) yatrices::assign_where(v, key.mask, values);
            else yatrices::put(v, key.positions, values);
        })

        // ---- Comparisons give a Mask (== and != still give one bool, see equal()) -----
        .def("__lt__", [](const V& a, const V& b) { return yatrices::less(a, b); }, py::is_operator())
        .def("__lt__", [](const V& a, T k) { return yatrices::less(a, k); }, py::is_operator())
        .def("__le__", [](const V& a, const V& b) { return yatrices::less_equal(a, b); }, py::is_operator())
        .def("__le__", [](const V& a, T k) { return yatrices::less_equal(a, k); }, py::is_operator())
        .def("__gt__", [](const V& a, const V& b) { return yatrices::greater(a, b); }, py::is_operator())
        .def("__gt__", [](const V& a, T k) { return yatrices::greater(a, k); }, py::is_operator())
        .def("__ge__", [](const V& a, const V& b) { return yatrices::greater_equal(a, b); }, py::is_operator())
        .def("__ge__", [](const V& a, T k) { return yatrices::greater_equal(a, k); }, py::is_operator())

        // ---- More operators -------------------------------------------------------------
        .def("__mul__", [](const V& a, const V& b) { return yatrices::hadamard(a, b); }, py::is_operator())
        .def("__truediv__", [](const V& a, const V& b) { return yatrices::divide(a, b); }, py::is_operator())
        .def("__rtruediv__", [](const V& a, T k) { return k / a; }, py::is_operator())
        .def("__imul__", [](V& a, const V& b) -> V& { return a *= b; }, py::is_operator())
        .def("__itruediv__", [](V& a, const V& b) -> V& { return a /= b; }, py::is_operator())
        .def("__floordiv__", [](const V& a, const V& b) { return yatrices::floor_divide(a, b); }, py::is_operator())
        .def("__floordiv__", [](const V& a, T k) { return yatrices::floor_divide(a, k); }, py::is_operator())
        .def("__mod__", [](const V& a, const V& b) { return yatrices::mod(a, b); }, py::is_operator())
        .def("__mod__", [](const V& a, T k) { return yatrices::mod(a, k); }, py::is_operator())
        .def("__contains__", [](const V& v, T x) { return yatrices::contains(v, x); })
        .def("__round__", [](const V& v, py::object ndigits) {
            return yatrices::round(v, ndigits.is_none() ? 0 : ndigits.cast<int>());
        }, py::arg("ndigits") = py::none())
        .def("__format__", [](const V& v, const std::string& spec) { return format_vec(v, spec); })

        // ---- NumPy and pickle -----------------------------------------------------------
        .def("__array__", [](py::object self, py::object dtype, py::object copy) {
            V& v = self.cast<V&>();
            return numpy_view(self, v.data(), {static_cast<py::ssize_t>(v.size())},
                              {static_cast<py::ssize_t>(sizeof(T))}, py::dtype::of<T>(), dtype, copy);
        }, py::arg("dtype") = py::none(), py::arg("copy") = py::none(),
           "A NumPy array that shares this vector's memory (np.asarray(v) calls this).")
        .def(py::pickle(
            [](const V& v) {
                return py::make_tuple(py::bytes(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T)));
            },
            [](const py::tuple& t) {
                const std::string bytes = t[0].cast<std::string>();
                V v(bytes.size() / sizeof(T), yatrices::uninitialised);
                if (!bytes.empty()) std::memcpy(v.data(), bytes.data(), v.size() * sizeof(T));
                return v;
            }))

        // No insert, erase, append_row, ... here: they can move or free the memory that NumPy
        // arrays and views share with this object (roadmap E7). They exist in C++ only.
        // The methods below return a new vector instead, which is always safe.
        .def("inserted", [](const V& v, py::ssize_t i, T value) { return vec_inserted(v, i, &value, 1); },
             py::arg("i"), py::arg("value"))
        .def("inserted", [](const V& v, py::ssize_t i, const py::args& values) {
            const std::vector<T> x = flatten_args<T>(values);
            return vec_inserted(v, i, x.data(), x.size());
        }, "A new vector with the value(s) before position i, placed like list.insert.")
        .def("appended", [](const V& v, const py::args& values) {
            const std::vector<T> x = flatten_args<T>(values);
            return vec_inserted(v, static_cast<py::ssize_t>(v.size()), x.data(), x.size());
        }, "A new vector with the value(s) at the end.")
        .def("erased", [](const V& v, py::ssize_t i) {
            const std::size_t at = python_index(i, v.size());
            return vec_erased(v, at, at + 1);
        }, py::arg("i"))
        .def("erased", [](const V& v, py::ssize_t start, py::ssize_t stop) {
            const PySlice s = resolve_slice(py::slice(start, stop, 1), v.size());
            const std::size_t first = s.length == 0 ? 0 : slice_position(s, 0);
            return vec_erased(v, first, first + s.length);
        }, py::arg("start"), py::arg("stop"),
           "A new vector without element i, or without v[start:stop].")

        // ---- Ordering as methods, like NumPy ---------------------------------------------
        .def("sort", [](V& v, bool descending) { yatrices::sort(v, descending); },
             py::arg("descending") = false, "Sort in place. NaN goes last.")
        .def("argsort", [](const V& v, bool descending) { return yatrices::argsort(v, descending); },
             py::arg("descending") = false, "Positions that would sort the vector (stable).")
        .def("cumsum", [](const V& v) { return yatrices::cumsum(v); }, "Running sum.")
        .def("cumprod", [](const V& v) { return yatrices::cumprod(v); }, "Running product.");

    m.def("sort", [](const V& v, bool descending) { return yatrices::sorted(v, descending); },
          py::arg("v"), py::arg("descending") = false, "A sorted copy (NaN last), like np.sort.");
    m.def("argsort", [](const V& v, bool descending) { return yatrices::argsort(v, descending); },
          py::arg("v"), py::arg("descending") = false, "Positions that would sort v (stable).");
    m.def("cumsum", &yatrices::cumsum<T>, py::arg("v"), "Running sum: v[0], v[0] + v[1], ...");
    m.def("cumprod", &yatrices::cumprod<T>, py::arg("v"), "Running product.");
    m.def("diff", &yatrices::diff<T>, py::arg("v"), "v[i + 1] - v[i]; one element shorter.");
    m.def("unique", &yatrices::unique<T>, py::arg("v"), "The distinct values, sorted.");
    m.def("median", &yatrices::median<T>, py::arg("v"), "The middle value (mean of the two middle ones).");
    m.def("percentile", &yatrices::percentile<T>, py::arg("v"), py::arg("q"),
          "The q-th percentile, q from 0 to 100, with linear interpolation.");

    m.def("less", py::overload_cast<const V&, const V&>(&yatrices::less<T>), py::arg("x"), py::arg("y"));
    m.def("less", py::overload_cast<const V&, T>(&yatrices::less<T>), py::arg("x"), py::arg("k"));
    m.def("less_equal", py::overload_cast<const V&, const V&>(&yatrices::less_equal<T>), py::arg("x"), py::arg("y"));
    m.def("less_equal", py::overload_cast<const V&, T>(&yatrices::less_equal<T>), py::arg("x"), py::arg("k"));
    m.def("greater", py::overload_cast<const V&, const V&>(&yatrices::greater<T>), py::arg("x"), py::arg("y"));
    m.def("greater", py::overload_cast<const V&, T>(&yatrices::greater<T>), py::arg("x"), py::arg("k"));
    m.def("greater_equal", py::overload_cast<const V&, const V&>(&yatrices::greater_equal<T>), py::arg("x"), py::arg("y"));
    m.def("greater_equal", py::overload_cast<const V&, T>(&yatrices::greater_equal<T>), py::arg("x"), py::arg("k"));
    m.def("equal", py::overload_cast<const V&, const V&>(&yatrices::equal<T>), py::arg("x"), py::arg("y"));
    m.def("equal", py::overload_cast<const V&, T>(&yatrices::equal<T>), py::arg("x"), py::arg("k"),
          "Element-by-element ==, as a Mask (x == y on two vectors gives one bool instead).");
    m.def("not_equal", py::overload_cast<const V&, const V&>(&yatrices::not_equal<T>), py::arg("x"), py::arg("y"));
    m.def("not_equal", py::overload_cast<const V&, T>(&yatrices::not_equal<T>), py::arg("x"), py::arg("k"));
    m.def("isnan", py::overload_cast<const V&>(&yatrices::isnan<T>), py::arg("v"), "True where v[i] is NaN.");
    m.def("isfinite", py::overload_cast<const V&>(&yatrices::isfinite<T>), py::arg("v"),
          "True where v[i] is neither NaN nor infinite.");

    m.def("where", py::overload_cast<const Mask&, const V&, const V&>(&yatrices::where<T>),
          py::arg("mask"), py::arg("a"), py::arg("b"));
    m.def("where", py::overload_cast<const Mask&, const V&, T>(&yatrices::where<T>),
          py::arg("mask"), py::arg("a"), py::arg("b"));
    m.def("where", py::overload_cast<const Mask&, T, const V&>(&yatrices::where<T>),
          py::arg("mask"), py::arg("a"), py::arg("b"), "a where the mask is True, b elsewhere.");
    m.def("select", py::overload_cast<const V&, const Mask&>(&yatrices::select<T>), py::arg("v"),
          py::arg("mask"), "The elements where the mask is True, like v[mask].");
    m.def("take", [](const V& v, const std::vector<py::ssize_t>& positions) {
        std::vector<std::size_t> p;
        p.reserve(positions.size());
        for (py::ssize_t i : positions) p.push_back(python_index(i, v.size()));
        return yatrices::take(v, p);
    }, py::arg("v"), py::arg("positions"), "The elements at the given positions, like v[[0, 2]].");
    m.def("find", [](const V& v, T x) -> py::ssize_t {
        const std::size_t i = yatrices::find(v, x);
        return i == yatrices::npos ? -1 : static_cast<py::ssize_t>(i);
    }, py::arg("v"), py::arg("x"), "First position of x, or -1.");
    m.def("count", &yatrices::count<T>, py::arg("v"), py::arg("x"), "How many times x appears.");

    m.def("divide", py::overload_cast<const V&, const V&>(&yatrices::divide<T>), py::arg("x"), py::arg("y"),
          "x[i] / y[i].");
    m.def("maximum", py::overload_cast<const V&, const V&>(&yatrices::maximum<T>), py::arg("x"), py::arg("y"));
    m.def("maximum", py::overload_cast<const V&, T>(&yatrices::maximum<T>), py::arg("x"), py::arg("k"),
          "The larger of each pair.");
    m.def("minimum", py::overload_cast<const V&, const V&>(&yatrices::minimum<T>), py::arg("x"), py::arg("y"));
    m.def("minimum", py::overload_cast<const V&, T>(&yatrices::minimum<T>), py::arg("x"), py::arg("k"),
          "The smaller of each pair.");
    m.def("floor_divide", py::overload_cast<const V&, const V&>(&yatrices::floor_divide<T>), py::arg("x"), py::arg("y"));
    m.def("floor_divide", py::overload_cast<const V&, T>(&yatrices::floor_divide<T>), py::arg("x"), py::arg("k"));
    m.def("mod", py::overload_cast<const V&, const V&>(&yatrices::mod<T>), py::arg("x"), py::arg("y"));
    m.def("mod", py::overload_cast<const V&, T>(&yatrices::mod<T>), py::arg("x"), py::arg("k"),
          "Remainder with the sign of the divisor, like Python's %.");

    m.def("sin", py::overload_cast<const V&>(&yatrices::sin<T>), py::arg("v"));
    m.def("cos", py::overload_cast<const V&>(&yatrices::cos<T>), py::arg("v"));
    m.def("tan", py::overload_cast<const V&>(&yatrices::tan<T>), py::arg("v"));
    m.def("tanh", py::overload_cast<const V&>(&yatrices::tanh<T>), py::arg("v"));
    m.def("floor", py::overload_cast<const V&>(&yatrices::floor<T>), py::arg("v"));
    m.def("ceil", py::overload_cast<const V&>(&yatrices::ceil<T>), py::arg("v"));
    m.def("round", py::overload_cast<const V&, int>(&yatrices::round<T>), py::arg("v"),
          py::arg("decimals") = 0, "Rounded to `decimals` digits; halves go away from zero.");
    m.def("relu", py::overload_cast<const V&>(&yatrices::relu<T>), py::arg("v"), "max(v[i], 0).");

    m.def("save_csv", py::overload_cast<const V&, const std::string&>(&yatrices::save_csv<T>),
          py::arg("v"), py::arg("path"), "Write one number per line.");
}

// ---- Matrix indexing with slices ---------------------------------------------------------

struct AxisKey {
    bool scalar = false;
    std::vector<std::size_t> positions;
};

AxisKey read_axis_key(py::handle key, std::size_t n, const char* axis) {
    AxisKey out;
    if (py::isinstance<py::slice>(key)) {
        const PySlice s = resolve_slice(py::reinterpret_borrow<py::slice>(key), n);
        out.positions.reserve(s.length);
        for (std::size_t k = 0; k < s.length; ++k) out.positions.push_back(slice_position(s, k));
        return out;
    }
    if (PyIndex_Check(key.ptr()) && !is_bool_like(key)) {
        out.scalar = true;
        out.positions.push_back(python_axis_index(key.cast<py::ssize_t>(), n, "Matrix[]", axis));
        return out;
    }
    throw py::type_error("yatrices: Matrix[]: each index must be an integer or a slice "
                         "(lists are not supported for matrices; use a Mask to pick elements).");
}

// Flat list of numbers from a value given to Matrix[...] = value, or one number to repeat.
template <typename T>
std::vector<T> read_values(py::handle value, bool& broadcast) {
    broadcast = false;
    if (py::isinstance<Matrix<T>>(value)) {
        const Matrix<T>& B = value.cast<const Matrix<T>&>();
        return std::vector<T>(B.begin(), B.end());
    }
    if (py::isinstance<Vec<T>>(value)) {
        const Vec<T>& v = value.cast<const Vec<T>&>();
        return std::vector<T>(v.begin(), v.end());
    }
    if (py::isinstance<py::sequence>(value) && !py::isinstance<py::str>(value)) {
        const py::sequence seq = py::reinterpret_borrow<py::sequence>(value);
        if (seq.size() != 0 && py::isinstance<py::sequence>(seq[0])) {
            std::vector<T> flat;
            for (const auto row : seq) {
                for (const auto x : row.cast<py::sequence>()) flat.push_back(x.cast<T>());
            }
            return flat;
        }
        return value.cast<std::vector<T>>();
    }
    broadcast = true;
    return {value.cast<T>()};
}

template <typename T>
void bind_matrix_extras(py::module_& m, py::class_<Matrix<T>>& cls) {
    using M = Matrix<T>;
    using V = Vec<T>;
    using yatrices::Mask;

    cls
        .def("__getitem__", [](const M& A, const Mask& mk) { return yatrices::select(A, mk); })
        .def("__getitem__", [](py::object self, py::object key) -> py::object {
            M& A = self.cast<M&>();
            if (!py::isinstance<py::tuple>(key)) {
                if (PyIndex_Check(key.ptr()) && !is_bool_like(key)) {
                    return self.attr("row")(key);  // a view, like NumPy's A[i]
                }
                key = py::make_tuple(key, py::slice(py::none(), py::none(), py::none()));
            }
            const py::tuple t = key.cast<py::tuple>();
            if (t.size() != 2) throw py::type_error("yatrices: Matrix[]: use A[i], A[i, j] or A[rows, cols].");
            const AxisKey r = read_axis_key(t[0], A.rows(), "row");
            const AxisKey c = read_axis_key(t[1], A.cols(), "column");
            if (r.scalar && c.scalar) return py::cast(A(r.positions[0], c.positions[0]));
            if (r.scalar || c.scalar) {
                V out(r.positions.size() * c.positions.size(), yatrices::uninitialised);
                std::size_t k = 0;
                for (std::size_t i : r.positions) for (std::size_t j : c.positions) out[k++] = A(i, j);
                return py::cast(std::move(out));
            }
            M out(r.positions.size(), c.positions.size(), yatrices::uninitialised);
            for (std::size_t a = 0; a < r.positions.size(); ++a) {
                for (std::size_t b = 0; b < c.positions.size(); ++b) out(a, b) = A(r.positions[a], c.positions[b]);
            }
            return py::cast(std::move(out));
        }, "A[i] (row view), A[i, j], A[i, :], A[:, j], A[a:b, c:d] (copies) or A[mask].")
        .def("__setitem__", [](M& A, const Mask& mk, T value) { yatrices::assign_where(A, mk, value); })
        .def("__setitem__", [](M& A, const Mask& mk, const V& values) {
            if (mk.ndim() != 2 || mk.rows() != A.rows() || mk.cols() != A.cols()) {
                throw yatrices::ShapeMismatchError("Matrix[mask] = values", A.rows(), A.cols(),
                                                   mk.rows(), mk.cols(), "the mask must match the matrix");
            }
            if (values.size() != mk.count()) {
                throw yatrices::SizeMismatchError("Matrix[mask] = values", mk.count(), values.size());
            }
            std::size_t k = 0;
            for (std::size_t p = 0; p < A.size(); ++p) if (mk[p]) A.data()[p] = values[k++];
        })
        .def("__setitem__", [](M& A, py::object key, py::object value) {
            if (!py::isinstance<py::tuple>(key)) key = py::make_tuple(key, py::slice(py::none(), py::none(), py::none()));
            const py::tuple t = key.cast<py::tuple>();
            if (t.size() != 2) throw py::type_error("yatrices: Matrix[]: use A[i], A[i, j] or A[rows, cols].");
            const AxisKey r = read_axis_key(t[0], A.rows(), "row");
            const AxisKey c = read_axis_key(t[1], A.cols(), "column");
            bool broadcast = false;
            const std::vector<T> values = read_values<T>(value, broadcast);
            const std::size_t count = r.positions.size() * c.positions.size();
            if (!broadcast && values.size() != count) {
                throw yatrices::SizeMismatchError("Matrix[...] = values", count, values.size());
            }
            std::size_t k = 0;
            for (std::size_t i : r.positions) {
                for (std::size_t j : c.positions) {
                    A(i, j) = broadcast ? values[0] : values[k];
                    ++k;
                }
            }
        })
        .def("__iter__", [](py::object self) {
            const M& A = self.cast<const M&>();
            py::list rows;
            for (std::size_t i = 0; i < A.rows(); ++i) rows.append(self.attr("row")(i));
            return py::iter(rows);
        }, "Iterate over the rows, as views.")
        .def("__contains__", [](const M& A, T x) { return std::find(A.begin(), A.end(), x) != A.end(); })

        .def("__lt__", [](const M& a, const M& b) { return yatrices::less(a, b); }, py::is_operator())
        .def("__lt__", [](const M& a, T k) { return yatrices::less(a, k); }, py::is_operator())
        .def("__le__", [](const M& a, const M& b) { return yatrices::less_equal(a, b); }, py::is_operator())
        .def("__le__", [](const M& a, T k) { return yatrices::less_equal(a, k); }, py::is_operator())
        .def("__gt__", [](const M& a, const M& b) { return yatrices::greater(a, b); }, py::is_operator())
        .def("__gt__", [](const M& a, T k) { return yatrices::greater(a, k); }, py::is_operator())
        .def("__ge__", [](const M& a, const M& b) { return yatrices::greater_equal(a, b); }, py::is_operator())
        .def("__ge__", [](const M& a, T k) { return yatrices::greater_equal(a, k); }, py::is_operator())

        .def("__mul__", [](const M& a, const M& b) { return yatrices::hadamard(a, b); }, py::is_operator())
        .def("__truediv__", [](const M& a, const M& b) { return yatrices::divide(a, b); }, py::is_operator())
        .def("__rtruediv__", [](const M& a, T k) { return k / a; }, py::is_operator())
        .def("__add__", [](const M& a, T k) { return a + k; }, py::is_operator())
        .def("__radd__", [](const M& a, T k) { return k + a; }, py::is_operator())
        .def("__sub__", [](const M& a, T k) { return a - k; }, py::is_operator())
        .def("__rsub__", [](const M& a, T k) { return k - a; }, py::is_operator())
        .def("__iadd__", [](M& a, T k) -> M& { return a += k; }, py::is_operator())
        .def("__isub__", [](M& a, T k) -> M& { return a -= k; }, py::is_operator())
        .def("__rmatmul__", [](const M& A, const V& x) { return yatrices::matvec_transposed(A, x); },
             py::is_operator())
        .def("__round__", [](const M& A, py::object ndigits) {
            return yatrices::round(A, ndigits.is_none() ? 0 : ndigits.cast<int>());
        }, py::arg("ndigits") = py::none())
        .def("__format__", [](const M& A, const std::string& spec) { return format_matrix(A, spec); })
        .def("__array__", [](py::object self, py::object dtype, py::object copy) {
            M& A = self.cast<M&>();
            return numpy_view(self, A.data(),
                              {static_cast<py::ssize_t>(A.rows()), static_cast<py::ssize_t>(A.cols())},
                              {static_cast<py::ssize_t>(A.cols() * sizeof(T)), static_cast<py::ssize_t>(sizeof(T))},
                              py::dtype::of<T>(), dtype, copy);
        }, py::arg("dtype") = py::none(), py::arg("copy") = py::none(),
           "A NumPy array that shares this matrix's memory.")
        .def(py::pickle(
            [](const M& A) {
                return py::make_tuple(A.rows(), A.cols(),
                                      py::bytes(reinterpret_cast<const char*>(A.data()), A.size() * sizeof(T)));
            },
            [](const py::tuple& t) {
                M A(t[0].cast<std::size_t>(), t[1].cast<std::size_t>(), yatrices::uninitialised);
                const std::string bytes = t[2].cast<std::string>();
                if (bytes.size() != A.size() * sizeof(T)) {
                    throw yatrices::InvalidArgumentError("Matrix (unpickle)", "the saved data has the wrong length.");
                }
                if (!bytes.empty()) std::memcpy(A.data(), bytes.data(), bytes.size());
                return A;
            }))

        .def("block", &M::block, py::arg("i"), py::arg("j"), py::arg("h"), py::arg("w"),
             "A copy of the h x w block whose top-left corner is (i, j).")
        .def("set_block", &M::set_block, py::arg("i"), py::arg("j"), py::arg("B"),
             "Overwrite the block whose top-left corner is (i, j) with B.")
        .def("set_row", [](M& A, py::ssize_t i, const V& v) {
            A.set_row(python_axis_index(i, A.rows(), "Matrix.set_row", "row"), v);
        }, py::arg("i"), py::arg("values"))
        .def("set_col", [](M& A, py::ssize_t j, const V& v) {
            A.set_col(python_axis_index(j, A.cols(), "Matrix.set_col", "column"), v);
        }, py::arg("j"), py::arg("values"))
        // Changed copies: A itself never moves (roadmap E7 explains why nothing resizes in place).
        .def("inserted_row", [](const M& A, py::ssize_t i, py::object row) {
            return row_inserted(A, insert_position(i, A.rows(), "Matrix.inserted_row", "row"), row,
                                "Matrix.inserted_row");
        }, py::arg("i"), py::arg("row"), "A new matrix with this row before row i.")
        .def("inserted_col", [](const M& A, py::ssize_t j, py::object col) {
            return col_inserted(A, insert_position(j, A.cols(), "Matrix.inserted_col", "column"), col,
                                "Matrix.inserted_col");
        }, py::arg("j"), py::arg("col"), "A new matrix with this column before column j.")
        .def("appended_row", [](const M& A, py::object row) {
            return row_inserted(A, A.rows(), row, "Matrix.appended_row");
        }, py::arg("row"), "A new matrix with this row at the bottom.")
        .def("appended_col", [](const M& A, py::object col) {
            return col_inserted(A, A.cols(), col, "Matrix.appended_col");
        }, py::arg("col"), "A new matrix with this column on the right.")
        .def("erased_row", [](const M& A, py::ssize_t i) {
            return row_erased(A, python_axis_index(i, A.rows(), "Matrix.erased_row", "row"));
        }, py::arg("i"), "A new matrix without row i.")
        .def("erased_col", [](const M& A, py::ssize_t j) {
            return col_erased(A, python_axis_index(j, A.cols(), "Matrix.erased_col", "column"));
        }, py::arg("j"), "A new matrix without column j.")
        .def("min_rows", &M::min_rows, "One minimum per row.")
        .def("min_cols", &M::min_cols, "One minimum per column.")
        .def("max_rows", &M::max_rows, "One maximum per row.")
        .def("max_cols", &M::max_cols, "One maximum per column.")
        .def("argmin_rows", &M::argmin_rows)
        .def("argmin_cols", &M::argmin_cols)
        .def("argmax_rows", &M::argmax_rows)
        .def("argmax_cols", &M::argmax_cols)
        .def("var_rows", &M::var_rows, py::arg("sample") = true)
        .def("var_cols", &M::var_cols, py::arg("sample") = true)
        .def("std_rows", &M::std_rows, py::arg("sample") = true)
        .def("std_cols", &M::std_cols, py::arg("sample") = true)
        .def("argmin", &M::argmin, "(row, column) of the smallest element.")
        .def("argmax", &M::argmax, "(row, column) of the largest element.");

    m.def("hstack", &yatrices::hstack<T>, py::arg("parts"), "Matrices side by side.");
    m.def("vstack", &yatrices::vstack<T>, py::arg("parts"), "Matrices one under the other.");
    m.def("hsplit", &yatrices::hsplit<T>, py::arg("A"), py::arg("j"), "(columns before j, columns from j).");
    m.def("vsplit", &yatrices::vsplit<T>, py::arg("A"), py::arg("i"), "(rows before i, rows from i).");

    m.def("abs", py::overload_cast<const M&>(&yatrices::abs<T>), py::arg("A"));
    m.def("sqrt", py::overload_cast<const M&>(&yatrices::sqrt<T>), py::arg("A"));
    m.def("exp", py::overload_cast<const M&>(&yatrices::exp<T>), py::arg("A"));
    m.def("log", py::overload_cast<const M&>(&yatrices::log<T>), py::arg("A"));
    m.def("square", py::overload_cast<const M&>(&yatrices::square<T>), py::arg("A"));
    m.def("pow", py::overload_cast<const M&, T>(&yatrices::pow<T>), py::arg("A"), py::arg("p"));
    m.def("clip", py::overload_cast<const M&, T, T>(&yatrices::clip<T>), py::arg("A"), py::arg("low"), py::arg("high"));
    m.def("sign", py::overload_cast<const M&>(&yatrices::sign<T>), py::arg("A"));
    m.def("sigmoid", py::overload_cast<const M&>(&yatrices::sigmoid<T>), py::arg("A"));
    m.def("sin", py::overload_cast<const M&>(&yatrices::sin<T>), py::arg("A"));
    m.def("cos", py::overload_cast<const M&>(&yatrices::cos<T>), py::arg("A"));
    m.def("tanh", py::overload_cast<const M&>(&yatrices::tanh<T>), py::arg("A"));
    m.def("relu", py::overload_cast<const M&>(&yatrices::relu<T>), py::arg("A"));
    m.def("floor", py::overload_cast<const M&>(&yatrices::floor<T>), py::arg("A"));
    m.def("ceil", py::overload_cast<const M&>(&yatrices::ceil<T>), py::arg("A"));
    m.def("round", py::overload_cast<const M&, int>(&yatrices::round<T>), py::arg("A"), py::arg("decimals") = 0);
    m.def("divide", py::overload_cast<const M&, const M&>(&yatrices::divide<T>), py::arg("A"), py::arg("B"));
    m.def("maximum", py::overload_cast<const M&, const M&>(&yatrices::maximum<T>), py::arg("A"), py::arg("B"));
    m.def("minimum", py::overload_cast<const M&, const M&>(&yatrices::minimum<T>), py::arg("A"), py::arg("B"));

    m.def("softmax_rows", &yatrices::softmax_rows<T>, py::arg("A"), "softmax of every row.");
    m.def("log_softmax_rows", &yatrices::log_softmax_rows<T>, py::arg("A"), "log_softmax of every row.");
    m.def("normalise_rows", &yatrices::normalise_rows<T>, py::arg("A"), "Every row to length 1, in place.");
    m.def("normalise_cols", &yatrices::normalise_cols<T>, py::arg("A"), "Every column to length 1, in place.");
    m.def("norm_fro", &yatrices::norm_fro<T>, py::arg("A"), "Square root of the sum of squares.");
    m.def("norm1", &yatrices::norm1<T>, py::arg("A"), "Largest column sum of absolute values.");
    m.def("norm_inf", &yatrices::norm_inf<T>, py::arg("A"), "Largest row sum of absolute values.");
    m.def("row_norms", &yatrices::row_norms<T>, py::arg("A"), "Length of every row.");
    m.def("col_norms", &yatrices::col_norms<T>, py::arg("A"), "Length of every column.");

    m.def("less", py::overload_cast<const M&, const M&>(&yatrices::less<T>), py::arg("A"), py::arg("B"));
    m.def("less", py::overload_cast<const M&, T>(&yatrices::less<T>), py::arg("A"), py::arg("k"));
    m.def("less_equal", py::overload_cast<const M&, const M&>(&yatrices::less_equal<T>), py::arg("A"), py::arg("B"));
    m.def("less_equal", py::overload_cast<const M&, T>(&yatrices::less_equal<T>), py::arg("A"), py::arg("k"));
    m.def("greater", py::overload_cast<const M&, const M&>(&yatrices::greater<T>), py::arg("A"), py::arg("B"));
    m.def("greater", py::overload_cast<const M&, T>(&yatrices::greater<T>), py::arg("A"), py::arg("k"));
    m.def("greater_equal", py::overload_cast<const M&, const M&>(&yatrices::greater_equal<T>), py::arg("A"), py::arg("B"));
    m.def("greater_equal", py::overload_cast<const M&, T>(&yatrices::greater_equal<T>), py::arg("A"), py::arg("k"));
    m.def("equal", py::overload_cast<const M&, const M&>(&yatrices::equal<T>), py::arg("A"), py::arg("B"));
    m.def("equal", py::overload_cast<const M&, T>(&yatrices::equal<T>), py::arg("A"), py::arg("k"));
    m.def("not_equal", py::overload_cast<const M&, const M&>(&yatrices::not_equal<T>), py::arg("A"), py::arg("B"));
    m.def("not_equal", py::overload_cast<const M&, T>(&yatrices::not_equal<T>), py::arg("A"), py::arg("k"));
    m.def("isnan", py::overload_cast<const M&>(&yatrices::isnan<T>), py::arg("A"));
    m.def("isfinite", py::overload_cast<const M&>(&yatrices::isfinite<T>), py::arg("A"));
    m.def("where", py::overload_cast<const Mask&, const M&, const M&>(&yatrices::where<T>),
          py::arg("mask"), py::arg("A"), py::arg("B"));
    m.def("where", py::overload_cast<const Mask&, const M&, T>(&yatrices::where<T>),
          py::arg("mask"), py::arg("A"), py::arg("b"));
    m.def("select", py::overload_cast<const M&, const Mask&>(&yatrices::select<T>), py::arg("A"), py::arg("mask"));

    m.def("save_csv", py::overload_cast<const M&, const std::string&>(&yatrices::save_csv<T>),
          py::arg("A"), py::arg("path"), "Write one row per line, numbers separated by commas.");
}

template <typename T>
void bind_matrix(py::module_& m, const char* name, const char* dtype) {
    using M = Matrix<T>;
    using V = Vec<T>;
    const std::string cls_name = name;

    py::class_<M> cls(m, name, py::buffer_protocol(),
                  "Dense row-major matrix stored in the C++ engine.\n\n"
                  "Build one from a list of rows (Matrix([[1, 2], [3, 4]])), a shape\n"
                  "(Matrix(2, 3) gives zeros), or a shape and a value (Matrix(2, 3, 7.0)).");
    cls.def(py::init<std::size_t, std::size_t>(), py::arg("rows"), py::arg("cols"),
             "rows x cols zeros.")
        .def(py::init<std::size_t, std::size_t, T>(), py::arg("rows"), py::arg("cols"),
             py::arg("value"), "rows x cols copies of value.")
        .def(py::init(&matrix_from_rows<T>), py::arg("values"),
             "A copy of a list of rows. Every row must have the same length.")

        .def_buffer([](M& A) {
            return py::buffer_info(
                A.data(), sizeof(T), py::format_descriptor<T>::format(), 2,
                {static_cast<py::ssize_t>(A.rows()), static_cast<py::ssize_t>(A.cols())},
                {static_cast<py::ssize_t>(A.cols() * sizeof(T)), static_cast<py::ssize_t>(sizeof(T))});
        })
        .def("row",
             [](M& A, py::ssize_t i) { return A.row(python_axis_index(i, A.rows(), "Matrix.row", "row")); },
             py::arg("i"), py::keep_alive<0, 1>(),
             "A view onto row i: no copy, writes go to the matrix.")
        .def("col",
             [](const M& A, py::ssize_t j) {
                 return A.col(python_axis_index(j, A.cols(), "Matrix.col", "column"));
             },
             py::arg("j"), "A copy of column j, as a vector.")
        .def("rows", &M::rows, "Number of rows.")
        .def("cols", &M::cols, "Number of columns.")
        .def_property_readonly("shape", [](const M& A) { return std::make_pair(A.rows(), A.cols()); },
                               "(rows, cols), like NumPy's shape.")
        .def("size", &M::size, "Number of elements, rows * cols.")
        .def("empty", &M::empty, "True when the matrix has no elements.")
        .def("is_square", &M::is_square, "True when rows == cols.")
        .def("__len__", &M::rows)

        .def("__getitem__",
             [](const M& A, const py::tuple& key) {
                 const auto ij = read_int_pair(key);
                 const std::size_t i = python_axis_index(ij.first, A.rows(), "Matrix[]", "row");
                 const std::size_t j = python_axis_index(ij.second, A.cols(), "Matrix[]", "column");
                 return A(i, j);
             })
        .def("__setitem__",
             [](M& A, const py::tuple& key, T value) {
                 const auto ij = read_int_pair(key);
                 const std::size_t i = python_axis_index(ij.first, A.rows(), "Matrix[]", "row");
                 const std::size_t j = python_axis_index(ij.second, A.cols(), "Matrix[]", "column");
                 A(i, j) = value;
             })
        .def("tolist", &matrix_to_rows<T>, "A plain Python list of rows.")
        .def("flatten", &M::flatten, "Every element, row after row, as a vector.")
        .def("reshape", &M::reshape, py::arg("rows"), py::arg("cols"),
             "Change the shape in place, keeping rows * cols the same.")
        .def("copy", [](const M& A) { return M(A); }, "An independent copy.")
        .def("__copy__", [](const M& A) { return M(A); })
        .def("__deepcopy__", [](const M& A, py::dict) { return M(A); }, py::arg("memo"))

        .def("__repr__",
             [cls_name](const M& A) {
                 return cls_name + "(" + indent_lines(yatrices::to_string(A), cls_name.size() + 1) +
                        ")";
             })
        .def("__str__", [](const M& A) { return yatrices::to_string(A); })

        .def("fill", &M::fill, py::arg("value"), "Set every element to value.")
        .def("scale", &M::scale, py::arg("alpha"), "Multiply every element by alpha.")
        .def("apply",
             [](M& A, const py::function& f) -> M& {
                 return A.apply([&f](T x) { return f(x).template cast<T>(); });
             },
             py::arg("f"), py::return_value_policy::reference_internal,
             "Replace every element x by f(x), in place. Returns the matrix itself.")

        .def("transposed", &M::transposed, "A new matrix with rows and columns swapped.")
        .def_property_readonly("T", &M::transposed, "Same as transposed(), like NumPy's .T.")
        .def("transpose_in_place", &M::transpose_in_place,
             "Swap rows and columns without a copy. Square matrices only.")
        .def("trace", &M::trace, "Sum of the main diagonal. Square matrices only.")
        .def("diagonal", &M::diagonal, py::arg("k") = 0,
             "Diagonal k as a vector: 0 is the main one, k > 0 above it, k < 0 below it.")
        .def("set_diagonal", &M::set_diagonal, py::arg("d"), py::arg("k") = 0,
             "Overwrite diagonal k with the values of d.")

        .def("swap_rows",
             [](M& A, py::ssize_t i, py::ssize_t j) {
                 A.swap_rows(python_axis_index(i, A.rows(), "Matrix.swap_rows", "row"),
                             python_axis_index(j, A.rows(), "Matrix.swap_rows", "row"));
             },
             py::arg("i"), py::arg("j"), "Exchange rows i and j.")
        .def("scale_row",
             [](M& A, py::ssize_t i, T alpha) {
                 A.scale_row(python_axis_index(i, A.rows(), "Matrix.scale_row", "row"), alpha);
             },
             py::arg("i"), py::arg("alpha"), "Multiply row i by alpha.")
        .def("add_row_multiple",
             [](M& A, py::ssize_t target, py::ssize_t source, T alpha) {
                 A.add_row_multiple(
                     python_axis_index(target, A.rows(), "Matrix.add_row_multiple", "row"),
                     python_axis_index(source, A.rows(), "Matrix.add_row_multiple", "row"), alpha);
             },
             py::arg("target"), py::arg("source"), py::arg("alpha"),
             "row[target] += alpha * row[source].")

        .def("sum", &M::sum, "Sum of every element.")
        .def("mean", &M::mean, "Average of every element. Raises EmptyMatrixError if empty.")
        .def("min", &M::min, "Smallest element. Raises EmptyMatrixError if empty.")
        .def("max", &M::max, "Largest element. Raises EmptyMatrixError if empty.")
        .def("max_abs", &M::max_abs, "Largest absolute value. Raises EmptyMatrixError if empty.")
        .def("all_finite", &M::all_finite, "False if any element is NaN or infinite.")
        .def("sum_rows", &M::sum_rows, "One sum per row, as a vector of size rows.")
        .def("sum_cols", &M::sum_cols, "One sum per column, as a vector of size cols.")
        .def("mean_rows", &M::mean_rows, "One mean per row, as a vector of size rows.")
        .def("mean_cols", &M::mean_cols, "One mean per column, as a vector of size cols.")

        .def("__add__", [](const M& a, const M& b) { return a + b; }, py::is_operator())
        .def("__sub__", [](const M& a, const M& b) { return a - b; }, py::is_operator())
        .def("__neg__", [](const M& a) { return -a; })
        .def("__pos__", [](const M& a) { return M(a); })
        .def("__mul__", [](const M& a, T k) { return a * k; }, py::is_operator())
        .def("__rmul__", [](const M& a, T k) { return k * a; }, py::is_operator())
        .def("__truediv__", [](const M& a, T k) { return a / k; }, py::is_operator())
        .def("__matmul__", [](const M& a, const M& b) { return yatrices::matmul(a, b); },
             py::is_operator())
        .def("__matmul__", [](const M& a, const V& x) { return yatrices::matvec(a, x); },
             py::is_operator())
        .def("__eq__", [](const M& a, const M& b) { return a == b; }, py::is_operator())
        .def("__ne__", [](const M& a, const M& b) { return a != b; }, py::is_operator())
        .def(py::self += py::self)
        .def(py::self -= py::self)
        .def(py::self *= T())
        .def(py::self /= T())

        .def_static("zeros", &M::zeros, py::arg("rows"), py::arg("cols"), "rows x cols zeros.")
        .def_static("ones", &M::ones, py::arg("rows"), py::arg("cols"), "rows x cols ones.")
        .def_static("full", &M::full, py::arg("rows"), py::arg("cols"), py::arg("value"),
                    "rows x cols copies of value.")
        .def_static("identity", &M::identity, py::arg("n"), "The n x n identity matrix.")
        .def_static("diag", &M::diag, py::arg("d"),
                    "Square matrix with d on the main diagonal and zeros elsewhere.")
        .def_static("random", &M::random, py::arg("rows"), py::arg("cols"), py::arg("seed"),
                    py::arg("low") = T{0}, py::arg("high") = T{1},
                    "Uniform numbers in [low, high), reproducible from seed.")

        .def_property_readonly_static("dtype", [dtype](py::object) { return std::string(dtype); })
        .def_property_readonly_static("alignment", [](py::object) { return M::alignment; })
        .def_static("default_tolerance", &yatrices::default_tolerance<T>,
                    "Tolerance used by allclose when none is given.");

    bind_matrix_extras<T>(m, cls);

    m.def("hadamard", [](const M& A, const M& B) { return yatrices::hadamard(A, B); },
          py::arg("A"), py::arg("B"), "Element-wise product: A[i, j] * B[i, j].");
    m.def("matvec", [](const M& A, const V& x) { return yatrices::matvec(A, x); },
          py::arg("A"), py::arg("x"), "A @ x: one dot product per row of A.");
    m.def("matvec_transposed",
          [](const M& A, const V& x) { return yatrices::matvec_transposed(A, x); }, py::arg("A"),
          py::arg("x"), "A.T @ x, without building A.T.");
    m.def("gemv",
          [](T alpha, const M& A, const V& x, T beta, V& y) { yatrices::gemv(alpha, A, x, beta, y); },
          py::arg("alpha"), py::arg("A"), py::arg("x"), py::arg("beta"), py::arg("y"),
          "y = alpha * A @ x + beta * y, in place.");
    m.def("matmul", [](const M& A, const M& B) { return yatrices::matmul(A, B); }, py::arg("A"),
          py::arg("B"), "A @ B, cache-blocked.");
    m.def("matmul_naive", [](const M& A, const M& B) { return yatrices::matmul_naive(A, B); },
          py::arg("A"), py::arg("B"), "A @ B with the textbook triple loop (for comparison).");
    m.def("outer", [](const V& u, const V& v) { return yatrices::outer(u, v); }, py::arg("u"),
          py::arg("v"), "The matrix u v^T, with entries u[i] * v[j].");
    m.def("gram", [](const M& A) { return yatrices::gram(A); }, py::arg("A"),
          "A.T @ A, computing only one triangle of the symmetric result.");
    m.def("matrix_power", [](const M& A, unsigned k) { return yatrices::matrix_power(A, k); },
          py::arg("A"), py::arg("k"), "A to the power k by repeated squaring. A must be square.");
    m.def("add_to_rows", [](M& A, const V& v) { yatrices::add_to_rows(A, v); }, py::arg("A"),
          py::arg("v"), "Add v to every row of A, in place.");
    m.def("subtract_from_rows", [](M& A, const V& v) { yatrices::subtract_from_rows(A, v); },
          py::arg("A"), py::arg("v"), "Subtract v from every row of A, in place.");
    m.def("centre_columns", [](M& A) { return yatrices::centre_columns(A); }, py::arg("A"),
          "Make every column of A average 0, in place. Returns the column means.");
    m.def("allclose",
          [](const M& A, const M& B, T rtol, T atol) { return yatrices::allclose(A, B, rtol, atol); },
          py::arg("x"), py::arg("y"), py::arg("rtol") = yatrices::default_tolerance<T>(),
          py::arg("atol") = yatrices::default_tolerance<T>(),
          "True when both matrices have the same shape and every pair of elements is close.");
}

}

PYBIND11_MODULE(_yatricespy, m) {
    m.doc() = "yatricespy : Python front end of YatricesEngine";

    bind_errors(m);
    bind_mask(m);
    bind_vec<double>(m, "Vec", "float64", "VecView");
    bind_vec<float>(m, "Vecf", "float32", "VecViewf");
    bind_matrix<double>(m, "Matrix", "float64");
    bind_matrix<float>(m, "Matrixf", "float32");

    m.def("approx_equal",
          [](double a, double b, double rtol, double atol) {
              return yatrices::approx_equal(a, b, rtol, atol);
          },
          py::arg("a"), py::arg("b"), py::arg("rtol") = yatrices::default_tolerance<double>(),
          py::arg("atol") = yatrices::default_tolerance<double>(),
          "True when two numbers are approximately equal (never use == on floats).");

    m.def("load_vec_csv", &yatrices::load_vec_csv<double>, py::arg("path"),
          "Read a Vec written by save_csv (one number per line).");
    m.def("load_matrix_csv", &yatrices::load_matrix_csv<double>, py::arg("path"),
          "Read a Matrix written by save_csv (one row per line, commas between numbers).");
    m.def("version", &yatrices::version, "The engine version, like \"0.0.8\".");
    m.attr("__version__") = yatrices::version();
}
