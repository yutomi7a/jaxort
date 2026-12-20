/* Copyright 2020 The JAX Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// Extracted for a WebAssembly (Pyodide) build: the canonicalize_value part of
// jaxlib/py_values.cc at jax-v0.12.1, lines 94-111, 877-1038 and 1415-1477.
// Only changes: includes trimmed to what this part needs (plus nanobind/stl/string.h,
// which py_values.cc got through other headers), and
// InitCanonicalizeValueHandlers does not register PyArray (no ArrayImpl here).

#include "jaxlib/canonicalize_value.h"

#include <Python.h>

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>

#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/str_cat.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/complex.h"  // IWYU pragma: keep
#include "nanobind/stl/string.h"  // IWYU pragma: keep
#include "nanobind/stl/string_view.h"  // IWYU pragma: keep
#include "jaxlib/config.h"
#include "jaxlib/free_threading.h"
#include "jaxlib/nb_class_ptr.h"
#include "jaxlib/numpy.h"
#include "jaxlib/weak_key_weak_value_cache.h"
#include "xla/python/nb_numpy.h"
#include "xla/tsl/python/lib/core/numpy.h"

namespace nb = nanobind;

namespace jax {

namespace {

nb_class_ptr<Config>& enable_x64_state = *new nb_class_ptr<Config>();

// The TypedInt, TypedFloat, TypedComplex, and TypedNdArray types.
nb::object& typed_int_type = *new nb::object();
nb::object& typed_float_type = *new nb::object();
nb::object& typed_complex_type = *new nb::object();
nb::object& typed_ndarray_type = *new nb::object();
nb::object& invalid_input_exception = *new nb::object();
nb::object& valid_dtypes = *new nb::object();

using CanonicalizeValueHandler = std::function<nb::object(nb::handle)>;

static ft_mutex canonicalize_value_handlers_mutex;

static absl::NoDestructor<
    absl::flat_hash_map<PyObject*, CanonicalizeValueHandler>>
    canonicalize_value_handlers
        ABSL_GUARDED_BY(canonicalize_value_handlers_mutex);

nb::object IdentityHandler(nb::handle x) {
  return nb::borrow<nb::object>(x.ptr());
}

xla::nb_dtype CanonicalizeDtype(xla::nb_dtype dtype) {
  if (GetEnableX64()) {
    return dtype;
  }
  char kind = dtype.kind();
  ssize_t itemsize = dtype.itemsize();
  if (kind == 'i' && itemsize == 8) {
    return NumpyTypes::Get().int32_dtype;
  } else if (kind == 'u' && itemsize == 8) {
    return NumpyTypes::Get().uint32_dtype;
  } else if (kind == 'f' && itemsize == 8) {
    return NumpyTypes::Get().float32_dtype;
  } else if (kind == 'c' && itemsize == 16) {
    return NumpyTypes::Get().complex64_dtype;
  }
  return dtype;
}

nb::object CanonicalizeInt(nb::handle x) {
  if (GetEnableX64()) {
    int64_t val;
    if (!nb::try_cast<int64_t>(x, val)) {
      throw std::overflow_error(absl::StrCat("Python int ",
                                             nb::cast<std::string>(nb::str(x)),
                                             " too large to convert to int64")
                                    .c_str());
    }
    return typed_int_type(x, NumpyTypes::Get().int64_dtype);
  } else {
    int32_t val;
    if (!nb::try_cast<int32_t>(x, val)) {
      throw std::overflow_error(absl::StrCat("Python int ",
                                             nb::cast<std::string>(nb::str(x)),
                                             " too large to convert to int32")
                                    .c_str());
    }
    return typed_int_type(x, NumpyTypes::Get().int32_dtype);
  }
}

nb::object CanonicalizeFloat(nb::handle x) {
  const NumpyTypes& dtypes = NumpyTypes::Get();
  return typed_float_type(
      x, GetEnableX64() ? dtypes.float64_dtype : dtypes.float32_dtype);
}

nb::object CanonicalizeComplex(nb::handle x) {
  const NumpyTypes& dtypes = NumpyTypes::Get();
  return typed_complex_type(
      x, GetEnableX64() ? dtypes.complex128_dtype : dtypes.complex64_dtype);
}

void CheckValidDtype(nb::handle dtype) {
  if (valid_dtypes.ptr() == nullptr) {
    throw std::runtime_error("valid_dtypes is not set");
  }
  int res = PySequence_Contains(valid_dtypes.ptr(), dtype.ptr());
  if (res == -1) {
    throw nb::python_error();
  }
  if (res == 0) {
    std::string msg = absl::StrCat(
        "Dtype ", nb::cast<std::string>(nb::str(dtype)),
        " is not a valid JAX array type. Only arrays of numeric types are "
        "supported by JAX.");
    PyErr_SetString(PyExc_TypeError, msg.c_str());
    throw nb::python_error();
  }
}

nb::object CanonicalizeNumpyArray(nb::handle x) {
  auto array = nb::borrow<xla::nb_numpy_ndarray>(x);
  xla::nb_dtype raw_dtype = array.dtype();
  CheckValidDtype(raw_dtype);
  xla::nb_dtype canonical_dtype = CanonicalizeDtype(raw_dtype);
  if (raw_dtype.ptr() == canonical_dtype.ptr()) {
    return typed_ndarray_type(x);
  }
  Py_INCREF(canonical_dtype.ptr());
  PyObject* casted = PyArray_CastToType(
      reinterpret_cast<PyArrayObject*>(x.ptr()),
      reinterpret_cast<PyArray_Descr*>(canonical_dtype.ptr()),
      /*fortran=*/0);
  if (!casted) {
    throw nb::python_error();
  }
  auto coerced = nb::steal<xla::nb_numpy_ndarray>(casted);
  return typed_ndarray_type(coerced);
}

nb::object CanonicalizeNumpyScalar(nb::handle x) {
  PyArray_Descr* descr = PyArray_DescrFromObject(x.ptr(), nullptr);
  if (!descr) {
    throw nb::python_error();
  }
  xla::nb_dtype raw_dtype =
      nb::steal<xla::nb_dtype>(reinterpret_cast<PyObject*>(descr));
  CheckValidDtype(raw_dtype);
  xla::nb_dtype canonical_dtype = CanonicalizeDtype(raw_dtype);
  if (raw_dtype.ptr() == canonical_dtype.ptr()) {
    return typed_ndarray_type(x);
  }
  Py_INCREF(canonical_dtype.ptr());
  PyObject* coerced_val = PyArray_FromScalar(
      x.ptr(), reinterpret_cast<PyArray_Descr*>(canonical_dtype.ptr()));
  if (!coerced_val) {
    throw nb::python_error();
  }
  auto coerced = nb::steal<xla::nb_numpy_ndarray>(coerced_val);
  return typed_ndarray_type(coerced);
}

}  // namespace

bool GetEnableX64() {
  if (!enable_x64_state.ptr()) {
    throw std::runtime_error("enable_x64_state is not set");
  }
  bool out = nb::cast<bool>(enable_x64_state->Get());
  return out;
}

void SetEnableX64State(nb_class_ptr<Config> config) {
  enable_x64_state = config;
}

void SetTypedIntType(nb::object t) {
  typed_int_type = t;
  RegisterCanonicalizeValueHandler(reinterpret_cast<PyObject*>(&PyLong_Type),
                                   CanonicalizeInt);
  RegisterCanonicalizeValueHandler(t.ptr(), IdentityHandler);
}

void SetTypedFloatType(nb::object t) {
  typed_float_type = t;
  RegisterCanonicalizeValueHandler(reinterpret_cast<PyObject*>(&PyFloat_Type),
                                   CanonicalizeFloat);
  RegisterCanonicalizeValueHandler(t.ptr(), IdentityHandler);
}

void SetTypedComplexType(nb::object t) {
  typed_complex_type = t;
  RegisterCanonicalizeValueHandler(reinterpret_cast<PyObject*>(&PyComplex_Type),
                                   CanonicalizeComplex);
  RegisterCanonicalizeValueHandler(t.ptr(), IdentityHandler);
}

void SetTypedNdArrayType(nb::object t) {
  typed_ndarray_type = t;
  auto cache = WeakKeyWeakValueCache::Create(CanonicalizeNumpyArray);
  RegisterCanonicalizeValueHandler(reinterpret_cast<PyObject*>(&PyArray_Type),
                                   [cache](nb::handle x) -> nb::object {
                                     return cache->Call(cache.ptr(), x);
                                   });
  RegisterCanonicalizeValueHandler(t.ptr(), IdentityHandler);
  RegisterCanonicalizeValueHandler(NumpyTypes::Get().numpy_generic.ptr(),
                                   CanonicalizeNumpyScalar);
}

void InitCanonicalizeValueHandlers() {
  RegisterCanonicalizeValueHandler(reinterpret_cast<PyObject*>(&PyBool_Type),
                                   IdentityHandler);
}

void RegisterCanonicalizeValueHandler(
    PyObject* type, std::function<nb::object(nb::handle)> handler) {
  ft_lock_guard lock(canonicalize_value_handlers_mutex);
  auto& handlers = *canonicalize_value_handlers;
  handlers[type] = std::move(handler);
}

void SetInvalidInputException(nb::object exc) { invalid_input_exception = exc; }

void SetValidDtypes(nb::object dtypes) { valid_dtypes = dtypes; }

nb::object CanonicalizeValue(nb::handle x) {
  CanonicalizeValueHandler handler;
  PyObject* typ = reinterpret_cast<PyObject*>(x.type().ptr());
  {
    ft_lock_guard lock(canonicalize_value_handlers_mutex);
    auto& handlers = *canonicalize_value_handlers;

    // 1. Direct lookup
    auto it = handlers.find(typ);
    if (it != handlers.end()) {
      handler = it->second;
    } else {
      // 2. MRO walk
      PyTypeObject* type = reinterpret_cast<PyTypeObject*>(typ);
      PyObject* mro = type->tp_mro;
      if (mro != nullptr) {
        Py_ssize_t n = PyTuple_GET_SIZE(mro);
        for (Py_ssize_t i = 0; i < n; ++i) {
          PyObject* base = PyTuple_GET_ITEM(mro, i);
          it = handlers.find(base);
          if (it != handlers.end()) {
            handler = it->second;
            handlers[typ] = handler;
            break;
          }
        }
      }
    }
  }

  if (handler) {
    return handler(x);
  }

  // 3. Check __jax_array__
  if (nb::hasattr(x, "__jax_array__")) {
    throw nb::value_error(
        "Triggering __jax_array__() during abstractification is no longer"
        " supported. To avoid this error, either explicitly convert your object"
        " using jax.numpy.array(), or register your object as a pytree.");
  }

  // 4. Error
  if (invalid_input_exception.ptr() == nullptr) {
    throw std::runtime_error("invalid_input_exception not initialized");
  }
  std::string msg = absl::StrCat(
      "Argument '", nb::cast<std::string>(nb::str(x)), "' of type ",
      nb::cast<std::string>(nb::str(x.type())), " is not a valid JAX type.");
  PyErr_SetString(invalid_input_exception.ptr(), msg.c_str());
  throw nb::python_error();
}

}  // namespace jax
