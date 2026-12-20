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

// The canonicalize_value declarations of jaxlib/py_values.h (jax-v0.12.1),
// split out for a WebAssembly (Pyodide) build without IFRT.

#ifndef JAXLIB_CANONICALIZE_VALUE_H_
#define JAXLIB_CANONICALIZE_VALUE_H_

#include <Python.h>

#include <functional>

#include "nanobind/nanobind.h"
#include "jaxlib/config.h"
#include "jaxlib/nb_class_ptr.h"

namespace jax {


// Canonicalizes a Python value. "Canonicalize" means to resolve any ambiguities
// in the JAX type of a Python value, e.g., to pick a particular aval for a
// Python int.
nanobind::object CanonicalizeValue(nanobind::handle x);

// Registers a canonicalization handler for a given Python type.
void RegisterCanonicalizeValueHandler(
    PyObject* type, std::function<nanobind::object(nanobind::handle)> handler);

void InitCanonicalizeValueHandlers();

// Sets the exception raised when unknown value is passed to CanonicalizeValue.
void SetInvalidInputException(nanobind::object exc);
void SetValidDtypes(nanobind::object dtypes);

// Tells the C++ code about the Python types TypedInt, TypedFloat,
// TypedComplex, and TypedNdArray.
void SetTypedIntType(nanobind::object t);
void SetTypedFloatType(nanobind::object t);
void SetTypedComplexType(nanobind::object t);
void SetTypedNdArrayType(nanobind::object t);

bool GetEnableX64();
void SetEnableX64State(nb_class_ptr<Config> config);

}  // namespace jax

#endif  // JAXLIB_CANONICALIZE_VALUE_H_
