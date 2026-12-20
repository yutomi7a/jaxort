// [wasm build] one Pyodide extension holding jaxlib's pure-host submodules.
// The bindings in BuildCanonicalizeSubmodule are copied from jaxlib/jax.cc and jaxlib/jax_jit.cc
// (Copyright The JAX Authors, Apache License 2.0; see ../LICENSE).
#include "nanobind/nanobind.h"
#include "jaxlib/canonicalize_value.h"
#include "jaxlib/config.h"
#include "jaxlib/nb_class_ptr.h"
#include "jaxlib/pytree.h"
#include "xla/tsl/python/lib/core/numpy.h"

namespace nb = nanobind;

void BuildUtilsWasm(nanobind::module_& m);
void BuildWeakrefLruCacheWasm(nanobind::module_& m);
namespace jax {
void BuildPrettyPrinterWasm(nanobind::module_& m);
}  // namespace jax

// The canonicalize_value bindings of jaxlib/jax.cc (_jax module) and the
// set_enable_x64_state binding of jaxlib/jax_jit.cc, copied as they are.
static void BuildCanonicalizeSubmodule(nb::module_& m) {
  using namespace jax;
  m.def("set_typed_int_type", &SetTypedIntType);
  m.def("set_typed_float_type", &SetTypedFloatType);
  m.def("set_typed_complex_type", &SetTypedComplexType);
  m.def("set_typed_ndarray_type", &SetTypedNdArrayType);
  m.def("set_invalid_input_exception", &SetInvalidInputException);
  m.def("set_valid_dtypes", &SetValidDtypes);
  m.def(
      "register_canonicalize_value_handler",
      [](nb::object type, nb::object handler) {
        if (handler.is_none()) {
          RegisterCanonicalizeValueHandler(
              type.ptr(),
              [](nb::handle x) { return nb::borrow<nb::object>(x.ptr()); });
        } else {
          RegisterCanonicalizeValueHandler(
              type.ptr(),
              [handler](nb::handle x) { return handler(x); });
        }
      },
      "Registers a handler for canonicalizing a value of a specific type. "
      "If handler is None, registers an identity handler.",
      nb::arg("type"), nb::arg("handler").none());
  m.def("canonicalize_value", &CanonicalizeValue,
        nb::sig("def canonicalize_value(arg: Any, /) -> Any"));
  m.def(
      "set_enable_x64_state",
      [](nb_class_ptr<Config> config) { SetEnableX64State(config); },
      nb::sig("def set_enable_x64_state(config: _Config) -> None"));
  InitCanonicalizeValueHandlers();
}

NB_MODULE(_jaxlib_wasm, m) {
  tsl::ImportNumpy();
  jax::BuildPytreeSubmodule(m);
  jax::BuildConfigSubmodule(m);
  nanobind::module_ u = m.def_submodule("utils");
  BuildUtilsWasm(u);
  nanobind::module_ w = m.def_submodule("weakref_lru_cache");
  BuildWeakrefLruCacheWasm(w);
  nanobind::module_ p = m.def_submodule("pretty_printer");
  jax::BuildPrettyPrinterWasm(p);
  nanobind::module_ c = m.def_submodule("canonicalize");
  BuildCanonicalizeSubmodule(c);
}
