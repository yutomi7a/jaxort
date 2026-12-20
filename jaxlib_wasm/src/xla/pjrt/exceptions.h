// [wasm build] minimal stand-in for xla/pjrt/exceptions.h
#pragma once
#include <stdexcept>
#include <string>
namespace xla {
class XlaRuntimeError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};
}  // namespace xla
