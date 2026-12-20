// [wasm build] no-op stand-in for tsl::profiler::TraceMe
#pragma once
namespace tsl { namespace profiler {
class TraceMe { public: template <typename... A> explicit TraceMe(A&&...) {} };
}}
