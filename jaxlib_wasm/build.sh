#!/bin/bash
# Build _jaxlib_wasm.cpython-314-wasm32-emscripten.so (Pyodide 314) from src/.
# Submodules: pytree, config, utils, weakref_lru_cache, canonicalize.
# Run setup_toolchain.sh once first.
set -euo pipefail
cd "$(dirname "$0")"
source "${WORK:-$PWD/toolchain}/env.sh"
source "$EMSDK/emsdk_env.sh" >/dev/null 2>&1
mkdir -p obj
F="-O2 -fPIC -fwasm-exceptions -sSUPPORT_LONGJMP=wasm -std=c++20 -Isrc -I$PYINC -I$NB/include -I$NB/ext/robin_map/include -I$ABSL/include -I$NPINC -DNDEBUG"
for f in src/jaxlib/*.cc src/xla/python/*.cc src/xla/tsl/python/lib/core/*.cc src/module.cc; do
  em++ $F -c "$f" -o "obj/$(echo "${f#src/}" | tr / _ | sed 's/\.cc$//').o" &
done
em++ ${F/c++20/c++17} -c "$NB/src/nb_combined.cpp" -o obj/nb_combined.o &
wait
em++ -O2 -fwasm-exceptions -sSUPPORT_LONGJMP=wasm -sSIDE_MODULE=1 obj/*.o \
  -Wl,--start-group "$ABSL"/lib/libabsl_*.a -Wl,--end-group \
  -o _jaxlib_wasm.cpython-314-wasm32-emscripten.so
ls -la _jaxlib_wasm.cpython-314-wasm32-emscripten.so
