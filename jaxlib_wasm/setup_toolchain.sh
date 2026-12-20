#!/bin/bash
# One-time setup of the toolchain for building _jaxlib_wasm (Pyodide 314.0.8).
# Needs: uv, git, cmake, curl, unzip. Everything goes under $WORK (default ./toolchain).
set -euo pipefail
cd "$(dirname "$0")"
WORK=${WORK:-$PWD/toolchain}
PYODIDE_VERSION=314.0.8
ABSL_COMMIT=${ABSL_COMMIT:-1c3bb78}   # abseil-cpp master as of 2026-12-18 (what the tested .so used)
mkdir -p "$WORK"

# 1. Python 3.14 venv with pyodide-build (cross-build env + patched emsdk) and nanobind
[ -x "$WORK/venv/bin/python" ] || uv venv -q -p 3.14 "$WORK/venv"
uv pip install -q -p "$WORK/venv/bin/python" pyodide-build==0.39.4 nanobind==3.1.0
PYODIDE="$WORK/venv/bin/pyodide"
export PYODIDE_XBUILDENV_PATH="$WORK/xbuildenv"

# 2. Pyodide cross-build env (Python headers) and Emscripten with Pyodide's patches
"$PYODIDE" xbuildenv install --path "$WORK/xbuildenv" \
  --url "https://github.com/pyodide/pyodide/releases/download/$PYODIDE_VERSION/xbuildenv-$PYODIDE_VERSION.tar.bz2"
"$PYODIDE" xbuildenv install-emscripten
EMSDK=$(dirname "$(find "$WORK/xbuildenv" -name emsdk_env.sh | head -1)")
source "$EMSDK/emsdk_env.sh" >/dev/null 2>&1
em++ --version | head -1

# 3. abseil built for wasm with the same exception/longjmp flags as Pyodide
if [ ! -d "$WORK/absl-wasm/lib" ]; then
  [ -d "$WORK/abseil-cpp" ] || git clone -q https://github.com/abseil/abseil-cpp "$WORK/abseil-cpp"
  git -C "$WORK/abseil-cpp" checkout -q "$ABSL_COMMIT"
  emcmake cmake -S "$WORK/abseil-cpp" -B "$WORK/absl-build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=17 -DABSL_PROPAGATE_CXX_STD=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_CXX_FLAGS="-fPIC -fwasm-exceptions -sSUPPORT_LONGJMP=wasm" \
    -DCMAKE_INSTALL_PREFIX="$WORK/absl-wasm" -DBUILD_TESTING=OFF > "$WORK/absl-cmake.log"
  cmake --build "$WORK/absl-build" -j8 > "$WORK/absl-build.log"
  cmake --install "$WORK/absl-build" > /dev/null
fi

# 4. NumPy C headers of Pyodide's own numpy wheel (wasm32 config)
if [ ! -d "$WORK/numpy-include" ]; then
  NPWHL=numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl
  curl -sfL -o "$WORK/$NPWHL" "https://cdn.jsdelivr.net/pyodide/v$PYODIDE_VERSION/full/$NPWHL"
  mkdir -p "$WORK/np" && unzip -qo "$WORK/$NPWHL" 'numpy/_core/include/*' -d "$WORK/np"
  mv "$WORK/np/numpy/_core/include" "$WORK/numpy-include"
fi

cat > "$WORK/env.sh" <<ENV
export EMSDK="$EMSDK"
export PYINC="$(find "$WORK/xbuildenv" -type d -path '*include/python3.14' | head -1)"
export NB="$("$WORK/venv/bin/python" -c 'import nanobind,os;print(os.path.dirname(nanobind.__file__))')"
export ABSL="$WORK/absl-wasm"
export NPINC="$WORK/numpy-include"
ENV
echo "toolchain ready: $WORK/env.sh"
