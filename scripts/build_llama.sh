#!/usr/bin/env bash
# Build llama.cpp with CUDA for Jetson Orin (compute capability 8.7).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/logs/llama-build.log"
mkdir -p "$ROOT/logs" "$ROOT/third_party" "$ROOT/.venv"
exec > >(tee -a "$LOG") 2>&1
echo "BUILD_START $(date -Is)"

if [ ! -x "$ROOT/.venv/bin/python" ]; then
  python3 -m venv "$ROOT/.venv"
fi
# cmake/ninja first so the compile does not wait on the scientific stack.
"$ROOT/.venv/bin/pip" install --upgrade pip
"$ROOT/.venv/bin/pip" install cmake ninja
"$ROOT/.venv/bin/pip" install -r "$ROOT/requirements.txt"

export PATH="$ROOT/.venv/bin:/usr/local/cuda/bin:${PATH}"
export CUDA_HOME=/usr/local/cuda
export CUDACXX=/usr/local/cuda/bin/nvcc

# JetPack ships libcublas.so.13 without the unversioned libcublas.so from
# libcublas-dev. CMake's CUDA::cublas target requires that linker name.
LINKDIR="$ROOT/third_party/cuda-lib-links"
python3 - "$LINKDIR" << 'PY'
import os, sys
src = "/usr/local/cuda/targets/sbsa-linux/lib"
dst = sys.argv[1]
os.makedirs(dst, exist_ok=True)
names = set(os.listdir(src))
chosen = {}
for name in names:
    if ".so." not in name:
        continue
    base = name.split(".so.")[0] + ".so"
    if base in names:
        continue
    previous = chosen.get(base)
    if previous is None or len(name) < len(previous):
        chosen[base] = name
for base, name in sorted(chosen.items()):
    link = os.path.join(dst, base)
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.join(src, name), link)
print(f"cuda linker names: {len(chosen)} in {dst}")
PY
export CMAKE_LIBRARY_PATH="$LINKDIR${CMAKE_LIBRARY_PATH:+:$CMAKE_LIBRARY_PATH}"

# The installed JetPack libcublas package has the shared library and not the
# development headers. cublas_v2.h comes from libcublas-dev, which is not
# installed. Extract only the headers from the matching arm64 package.
HEADER_ROOT="$ROOT/third_party/cuda-headers"
DEB="$ROOT/third_party/debs/libcublas-dev-13-2_13.4.1.3-1_arm64.deb"
DEB_URL="https://repo.download.nvidia.com/jetson/common/pool/main/libc/libcublas/libcublas-dev-13-2_13.4.1.3-1_arm64.deb"
if ! find "$HEADER_ROOT" -name cublas_v2.h -print -quit 2>/dev/null | grep -q .; then
  mkdir -p "$(dirname "$DEB")" "$HEADER_ROOT"
  echo "Fetching libcublas-dev 13.4.1.3 headers"
  curl --http1.1 -L --fail --retry 10 --retry-all-errors --retry-delay 5 -C - -o "$DEB" "$DEB_URL"
  dpkg-deb --fsys-tarfile "$DEB" | tar -x -C "$HEADER_ROOT" --wildcards '*/include/*'
fi
# nvml.h is in cuda-nvml-dev. The Jetson runtime package does not ship it.
NVML_DEB="$ROOT/third_party/debs/cuda-nvml-dev-13-2_13.2.86-1_arm64.deb"
NVML_URL="https://repo.download.nvidia.com/jetson/common/pool/main/c/cuda-nvml-dev/cuda-nvml-dev-13-2_13.2.86-1_arm64.deb"
if ! find "$HEADER_ROOT" /usr/local/cuda/include /usr/include -name nvml.h -print -quit 2>/dev/null | grep -q .; then
  mkdir -p "$(dirname "$NVML_DEB")" "$HEADER_ROOT"
  echo "Fetching cuda-nvml-dev 13.2.86 headers"
  curl --http1.1 -L --fail --retry 10 --retry-all-errors --retry-delay 5 -C - -o "$NVML_DEB" "$NVML_URL"
  dpkg-deb --fsys-tarfile "$NVML_DEB" | tar -x -C "$HEADER_ROOT" --wildcards '*/include/*'
fi
INCLUDES=()
while IFS= read -r header; do
  dir="$(dirname "$header")"
  case " ${INCLUDES[*]} " in
    *" $dir "*) ;;
    *) INCLUDES+=("$dir") ;;
  esac
done < <(find "$HEADER_ROOT" /usr/local/cuda/include \( -name cublas_v2.h -o -name nvml.h \) -print 2>/dev/null)
if [ "${#INCLUDES[@]}" -eq 0 ]; then
  echo "No CUDA development headers found" >&2
  exit 1
fi
printf 'CUDA include: %s\n' "${INCLUDES[@]}"
INCLUDE_FLAGS=()
for dir in "${INCLUDES[@]}"; do
  INCLUDE_FLAGS+=("-I${dir}")
  export CPLUS_INCLUDE_PATH="${dir}${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
  export C_INCLUDE_PATH="${dir}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
done
CUDA_INCLUDE_FLAGS="${INCLUDE_FLAGS[*]}"

SRC="$ROOT/third_party/llama.cpp"
if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$SRC"
fi
git -C "$SRC" rev-parse HEAD | tee "$ROOT/configs/llama_cpp_commit.txt"
git -C "$SRC" log -1 --format='%H %s' 

EXTRA=()
if grep -Rqs "GGML_CUDA_NO_VMM" "$SRC/CMakeLists.txt" "$SRC/ggml" 2>/dev/null; then
  EXTRA+=(-DGGML_CUDA_NO_VMM=ON)
  echo "Jetson flag: GGML_CUDA_NO_VMM=ON"
fi

cmake -S "$SRC" -B "$SRC/build" \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF \
  -DLLAMA_CURL=OFF \
  -DCMAKE_LIBRARY_PATH="$LINKDIR" \
  -DCMAKE_CUDA_FLAGS="${CUDA_INCLUDE_FLAGS}" \
  -DCMAKE_CXX_FLAGS="${CUDA_INCLUDE_FLAGS}" \
  "${EXTRA[@]}"

nice -n 10 cmake --build "$SRC/build" -j 2 --target llama-server llama-cli
test -x "$SRC/build/bin/llama-server"
"$SRC/build/bin/llama-server" --version || true
echo "BUILD_DONE $(date -Is)"
