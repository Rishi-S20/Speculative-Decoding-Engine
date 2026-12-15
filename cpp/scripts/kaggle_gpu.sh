#!/usr/bin/env bash
# One GPU session, everything at once: build the CUDA backend, run every CUDA
# correctness test, profile one forward pass by number of rows, then
# benchmark chain vs tree drafting on the GPU.
#
# Made for a free Kaggle notebook (Settings: Accelerator "GPU T4 x2",
# Internet on), but works on any Linux box with an NVIDIA GPU. In a notebook
# cell:
#
#   !git clone --depth 1 https://github.com/Rishi-S20/Speculative-Decoding-Engine
#   !bash Speculative-Decoding-Engine/cpp/scripts/kaggle_gpu.sh
#
# (add `-b <branch>` to the clone to test a branch before it is merged).
#
# Takes about 30-45 minutes on a T4, most of it downloading the models and
# benchmarking. Everything lands in $OUT (default /kaggle/working/gpu_results,
# which Kaggle keeps after the session ends): summary.md first, then the test
# log, JUnit XML, and benchmark JSON and tables. Download gpu_results.tar.gz.
#
# Knobs (environment variables):
#   OUT                 where results go
#   SPECDEC_MODELS_DIR  where models are downloaded (default /tmp/models)
#   DTYPES              weight types to benchmark (default "f32 f16" before
#                       Ampere, as on the T4; "f32 bf16" from Ampere on)
#   CONFIGS             specdec_bench configs (default: chains and trees below)
#   MAX_NEW             tokens per benchmark prompt (default 128)
#   PROFILE_ROWS        row counts for the per-pass profile (default 1,2,4,5,9,16,33)
#   SKIP_TESTS=1 / SKIP_PROFILE=1 / SKIP_BENCH=1   skip a stage
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cpp="$(dirname "$here")"
repo="$(dirname "$cpp")"
if [[ -d /kaggle/working ]]; then default_out=/kaggle/working/gpu_results; else default_out="$repo/gpu_results"; fi
OUT="${OUT:-$default_out}"
export SPECDEC_MODELS_DIR="${SPECDEC_MODELS_DIR:-/tmp/models}"
# model:G is a chain of G drafts; tree:DxWxB is depth x width x branch, and
# tree:4x1x1 is a chain run through the tree code (its cost vs model:4 is the
# tree machinery's overhead).
CONFIGS="${CONFIGS:-baseline,model:4,model:6,model:8,tree:4x1x1,tree:4x2x2,tree:6x2x2,tree:4x3x3,tree:6x4x4,tree:8x4x4}"
MAX_NEW="${MAX_NEW:-128}"
build="$cpp/build-gpu"
mkdir -p "$OUT"
summary="$OUT/summary.md"
: > "$summary"

log() { echo -e "\n==== $*" | tee -a "$OUT/run.log"; }
note() { echo "$*" | tee -a "$summary"; }
fail() { echo "error: $*" >&2; note "**Stopped:** $*"; exit 1; }

note "# GPU run: $(date -u '+%Y-%m-%d %H:%M UTC')"
note ""
note "Commit \`$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo unknown)\` on branch \`$(git -C "$repo" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)\`."

# ---------------------------------------------------------------- GPU
log "GPU"
command -v nvidia-smi >/dev/null || fail "no nvidia-smi: this machine has no NVIDIA GPU (on Kaggle, set Accelerator to GPU T4 x2)"
nvidia-smi | tee "$OUT/nvidia-smi.txt"
gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
compute_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')"
arch="${compute_cap/./}"
driver_cuda="$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*$' || true)"
note "GPU: $gpu_name (compute capability $compute_cap), driver supports CUDA ${driver_cuda:-?}."
[[ "$arch" =~ ^[0-9]+$ ]] || fail "could not read the GPU's compute capability (got '$compute_cap')"
if (( arch < 75 )); then
  note "Note: compute capability below 7.5 (e.g. Kaggle's P100): cuBLAS has no bf16 GEMM there, so bf16 tests skip and bf16 benchmarks fail. Pick GPU T4 x2 if you can."
fi
# 16-bit weights: bf16 has tensor cores only from Ampere (sm_80) on; before
# that (T4, V100) f16 is the fast 16-bit type.
if (( arch >= 80 )); then DTYPES="${DTYPES:-f32 bf16}"; else DTYPES="${DTYPES:-f32 f16}"; fi
PROFILE_ROWS="${PROFILE_ROWS:-1,2,4,5,9,16,33}"

# ---------------------------------------------------------------- toolchain
log "Toolchain"
# nvcc 12+ is needed (the code is C++20). Kaggle's GPU image ships one in
# /usr/local/cuda; otherwise install one with conda.
export PATH="/usr/local/cuda/bin:$PATH"
nvcc_major() { nvcc --version 2>/dev/null | grep -o 'release [0-9]*' | grep -o '[0-9]*$'; }
if [[ -z "$(nvcc_major)" || "$(nvcc_major)" -lt 12 ]]; then
  conda_bin="$(command -v mamba || command -v conda || true)"
  [[ -n "$conda_bin" ]] || fail "no CUDA 12 nvcc and no conda to install one"
  want="${driver_cuda:-12.4}"
  echo "installing the CUDA $want compiler with $conda_bin"
  "$conda_bin" create -y -q -p /tmp/cuda -c conda-forge "cuda-version=$want" cuda-nvcc cuda-cudart-dev libcublas-dev \
    >> "$OUT/run.log" 2>&1 || fail "conda could not install the CUDA toolkit (see run.log)"
  export PATH="/tmp/cuda/bin:$PATH" CUDAToolkit_ROOT=/tmp/cuda
fi
cmake_ok() { command -v cmake >/dev/null && cmake --version | head -1 | awk '{split($3, v, "."); exit !(v[1] > 3 || (v[1] == 3 && v[2] >= 20))}'; }
if ! cmake_ok; then
  echo "installing a recent cmake with pip"
  pip install -q cmake >> "$OUT/run.log" 2>&1 || fail "pip could not install cmake"
  hash -r
fi
nvcc --version | tail -2
cmake --version | head -1
note "Toolchain: $(nvcc --version | grep -o 'release [0-9.]*'), $(cmake --version | head -1), $(g++ --version | head -1)."

# ---------------------------------------------------------------- build
log "Build (CUDA arch $arch)"
# GoogleTest is downloaded by CMake if it isn't installed; OpenBLAS is
# optional (only the CPU reference in the tests uses it).
cmake -S "$cpp" -B "$build" -DCMAKE_BUILD_TYPE=Release -DSPECDEC_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" \
  ${CUDAToolkit_ROOT:+-DCUDAToolkit_ROOT=$CUDAToolkit_ROOT} > "$OUT/build.log" 2>&1 \
  || { tail -30 "$OUT/build.log"; fail "cmake configure failed (see build.log)"; }
cmake --build "$build" -j "$(nproc)" >> "$OUT/build.log" 2>&1 \
  || { grep -E 'error' "$OUT/build.log" | head -30; fail "build failed (see build.log)"; }
echo "built"

# ---------------------------------------------------------------- models
log "Models -> $SPECDEC_MODELS_DIR"
bash "$here/download_models.sh" "$SPECDEC_MODELS_DIR" >> "$OUT/run.log" 2>&1 || fail "model download failed (is Internet on?)"
draft="$SPECDEC_MODELS_DIR/Qwen2.5-0.5B-Instruct"
target="$SPECDEC_MODELS_DIR/Qwen2.5-1.5B-Instruct"

# ---------------------------------------------------------------- tests
tests_status="skipped"
if [[ "${SKIP_TESTS:-0}" != 1 ]]; then
  log "CUDA correctness tests (GPU vs CPU reference vs transformers)"
  # Cuda.* is the GPU suite in test_cuda.cpp; Cuda/TreeBackend.* runs the tree
  # tests of test_tree_backends.cpp on the GPU. The CPU unit tests run too
  # (quickly) as a sanity check of this build; the slow real-model CPU
  # reference tests (Qwen/*, ReferenceSpeculative*) are left out: they don't
  # touch the GPU, and they passed when each roadmap step was built.
  "$build/specdec_tests" --gtest_filter='-Qwen/*:ReferenceSpeculative*:Cuda*' --gtest_brief=1 \
    > "$OUT/tests_cpu.log" 2>&1
  cpu_rc=$?
  "$build/specdec_tests" --gtest_filter='Cuda*' --gtest_output="xml:$OUT/tests_cuda.xml" 2>&1 | tee "$OUT/tests_cuda.log"
  cuda_rc=${PIPESTATUS[0]}
  ran="$(grep -c '^\[       OK \]' "$OUT/tests_cuda.log")"
  failed="$(grep '^\[  FAILED  \].*(' "$OUT/tests_cuda.log" | sed 's/^\[  FAILED  \] /- /; s/ (.*//')"
  skipped="$(grep -c '^\[  SKIPPED \].*(' "$OUT/tests_cuda.log")"
  if (( cuda_rc == 0 && skipped == 0 )); then tests_status="all $ran CUDA tests passed"
  elif (( cuda_rc == 0 )); then tests_status="$ran CUDA tests passed, $skipped skipped"
  else tests_status="CUDA TESTS FAILED"; fi
  (( cpu_rc == 0 )) || tests_status="$tests_status; CPU unit tests FAILED (see tests_cpu.log)"
  note ""
  note "## Tests"
  note ""
  note "$tests_status."
  if [[ -n "$failed" ]]; then
    note ""; note "Failed:"; note "$failed"
    # GoogleTest's assertion messages, so the summary alone shows what was off.
    note ""; note '```'
    awk '/: Failure$/ {on = 1} /^\[/ {on = 0} on' "$OUT/tests_cuda.log" | sed 's|^/.*/cpp/|cpp/|' | head -60 \
      | tee -a "$summary" >/dev/null
    note '```'
  fi
  # The tests print speeds, diffs and per-shape tokens/round; keep them.
  if grep -q '^  ' "$OUT/tests_cuda.log"; then
    note ""; note '```'; grep '^  ' "$OUT/tests_cuda.log" | tee -a "$summary" >/dev/null; note '```'
  fi
fi

# ---------------------------------------------------------------- profile
if [[ "${SKIP_PROFILE:-0}" != 1 ]]; then
  log "Profile: cost of one forward pass by number of rows"
  # Rows 5 and 9 are the verification passes of model:4 and model:8; 9 and 33
  # are the target passes of tree:4x2x2 and tree:8x4x4 (nodes + 1). All three
  # weight types, so the table shows the bf16 slow path where there is one.
  "$build/specdec_profile" --models "$draft,$target" --device cuda --dtypes f32,f16,bf16 \
    --rows "$PROFILE_ROWS" > "$OUT/profile.md" 2> "$OUT/profile.log"
  rc=$?
  note ""
  note "## Profile: one forward pass by number of rows"
  note ""
  note "Milliseconds per pass after a 256-token context; × first = multiple of a 1-token decode step. Flat is ideal (memory-bound); climbing means compute-bound or a slow kernel path."
  note ""
  if (( rc == 0 )); then cat "$OUT/profile.md" | tee -a "$summary"; else note "Failed: $(tail -1 "$OUT/profile.log")"; fi
fi

# ---------------------------------------------------------------- benchmarks
if [[ "${SKIP_BENCH:-0}" != 1 ]]; then
  note ""
  note "## Benchmarks: chain vs tree drafting"
  note ""
  note "Draft Qwen2.5-0.5B, target Qwen2.5-1.5B, greedy, $MAX_NEW new tokens per prompt, prompts from cpp/bench/prompts.json."
  for dtype in $DTYPES; do
    log "Benchmark, $dtype weights"
    "$build/specdec_bench" --device cuda --dtype "$dtype" --draft "$draft" --target "$target" \
      --prompts "$cpp/bench/prompts.json" --max-new "$MAX_NEW" --configs "$CONFIGS" \
      --out "$OUT/bench_cuda_$dtype.json" > "$OUT/bench_cuda_$dtype.md" 2> "$OUT/bench_cuda_$dtype.log"
    rc=$?
    note ""
    note "### $dtype weights"
    note ""
    if (( rc == 0 )); then
      cat "$OUT/bench_cuda_$dtype.md" | sed '/^$/d' >> "$summary"
      cat "$OUT/bench_cuda_$dtype.md"
      grep -q 'OUTPUT DIFFERS' "$OUT/bench_cuda_$dtype.log" && \
        note "" && note "Some runs differ from the baseline output (see bench_cuda_$dtype.log). In f32 that is a bug; in 16-bit it can be a near-tie."
    else
      note "Failed: $(tail -1 "$OUT/bench_cuda_$dtype.log")"
    fi
  done
fi

# ---------------------------------------------------------------- pack up
log "Done"
tar -czf "$(dirname "$OUT")/gpu_results.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo
cat "$summary"
echo
echo "Results: $OUT (and $(dirname "$OUT")/gpu_results.tar.gz)"
[[ "$tests_status" != *FAILED* ]]  # exit status: non-zero if any test failed
