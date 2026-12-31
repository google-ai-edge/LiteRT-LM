#!/bin/bash
# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# The shared library of the C API, as it is linked for the Python package
# (without --whole-archive, with --gc-sections, a version script and
# --strip-all), registers the executors of this package when it is loaded:
# an engine that a program creates through the C API alone gets its executor
# from the creator of the package, and gets the stock executor when the
# environment turns the package off.
#
# Arguments: the probe, the shared library, and a model file.

set -u

readonly PROBE="$1"
readonly LIBRARY="$2"
readonly MODEL="$3"
readonly OUT="${TEST_TMPDIR}"

readonly HOST_LINE="NVIDIA prefill host: running the stock executor with the \
prefill options of the environment."

failures=0

fail() {
  echo "FAILED: $*" >&2
  failures=$((failures + 1))
}

# Runs the probe as the run $1 on the backend $2, with the variables of this
# package that follow in its environment and no others of them. Keeps its
# exit status, its stdout and its stderr.
run_probe() {
  local -r name="$1"
  local -r backend="$2"
  shift 2
  env -u LITERT_NVIDIA_MTP_TEST_BACKEND \
    -u LITERT_NVIDIA_SPECULATIVE_BACKEND \
    -u LITERT_NVIDIA_FAST_EMBEDDINGS \
    -u LITERT_NVIDIA_EXECUTOR_SLOTS \
    "$@" "${PROBE}" "${LIBRARY}" "${MODEL}" "${backend}" \
    > "${OUT}/${name}.stdout" 2> "${OUT}/${name}.stderr"
  echo "$?" > "${OUT}/${name}.status"
  echo "Run ${name} (${backend}, $*): exit status $(cat "${OUT}/${name}.status")"
}

status_of() {
  cat "${OUT}/$1.status"
}

# Whether the stderr of the run $1 has a line that contains $2.
logged() {
  grep -q -F -- "$2" "${OUT}/$1.stderr"
}

# 1. The CPU route of the tests: the library registered the creator when it
# was loaded, and the engine got its executor from it.
run_probe cpu_on cpu LITERT_NVIDIA_MTP_TEST_BACKEND=cpu
[[ "$(status_of cpu_on)" == "0" ]] || fail "The run on the CPU failed."
[[ -s "${OUT}/cpu_on.stdout" ]] || fail "The run on the CPU printed no text."
logged cpu_on "${HOST_LINE}" ||
  fail "The library did not create the executor of this package: no line" \
    "'${HOST_LINE}'."

# 2. The same with the package turned off: the stock run, with the same text.
run_probe cpu_off cpu LITERT_NVIDIA_MTP_TEST_BACKEND=cpu \
  LITERT_NVIDIA_SPECULATIVE_BACKEND=0
[[ "$(status_of cpu_off)" == "0" ]] ||
  fail "The run on the CPU with the package off failed."
for line in "NVIDIA prefill host" "NVIDIA fast embeddings"; do
  if logged cpu_off "${line}"; then
    fail "The run with the package off logged '${line}'."
  fi
done
cmp "${OUT}/cpu_on.stdout" "${OUT}/cpu_off.stdout" ||
  fail "The text differs with the package off."

# 3. and 4. An NPU run without NVIDIA's dispatch library next to the model is
# the stock run, whatever that does on this machine.
run_probe npu_on npu
run_probe npu_off npu LITERT_NVIDIA_SPECULATIVE_BACKEND=0
[[ "$(status_of npu_on)" == "$(status_of npu_off)" ]] ||
  fail "The NPU run exits with $(status_of npu_on), and with" \
    "$(status_of npu_off) with the package off."
cmp "${OUT}/npu_on.stdout" "${OUT}/npu_off.stdout" ||
  fail "The text of the NPU run differs with the package off."
for line in "NVIDIA prefill host" "NVIDIA fast embeddings" \
  "NVIDIA speculative backend"; do
  if logged npu_on "${line}"; then
    fail "The NPU run of another vendor logged '${line}'."
  fi
done

if ((failures > 0)); then
  for name in cpu_on cpu_off npu_on npu_off; do
    echo "--- The end of the stderr of the run ${name}:" >&2
    tail -n 40 "${OUT}/${name}.stderr" >&2
  done
  echo "${failures} check(s) failed." >&2
  exit 1
fi
echo "PASS"
