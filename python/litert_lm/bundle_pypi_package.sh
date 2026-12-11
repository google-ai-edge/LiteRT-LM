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

# This script builds the litert-lm-api Python package into a PyPI-ready
# wheel using Bazelisk, and verifies the built wheel in an isolated environment.

set -ex

# Get the workspace root
WORKSPACE_ROOT=$(bazelisk info workspace)
cd "${WORKSPACE_ROOT}"

# Get the bazel-bin path
BAZEL_BIN=$(bazelisk info bazel-bin)
WHEEL_DIR="${BAZEL_BIN}/python/litert_lm"
rm -rf "${WHEEL_DIR}"

echo "Building wheel using Bazelisk..."
for i in 1 2 3; do
  bazelisk build //python/litert_lm:wheel "$@" && break
  if [[ $i -eq 3 ]]; then
    echo "❌ Bazelisk build failed after 3 attempts."
    exit 1
  fi
  echo "⚠️ Bazelisk build failed. Retrying in 30 seconds (attempt $i/3)..."
  sleep 30
done

TEST_VENV="${WORKSPACE_ROOT}/python/litert_lm/test_venv"

# Skip verification if cross-compiling for Android since we cannot run it on the Linux host
for arg in "$@"; do
  if [[ "${arg}" == "--config=android" ]]; then
    echo "Skipping verification suite because wheel was built for Android."
    exit 0
  fi
  if [[ "${arg}" == "--define=wheel_platform=windows_arm64" ]]; then
    # Skip verification if the Windows ARM64 wheel was packaged on a non-ARM64
    # host (e.g. Windows x86_64), which cannot load ARM64 DLLs. Under x64 Git
    # Bash on a Windows ARM64 device, PROCESSOR_ARCHITECTURE is AMD64 while
    # PROCESSOR_ARCHITEW6432 is ARM64.
    if [[ "${PROCESSOR_ARCHITECTURE:-}" != "ARM64" \
      && "${PROCESSOR_ARCHITEW6432:-}" != "ARM64" ]]; then
      echo "Skipping verification suite because wheel was built for Windows ARM64."
      exit 0
    fi
  fi
done
# Run this Verification Suite isolated inside every target Python version
for PY_VER in "3.11" "3.12" "3.13" "3.14"; do
  echo "------------------------------------------------"
  echo "Setting up temporary virtual environment for Python ${PY_VER}..."
  echo "------------------------------------------------"
  rm -rf "${TEST_VENV}"

  # Force uv to use or download the specific target Python version
  uv venv --python="${PY_VER}" "${TEST_VENV}"

  # Universal Cross-Platform venv Activation & Python binary selection (Windows uses Scripts/, POSIX uses bin/)
  if [[ -d "${TEST_VENV}/Scripts" ]]; then
    source "${TEST_VENV}/Scripts/activate"
    PY_EXE="python"
  else
    source "${TEST_VENV}/bin/activate"
    PY_EXE="python3"
  fi

  echo "Installing the freshly built wheel..."
  uv pip install --no-deps --no-index "${WHEEL_DIR}"/*.whl

  # The wheel is installed with --no-deps, so check the `intel` extra in its
  # metadata directly: it must pin openvino, on Windows x64 only.
  "${PY_EXE}" - "${WHEEL_DIR}"/*.whl <<'EOF'
import re
import sys
import zipfile

for wheel in sys.argv[1:]:
    with zipfile.ZipFile(wheel) as z:
        metadata = next(
            n for n in z.namelist() if n.endswith(".dist-info/METADATA")
        )
        lines = z.read(metadata).decode("utf-8").replace("'", '"').splitlines()
    if "Provides-Extra: intel" not in lines:
        sys.exit(f"{wheel}: missing 'Provides-Extra: intel'")
    reqs = [l for l in lines if l.startswith("Requires-Dist: openvino")]
    if (
        len(reqs) != 1
        or not re.match(r"Requires-Dist: openvino==\d+(\.\d+)+;", reqs[0])
        or 'sys_platform == "win32"' not in reqs[0]
        or 'platform_machine == "AMD64"' not in reqs[0]
        or 'extra == "intel"' not in reqs[0]
    ):
        sys.exit(f"{wheel}: unexpected openvino requirement: {reqs}")
print("intel extra metadata OK")
EOF

  # CRITICAL: We move your Current Working Directory into the isolated venv folder before running!
  # This entirely prevents the classic Python sys.path gotcha where Python accidentally imports your
  # uncompiled ./python/litert_lm Source Code instead of the actual built wheel we just installed.
  cd "${TEST_VENV}"

  # Automatically enable GPU tests if running on an Apple Silicon Mac VM or if Nvidia GPU detected on Linux
  TEST_ARGS=""
  if [[ "$(uname)" == "Darwin" ]]; then
    echo "🍎 macOS detected! Enabling Apple Silicon CPU and GPU tests."
    TEST_ARGS="--test-gpu"
  elif command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
    echo "🎮 Nvidia GPU detected on Linux! Enabling GPU verification suite."
    TEST_ARGS="--test-gpu"
  else
    echo "💻 Running CPU verification suite."
  fi

  # Execute our standalone checked-in verification script directly.
  ${PY_EXE} "${WORKSPACE_ROOT}/python/litert_lm/api_test.py" ${TEST_ARGS}

  # Return to workspace root for next step
  cd "${WORKSPACE_ROOT}"
  deactivate
done

# Clean up temporary scratch folders
rm -rf "${TEST_VENV}"
echo "✨ Verification completed successfully for all Python versions!"
