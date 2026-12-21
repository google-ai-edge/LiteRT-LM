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

# This script builds the litert-lm CLI Python package into a PyPI-ready
# wheel using Bazelisk, and verifies the built wheel in an isolated environment.

set -ex

# Get the workspace root
WORKSPACE_ROOT=$(bazelisk info workspace)
cd "${WORKSPACE_ROOT}"

# Get the bazel-bin path
BAZEL_BIN=$(bazelisk info bazel-bin)
WHEEL_DIR="${BAZEL_BIN}/python/litert_lm_cli"
rm -rf "${WHEEL_DIR}"

# Determine version early
LITERT_LM_VERSION=$(grep "^VERSION =" version.bzl | cut -d'"' -f2)
TODAY_DATE=$(TZ='America/Los_Angeles' date +%Y%m%d)

# Determine the build/release mode
IS_STABLE_RELEASE=false
if [[ "${PUBLISH_STABLE_RELEASE}" == "1" ]]; then
  IS_STABLE_RELEASE=true
fi

IS_STAGE_RELEASE=false
if [[ "${STAGE_ARTIFACTS_WITH_INTERNAL_SYMBOLS}" == "1" && "${KOKORO_JOB_TYPE:-}" == "RELEASE" ]]; then
  IS_STAGE_RELEASE=true
fi

IS_NIGHTLY_RELEASE=false
if [[ "${PUBLISH_NIGHTLY}" == "1" ]]; then
  IS_NIGHTLY_RELEASE=true
fi

# Set configurations based on mode
# Staging release should behave exactly like stable release (no fallback, stable wheels),
# but it won't be uploaded to PyPI (handled in build.sh).
# All LiteRT-LM wheels (API for every platform, CLI, and Builder) are stored in
# one folder per build:
#   nightly: gs://litert-lm-python/nightly_wheels/<YYYYMMDD>/
#   stable:  gs://litert-lm-python/stable_wheels/<VERSION>/
if [[ "${IS_STABLE_RELEASE}" == "true" || "${IS_STAGE_RELEASE}" == "true" ]]; then
  echo "Mode: Stable Release or Staging Release (Strict)"
  WHEELS_GCS_DIR="gs://litert-lm-python/stable_wheels/${LITERT_LM_VERSION}"
  API_PREFIX="litert_lm_api"
  BUILDER_PREFIX="litert_lm_builder"
  EXPECTED_VERSION="${LITERT_LM_VERSION}"
  ALLOW_FALLBACK=false
  EXTRA_BAZEL_ARGS=""
elif [[ "${IS_NIGHTLY_RELEASE}" == "true" ]]; then
  echo "Mode: Nightly Release (Strict)"
  WHEELS_GCS_DIR="gs://litert-lm-python/nightly_wheels/${TODAY_DATE}"
  API_PREFIX="litert_lm_api_nightly"
  BUILDER_PREFIX="litert_lm_builder_nightly"
  EXPECTED_VERSION="${LITERT_LM_VERSION}.dev${TODAY_DATE}"
  ALLOW_FALLBACK=false
  EXTRA_BAZEL_ARGS="--define=DEV_BUILD=1 --define=DEV_VERSION=${TODAY_DATE}"
else
  echo "Mode: Presubmit or Local Developer Build (Fallback Allowed)"
  # Search every nightly date folder so the fallback can pick the latest wheel.
  WHEELS_GCS_DIR="gs://litert-lm-python/nightly_wheels/*"
  API_PREFIX="litert_lm_api_nightly"
  BUILDER_PREFIX="litert_lm_builder_nightly"
  EXPECTED_VERSION="${LITERT_LM_VERSION}.dev${TODAY_DATE}"
  ALLOW_FALLBACK=true
  EXTRA_BAZEL_ARGS="--define=DEV_BUILD=1 --define=DEV_VERSION=${TODAY_DATE}"
fi

# The wheel folders hold the API wheels for every platform next to the CLI and
# Builder wheels. This CLI build runs on macOS, so only pick up the macOS API
# wheel.
API_WHEEL_SUFFIX="macosx*.whl"

API_WHEELS_DIR="${WORKSPACE_ROOT}/api_wheels"
rm -rf "${API_WHEELS_DIR}"
mkdir -p "${API_WHEELS_DIR}"

# Check if wheels were pre-fetched by Kokoro via gfile_resources into KOKORO_GFILE_DIR
if [[ -n "${KOKORO_GFILE_DIR:-}" ]]; then
  echo "Checking KOKORO_GFILE_DIR (${KOKORO_GFILE_DIR}) for pre-fetched API wheels..."
  MATCHED_WHEEL_LIST=$(find "${KOKORO_GFILE_DIR}" -name "${API_PREFIX}-${EXPECTED_VERSION}-*${API_WHEEL_SUFFIX}" 2>/dev/null)
  
  if [[ -z "${MATCHED_WHEEL_LIST}" ]]; then
    if [[ "${ALLOW_FALLBACK}" == "false" ]]; then
      echo "❌ Expected API wheels (${EXPECTED_VERSION}) not found in KOKORO_GFILE_DIR."
      exit 1
    else
      echo "Expected API wheels (${EXPECTED_VERSION}) not found in KOKORO_GFILE_DIR. Trying fallback..."
      LATEST_FALLBACK_WHEEL=$(find "${KOKORO_GFILE_DIR}" -name "${API_PREFIX}-*${API_WHEEL_SUFFIX}" 2>/dev/null | sort -V | tail -n 1 || true)
      if [[ -n "${LATEST_FALLBACK_WHEEL}" ]]; then
         ACTUAL_VERSION=$(basename "$LATEST_FALLBACK_WHEEL" | cut -d'-' -f2)
         MATCHED_WHEEL_LIST=$(find "${KOKORO_GFILE_DIR}" -name "${API_PREFIX}-${ACTUAL_VERSION}-*${API_WHEEL_SUFFIX}" 2>/dev/null)
         EXPECTED_VERSION="${ACTUAL_VERSION}"
         ACTUAL_DATE=$(echo "$ACTUAL_VERSION" | grep -o 'dev[0-9]*' | sed 's/dev//' || true)
         if [[ -n "${ACTUAL_DATE}" ]]; then
           EXTRA_BAZEL_ARGS="--define=DEV_BUILD=1 --define=DEV_VERSION=${ACTUAL_DATE}"
         fi
      fi
    fi
  fi
  
  if [[ -n "${MATCHED_WHEEL_LIST}" ]]; then
    echo "Copying pre-fetched API wheels..."
    echo "${MATCHED_WHEEL_LIST}" | while read -r f; do
      if [[ -n "$f" ]]; then
        echo "  $(basename "$f")"
        cp "$f" "${API_WHEELS_DIR}/"
      fi
    done
  fi
fi

# Fetch from GCS if not found in GFILE_DIR
if ! ls "${API_WHEELS_DIR}"/*.whl > /dev/null 2>&1; then
  echo "Fetching API wheels from GCS..."
  set +e
  WHEEL_LIST=$(gcloud storage ls "${WHEELS_GCS_DIR}/${API_PREFIX}-${EXPECTED_VERSION}-*${API_WHEEL_SUFFIX}" 2>/dev/null)
  set -e
  
  if [[ -z "${WHEEL_LIST}" ]]; then
    if [[ "${ALLOW_FALLBACK}" == "false" ]]; then
      echo "❌ Expected API wheels (${EXPECTED_VERSION}) not found in GCS."
      exit 1
    else
      echo "Expected API wheels (${EXPECTED_VERSION}) not found in GCS. Trying fallback..."
      set +e
      LATEST_FALLBACK_PATH=$(gcloud storage ls --sort-by="~updated" --limit=1 "${WHEELS_GCS_DIR}/${API_PREFIX}-*${API_WHEEL_SUFFIX}" 2>/dev/null | head -n 1 || true)
      set -e
      if [[ -n "${LATEST_FALLBACK_PATH}" ]]; then
        ACTUAL_VERSION=$(basename "$LATEST_FALLBACK_PATH" | cut -d'-' -f2)
        set +e
        WHEEL_LIST=$(gcloud storage ls "${WHEELS_GCS_DIR}/${API_PREFIX}-${ACTUAL_VERSION}-*${API_WHEEL_SUFFIX}" 2>/dev/null)
        set -e
        EXPECTED_VERSION="${ACTUAL_VERSION}"
        ACTUAL_DATE=$(echo "$ACTUAL_VERSION" | grep -o 'dev[0-9]*' | sed 's/dev//' || true)
        if [[ -n "${ACTUAL_DATE}" ]]; then
          EXTRA_BAZEL_ARGS="--define=DEV_BUILD=1 --define=DEV_VERSION=${ACTUAL_DATE}"
        fi
      fi
    fi
  fi
  
  if [[ -n "${WHEEL_LIST}" ]]; then
    echo "Downloading API wheels..."
    gcloud storage cp "${WHEELS_GCS_DIR}/${API_PREFIX}-${EXPECTED_VERSION}-*${API_WHEEL_SUFFIX}" "${API_WHEELS_DIR}/"
  else
    echo "❌ Failed to find any matching API wheels in GCS!"
    exit 1
  fi
fi

# Fetch same version builder wheel (from KOKORO_GFILE_DIR or GCS)
if [[ -n "${KOKORO_GFILE_DIR:-}" ]]; then
  echo "Checking KOKORO_GFILE_DIR (${KOKORO_GFILE_DIR}) for pre-fetched Builder wheels..."
  find "${KOKORO_GFILE_DIR}" -name "${BUILDER_PREFIX}-${EXPECTED_VERSION}-*.whl" -exec cp {} "${API_WHEELS_DIR}/" \; 2>/dev/null || true
fi

if ! ls "${API_WHEELS_DIR}/${BUILDER_PREFIX}"-*.whl > /dev/null 2>&1; then
  echo "Fetching matching Builder wheel from GCS..."
  gcloud storage cp "${WHEELS_GCS_DIR}/${BUILDER_PREFIX}-${EXPECTED_VERSION}-*.whl" "${API_WHEELS_DIR}/" 2>/dev/null || true
fi

# If exact version was not found in fallback/continuous/presubmit mode, fetch latest available builder wheel
if [[ "${ALLOW_FALLBACK}" == "true" ]] && ! ls "${API_WHEELS_DIR}/${BUILDER_PREFIX}"-*.whl > /dev/null 2>&1; then
  echo "Trying fallback for Builder wheel..."
  if [[ -n "${KOKORO_GFILE_DIR:-}" ]]; then
    LATEST_BUILDER=$(find "${KOKORO_GFILE_DIR}" -name "${BUILDER_PREFIX}-*.whl" 2>/dev/null | sort -V | tail -n 1 || true)
    if [[ -n "${LATEST_BUILDER}" ]]; then
      cp "${LATEST_BUILDER}" "${API_WHEELS_DIR}/"
    fi
  fi
  if ! ls "${API_WHEELS_DIR}/${BUILDER_PREFIX}"-*.whl > /dev/null 2>&1; then
    LATEST_BUILDER_GCS=$(gcloud storage ls --sort-by="~updated" --limit=1 "${WHEELS_GCS_DIR}/${BUILDER_PREFIX}-*.whl" 2>/dev/null | head -n 1 || true)
    if [[ -n "${LATEST_BUILDER_GCS}" ]]; then
      gcloud storage cp "${LATEST_BUILDER_GCS}" "${API_WHEELS_DIR}/" 2>/dev/null || true
    fi
  fi
fi

if ! ls "${API_WHEELS_DIR}/${BUILDER_PREFIX}"-*.whl > /dev/null 2>&1; then
  echo "❌ Failed to find matching Builder wheel (${BUILDER_PREFIX}-${EXPECTED_VERSION}-*.whl)!"
  exit 1
fi

echo "Building wheel using Bazelisk..."
bazelisk build //python/litert_lm_cli:wheel "$@" ${EXTRA_BAZEL_ARGS}

TEST_VENV="${WORKSPACE_ROOT}/python/litert_lm_cli/test_venv"

for PY_VER in "3.11" "3.12" "3.13" "3.14"; do
  echo "------------------------------------------------"
  echo "Setting up temporary virtual environment for Python ${PY_VER}..."
  echo "------------------------------------------------"
  rm -rf "${TEST_VENV}"

  # Force uv to use or download the specific target Python version
  uv venv --python="${PY_VER}" "${TEST_VENV}"

  # Universal Cross-Platform venv Activation & Python binary selection
  if [[ -d "${TEST_VENV}/Scripts" ]]; then
    source "${TEST_VENV}/Scripts/activate"
    PY_EXE="python"
  else
    source "${TEST_VENV}/bin/activate"
    PY_EXE="python3"
  fi

  echo "Installing verified dependencies, built CLI wheel, and GCS API/Builder wheels..."
  uv pip install --require-hashes --index-url https://pypi.org/simple -r "${WORKSPACE_ROOT}/python/litert_lm_cli/requirements_verify.txt"
  uv pip install --no-deps --no-index "${API_WHEELS_DIR}"/*.whl "${WHEEL_DIR}"/*.whl
  uv pip check

  # The wheels are installed with --no-deps and `uv pip check` ignores extras,
  # so check that the CLI wheel forwards its `intel` extra to the same
  # litert-lm-api version it depends on.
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
    api = [
        m
        for m in (
            re.fullmatch(r"Requires-Dist: (litert-lm-api(?:-nightly)?)==(\S+)", l)
            for l in lines
        )
        if m
    ]
    if len(api) != 1:
        sys.exit(f"{wheel}: expected one litert-lm-api requirement")
    name, version = api[0].groups()
    expected = f'Requires-Dist: {name}[intel]=={version}; extra == "intel"'
    if expected not in lines:
        sys.exit(f"{wheel}: missing '{expected}'")
print("intel extra metadata OK")
EOF

  cd "${TEST_VENV}"

  # Run CLI tests.
  bash "${WORKSPACE_ROOT}/python/litert_lm_cli/cli_tests.sh"

  cd "${WORKSPACE_ROOT}"
  deactivate
done

rm -rf "${TEST_VENV}"
echo "✨ Verification completed successfully for all Python versions!"
