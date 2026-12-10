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

"""NPU dispatch library discovery and runtime setup for LiteRT-LM."""

from __future__ import annotations

import ctypes
from importlib import metadata
from importlib import resources
import logging
import os
import platform
import re
import sys

# The file name of the LiteRT dispatch library for Apple CoreAI on macOS.
_APPLE_COREAI_DISPATCH_LIB_NAME = "libLiteRtDispatch_AppleCoreAI.dylib"

# The file names of the LiteRT dispatch library for NVIDIA TensorRT-RTX on Linux
# and on Windows.
_NVIDIA_DISPATCH_LIB_NAMES = (
    "libLiteRtDispatch_Nvidia.so",
    "libLiteRtDispatch_Nvidia.dll",
)

# NVIDIA's PyPI packages that hold the CUDA runtime and TensorRT-RTX, which the
# dispatch library and the compiler plugin link against, and the file names of
# those two libraries on Linux and on Windows. The CUDA runtime packages come
# first because TensorRT-RTX links against the CUDA runtime.
_NVIDIA_RUNTIME_PACKAGES = (
    "nvidia-cuda-runtime-cu12",
    "nvidia-cuda-runtime",
    "tensorrt-rtx-cu12-libs",
    "tensorrt-rtx-cu13-libs",
)
_NVIDIA_RUNTIME_LIB_NAME = re.compile(
    r"libcudart\.so\.\d+|cudart64_\d+\.dll"
    r"|libtensorrt_rtx\.so\.\d+|tensorrt_rtx_\d+_\d+\.dll"
)

_NPU_NOT_FOUND = (
    "NPU is supported only for NVIDIA TensorRT-RTX and on Windows (Intel"
    " OpenVINO on x64, Qualcomm on ARM64). NVIDIA's dispatch library or driver"
    " was not found."
)

# Qualcomm dispatch library bundled in the Windows ARM64 wheel, relative to this
# package.
_QUALCOMM_DISPATCH_LIB_DIR = "vendors/qualcomm/dispatch/"
_QUALCOMM_DISPATCH_LIB = "LiteRtDispatch_Qualcomm.dll"

# Qualcomm AI Runtime (QNN) HTP backend library, which is not bundled.
_QNN_HTP_LIB = "QnnHtp.dll"


def has_nvidia_dispatch_lib(lib_dir: str) -> bool:
  """Returns whether `lib_dir` holds NVIDIA's dispatch library."""
  return any(
      os.path.isfile(os.path.join(lib_dir, name))
      for name in _NVIDIA_DISPATCH_LIB_NAMES
  )


def load_nvidia_runtime_libs() -> None:
  """Loads the CUDA runtime and TensorRT-RTX from NVIDIA's PyPI packages.

  pip installs these libraries where the system does not look for libraries, so
  they are loaded here by path. NVIDIA's dispatch library and compiler plugin
  then use the loaded copies. A package that is not installed is skipped, and
  the copy of its library that the system finds is used instead.
  """
  for package in _NVIDIA_RUNTIME_PACKAGES:
    try:
      files = metadata.files(package) or ()
    except metadata.PackageNotFoundError:
      continue
    for file in files:
      if not _NVIDIA_RUNTIME_LIB_NAME.fullmatch(file.name):
        continue
      path = str(file.locate())
      try:
        ctypes.CDLL(path)
      except OSError as e:
        logging.warning(
            "Could not load %s of the %s package: %s", path, package, e
        )


def _find_nvidia_dispatch_lib_dir() -> str | None:
  """Finds the LiteRT dispatch library for NVIDIA TensorRT-RTX.

  Returns:
    The directory that holds the dispatch library, if the
    ai-edge-litert-sdk-nvidia package is installed and the NVIDIA driver is
    present. None otherwise.
  """
  try:
    import ai_edge_litert_sdk_nvidia  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
  except ImportError:
    return None
  lib_dir = ai_edge_litert_sdk_nvidia.get_dispatch_lib_dir()
  if lib_dir is None:
    return None
  lib_dir = str(lib_dir)

  # TensorRT-RTX needs the CUDA library of the NVIDIA driver. Loading it does
  # not initialize CUDA.
  driver_lib = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
  try:
    ctypes.CDLL(driver_lib)
  except OSError as e:
    logging.warning(
        "Found NVIDIA's dispatch library in %s, but could not load the NVIDIA"
        " driver library %s: %s. NVIDIA TensorRT-RTX is not used.",
        lib_dir,
        driver_lib,
        e,
    )
    return None
  return lib_dir


def _find_apple_coreai_dispatch_lib_dir() -> str | None:
  """Finds the LiteRT dispatch library for Apple CoreAI on macOS.

  Looks in the ai-edge-litert-sdk-apple-coreai package, then next to this
  package in Bazel/Blaze runfiles (Google3 tests add the library there). Both
  locations are unpacked filesystem directories, which the LiteRT runtime loads
  the library from by path.

  Returns:
    The directory that holds the dispatch library, or None if not found.
  """
  # 1. The ai-edge-litert-sdk-apple-coreai package (OSS pip installs).
  try:
    import ai_edge_litert_sdk_apple_coreai  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
  except ImportError:
    pass
  else:
    sdk_lib_dir = ai_edge_litert_sdk_apple_coreai.get_dispatch_lib_dir()
    if sdk_lib_dir is not None and os.path.isfile(
        os.path.join(str(sdk_lib_dir), _APPLE_COREAI_DISPATCH_LIB_NAME)
    ):
      return str(sdk_lib_dir)

  # 2. Next to this package in Bazel/Blaze runfiles.
  runfiles_dir = os.path.normpath(
      os.path.join(
          os.path.dirname(__file__),
          "../../../litert/litert/vendors/apple_coreai/dispatch",
      )
  )
  if os.path.isfile(
      os.path.join(runfiles_dir, _APPLE_COREAI_DISPATCH_LIB_NAME)
  ):
    return runfiles_dir
  return None


def _is_windows_arm64() -> bool:
  """Returns whether the host is Windows on ARM64 (e.g. Snapdragon)."""
  return sys.platform == "win32" and platform.machine().lower() in (
      "arm64",
      "aarch64",
  )


def _prepend_to_env(name: str, value: str, sep: str) -> None:
  """Prepends the entries of `value` that are not yet in env variable `name`."""
  current = os.environ.get(name, "")
  current_entries = current.split(sep) if current else []
  case_insensitive = sys.platform == "win32"
  seen = {
      entry.lower() if case_insensitive else entry
      for entry in current_entries
      if entry
  }
  new_entries = []
  for entry in value.split(sep):
    key = entry.lower() if case_insensitive else entry
    if entry and key not in seen:
      seen.add(key)
      new_entries.append(entry)
  if new_entries:
    os.environ[name] = sep.join(new_entries + current_entries)


def _get_qualcomm_dispatch_lib_dir() -> str:
  """Returns the bundled Qualcomm dispatch library directory (Windows ARM64).

  The QNN runtime libraries are not bundled. If the optional
  `ai-edge-litert-sdk-qualcomm` package is installed, its libraries are added to
  the DLL search path.

  Raises:
    RuntimeError: If the Qualcomm dispatch library or the QNN runtime libraries
      are not found.
  """
  dispatch_lib_dir = resources.files(__package__) / _QUALCOMM_DISPATCH_LIB_DIR
  if not (dispatch_lib_dir / _QUALCOMM_DISPATCH_LIB).is_file():
    raise RuntimeError(
        "NPU on Windows ARM64 requires the Qualcomm dispatch library"
        f" '{_QUALCOMM_DISPATCH_LIB}', which was not found in"
        f" '{dispatch_lib_dir}'. It is only bundled in the Windows ARM64"
        " (win_arm64) wheel of litert-lm-api: reinstall litert-lm-api with a"
        " native ARM64 Python (3.11 or later, not an x64 Python), or pass"
        " litert_dispatch_lib_dir explicitly."
    )

  try:
    import ai_edge_litert_sdk_qualcomm as qnn_sdk  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
  except ImportError:
    qnn_sdk = None
  # Older SDK releases do not provide default_qualcomm_paths().
  default_qualcomm_paths = getattr(qnn_sdk, "default_qualcomm_paths", None)
  qualcomm_paths = default_qualcomm_paths() if default_qualcomm_paths else None
  if qualcomm_paths:
    qnn_lib_dir, dsp_skel_dir = qualcomm_paths
    # The QNN libraries are loaded by name, i.e. from PATH. The Hexagon DSP
    # skeleton libraries are looked up in ADSP_LIBRARY_PATH.
    _prepend_to_env("PATH", str(qnn_lib_dir), os.pathsep)
    _prepend_to_env("ADSP_LIBRARY_PATH", str(dsp_skel_dir), ";")

  # The dispatch library loads the QNN libraries from its own directory, then
  # from PATH.
  qnn_lib_search_dirs = [str(dispatch_lib_dir)] + os.environ.get(
      "PATH", ""
  ).split(os.pathsep)
  if not any(
      directory and os.path.isfile(os.path.join(directory, _QNN_HTP_LIB))
      for directory in qnn_lib_search_dirs
  ):
    raise RuntimeError(
        "NPU on Windows ARM64 requires the Qualcomm AI Runtime (QNN)"
        f" libraries, but '{_QNN_HTP_LIB}' was not found. Install them with"
        " 'pip install ai-edge-litert-sdk-qualcomm', or add the"
        " 'lib\\aarch64-windows-msvc' directory of a Qualcomm AI Runtime SDK"
        " to PATH and its 'lib\\hexagon-v*\\unsigned' directories to"
        " ADSP_LIBRARY_PATH."
    )
  return str(dispatch_lib_dir)


def _get_openvino_dispatch_lib_dir() -> str:
  """Returns the bundled Intel OpenVINO dispatch library directory (Windows x64)."""
  try:
    import openvino as ov  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
  except ImportError as e:
    raise RuntimeError(
        f"{_NPU_NOT_FOUND} Failed to import the 'openvino' package. Install"
        " the OpenVINO version this package is built against with 'pip"
        ' install "litert-lm-api[intel]"\' (or'
        ' "litert-lm-api-nightly[intel]" for the nightly package).'
    ) from e

  available_devices = ov.Core().available_devices  # pyrefly: ignore[unbound-name]
  if "NPU" not in available_devices:
    raise RuntimeError(
        f"{_NPU_NOT_FOUND} No NPU device detected by OpenVINO (available"
        f" devices: {available_devices})."
    )

  litert_dispatch_lib_dir = str(
      resources.files(__package__) / "vendors/intel_openvino/dispatch/"
  )

  # openvino package places the NPU libs in "libs".
  # Include in PATH so Windows can load them.
  libs_dir = os.path.join(os.path.dirname(ov.__file__), "libs")
  current_path = os.environ.get("PATH", "")
  if libs_dir not in current_path.split(os.pathsep):
    os.environ["PATH"] = (
        f"{current_path}{os.pathsep}{libs_dir}" if current_path else libs_dir
    )
  return litert_dispatch_lib_dir


def resolve_dispatch_lib_dir() -> str:
  """Resolves the default NPU dispatch library directory for the current host.

  Returns:
    The path to the directory containing the LiteRT dispatch library.

  Raises:
    RuntimeError: If no dispatch library can be used: the Apple CoreAI
      dispatch library is not found (macOS), NVIDIA's dispatch library or
      driver is not found and the platform is not Windows, the 'openvino'
      package fails to import or detects no NPU device (Windows x64), or the
      Qualcomm dispatch or QNN runtime libraries are not found (Windows ARM64).
  """
  if sys.platform == "darwin":
    apple_dispatch_lib_dir = _find_apple_coreai_dispatch_lib_dir()
    if apple_dispatch_lib_dir is None:
      raise RuntimeError(
          "Apple CoreAI dispatch library"
          f" ({_APPLE_COREAI_DISPATCH_LIB_NAME}) was not found. Install the"
          " 'ai-edge-litert-sdk-apple-coreai' package on macOS arm64."
      )
    return apple_dispatch_lib_dir

  nvidia_dispatch_lib_dir = _find_nvidia_dispatch_lib_dir()
  if nvidia_dispatch_lib_dir is not None:
    load_nvidia_runtime_libs()
    return nvidia_dispatch_lib_dir

  if sys.platform != "win32":
    raise RuntimeError(
        f"{_NPU_NOT_FOUND} Current platform is '{sys.platform}'."
    )

  if _is_windows_arm64():
    return _get_qualcomm_dispatch_lib_dir()

  return _get_openvino_dispatch_lib_dir()
