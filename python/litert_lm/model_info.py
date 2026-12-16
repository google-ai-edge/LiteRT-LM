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
"""Model info extraction API.

This API allows querying model info and defaults directly from a
compiled .litertlm file.

Example:

  import litert_lm

  # 1. Load model info
  with litert_lm.ModelInfo("/path/to/model.litertlm") as model_info:
    # 2. Access LLM or Embedding capabilities
    if model_info.is_embedding_model and model_info.embedding:
      dim = model_info.embedding.dimension  # e.g. 768
      # e.g. [128, 256, 512]
      signatures = model_info.embedding.signature_selection

    elif model_info.is_llm_model and model_info.llm:
      thinking = model_info.llm.supports_thinking()
      function_calling = model_info.llm.supports_function_calling()
      speculative_decoding = model_info.llm.has_speculative_decoding_support()

      # Retrieve default sampler parameters
      sampler_config = model_info.llm.default_sampler_params
      temperature = sampler_config.temperature
      top_k = sampler_config.top_k
      top_p = sampler_config.top_p

    # 3. Inspect context limits and runtime requirements
    max_context = model_info.max_context_tokens
    is_dynamic = model_info.is_dynamic_context
    min_version = model_info.min_runtime_version

    # 4. Check supported input modalities and vision token budget
    if model_info.input_modalities.vision:
      vision_budget = model_info.max_vision_token_budget
      vision_signatures = model_info.vision_signature_selection

    # 5. Inspect hardware backends (ordered by priority), NPU brand, etc.
    text_backends = model_info.supported_backends_for_modality(
        litert_lm.LiteRtLmModality.TEXT
    )  # e.g. ["cpu", "gpu", "npu"]
    default_backend = text_backends[0] if text_backends else None

    if "npu" in text_backends:
      brand = model_info.npu_brand_for_modality(
          litert_lm.LiteRtLmModality.TEXT
      )  # e.g. LiteRtLmNpuBrand.QUALCOMM
      soc_name = model_info.soc_name_for_modality(
          litert_lm.LiteRtLmModality.TEXT
      )  # e.g. "SM8750"
"""

from __future__ import annotations

import collections.abc
import ctypes
import dataclasses
import os
from typing import Any

from . import _ffi
from . import interfaces


@dataclasses.dataclass(frozen=True)
class SupportedModalities:
  """Modalities supported by the model.

  Attributes:
    text: Whether the model accepts text input.
    vision: Whether the model accepts image input.
    audio: Whether the model accepts audio input.
    video: Whether the model accepts video input.
  """

  text: bool
  vision: bool
  audio: bool
  video: bool


def _get_lengths(lib: Any, func_name: str, handle: int) -> list[int] | None:
  """Reads a two-pass `int32_t` array from a C API `*_selection` function.

  Args:
    lib: The loaded C library instance.
    func_name: Name of a C API function with the signature `LiteRtLmStatusCode
      f(handle, int32_t* lengths, size_t max_size, size_t* out_count)`.
    handle: The loaded file handle.

  Returns:
    The lengths, or None if the C API reports them as not defined
    (`kLiteRtLmStatusNotFound`).

  Raises:
    RuntimeError: If the C API call fails for another reason.
  """
  count = _ffi.get_optional_checked(
      lib, func_name, ctypes.c_size_t, handle, None, 0
  )
  if count is None:
    return None
  lengths = (ctypes.c_int32 * count)()
  written = _ffi.get_checked(
      lib, func_name, ctypes.c_size_t, handle, lengths, count
  )
  return list(lengths[: min(count, written)])


class _Capability:
  """Base class for model capabilities."""

  def __init__(
      self,
      lib: Any,
      handle_fn: collections.abc.Callable[[], int],
      model_info: ModelInfo,
  ):
    self._lib = lib
    self._handle_fn = handle_fn
    self._model_info = model_info

  @property
  def max_vision_token_budget(self) -> int:
    """Returns maximum vision token budget, or -1 if not defined."""
    return self._model_info.max_vision_token_budget

  @property
  def vision_signature_selection(self) -> list[int] | None:
    """Returns vision signature choices, or None if vision is unsupported."""
    return self._model_info.vision_signature_selection


class LlmCapability(_Capability):
  """Capabilities specific to Large Language Models (LLM)."""

  def has_speculative_decoding_support(self) -> bool:
    """Returns True if the model supports speculative decoding."""
    return _ffi.get_checked(
        self._lib,
        "litert_lm_loaded_file_has_speculative_decoding_support",
        ctypes.c_bool,
        self._handle_fn(),
    )

  def supports_thinking(self) -> bool:
    """Returns True if the model supports thinking/reasoning steps."""
    return _ffi.get_checked(
        self._lib,
        "litert_lm_loaded_file_supports_thinking",
        ctypes.c_bool,
        self._handle_fn(),
    )

  def supports_function_calling(self) -> bool:
    """Returns True if the model supports function calling."""
    return _ffi.get_checked(
        self._lib,
        "litert_lm_loaded_file_supports_function_calling",
        ctypes.c_bool,
        self._handle_fn(),
    )

  @property
  def default_sampler_params(self) -> interfaces.SamplerConfig:
    """Returns the default sampler parameters configured in the model."""
    handle = self._handle_fn()
    top_k = _ffi.get_checked(
        self._lib, "litert_lm_loaded_file_sampler_top_k", ctypes.c_int32, handle
    )
    return interfaces.SamplerConfig(
        temperature=_ffi.get_checked(
            self._lib,
            "litert_lm_loaded_file_sampler_temperature",
            ctypes.c_float,
            handle,
        ),
        top_k=top_k if top_k > 0 else None,
        top_p=_ffi.get_checked(
            self._lib,
            "litert_lm_loaded_file_sampler_top_p",
            ctypes.c_float,
            handle,
        ),
    )

  @property
  def is_dynamic_context(self) -> bool:
    """Returns whether the model has dynamic context support."""
    return self._model_info.is_dynamic_context


class EmbeddingCapability(_Capability):
  """Capabilities specific to Embedding models."""

  @property
  def dimension(self) -> int | None:
    """Returns output embedding dimension, or None if not defined."""
    return _ffi.get_optional_checked(
        self._lib,
        "litert_lm_loaded_file_embedding_dimension",
        ctypes.c_int32,
        self._handle_fn(),
    )

  @property
  def signature_selection(self) -> list[int] | None:
    """Returns supported embedding signature lengths, or None if not defined."""
    return _get_lengths(
        self._lib,
        "litert_lm_loaded_file_embedding_signature_selection",
        self._handle_fn(),
    )


class ModelInfo:
  """Exposes model capabilities and metadata directly from a LiteRT-LM file."""

  def __init__(self, model_path: str | os.PathLike[str]):
    """Loads a LiteRT-LM file and parses its metadata capabilities.

    Args:
      model_path: Path to the .litertlm file.

    Raises:
      FileNotFoundError: If the file does not exist.
      LiteRtLmError: If the model info could not be loaded, with the status
        code of the failure.
    """
    model_path_str = os.fspath(model_path)
    if not os.path.exists(model_path_str):
      raise FileNotFoundError(f"Model file not found: {model_path_str}")

    self._lib = _ffi._get_lib()  # pylint: disable=protected-access
    self._handle: int | None = None
    try:
      self._handle = _ffi.create_checked(
          self._lib, "litert_lm_loaded_file_create", model_path_str
      )
    except _ffi.LiteRtLmError as e:
      raise _ffi.LiteRtLmError(
          f"Failed to load model info for model: {model_path_str}: {e}",
          status_code=e.status_code,
      ) from e

    self._llm = (
        LlmCapability(self._lib, self._get_active_handle, self)
        if self.is_llm_model
        else None
    )
    self._embedding = (
        EmbeddingCapability(self._lib, self._get_active_handle, self)
        if self.is_embedding_model
        else None
    )

  def close(self) -> None:
    """Closes the model info loader and releases C resources."""
    if hasattr(self, "_handle") and self._handle:
      self._lib.litert_lm_loaded_file_delete(self._handle)
      self._handle = None

  def __enter__(self) -> ModelInfo:
    """Returns the model info, to use it as a context manager."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    """Closes the model info loader."""
    self.close()

  def __del__(self) -> None:
    self.close()

  def _check_closed(self) -> None:
    self._get_active_handle()

  def _get_active_handle(self) -> int:
    if not self._handle:
      raise _ffi.LiteRtLmError(
          "ModelInfo object is closed",
          status_code=_ffi.StatusCode.FAILED_PRECONDITION,
      )
    return self._handle

  @property
  def llm(self) -> LlmCapability | None:
    """Returns LLM capabilities, or None if not an LLM model."""
    return self._llm

  @property
  def embedding(self) -> EmbeddingCapability | None:
    """Returns Embedding capabilities, or None if not an embedding model."""
    return self._embedding

  @property
  def input_modalities(self) -> SupportedModalities:
    """Returns the input modalities supported by the model."""
    self._check_closed()

    def supports(modality: _ffi.LiteRtLmModality) -> bool:
      return _ffi.get_checked(
          self._lib,
          "litert_lm_loaded_file_supports_input_modality",
          ctypes.c_bool,
          self._handle,
          int(modality),
      )

    return SupportedModalities(
        text=supports(_ffi.LiteRtLmModality.TEXT),
        vision=supports(_ffi.LiteRtLmModality.VISION),
        audio=supports(_ffi.LiteRtLmModality.AUDIO),
        video=supports(_ffi.LiteRtLmModality.VIDEO),
    )

  @property
  def max_vision_token_budget(self) -> int:
    """Returns maximum vision token budget, or -1 if not defined."""
    self._check_closed()
    budget = _ffi.get_optional_checked(
        self._lib,
        "litert_lm_loaded_file_max_vision_token_budget",
        ctypes.c_int32,
        self._handle,
    )
    return -1 if budget is None else budget

  @property
  def vision_signature_selection(self) -> list[int] | None:
    """Returns vision signature choices, or None if vision is unsupported."""
    return _get_lengths(
        self._lib,
        "litert_lm_loaded_file_vision_signature_selection",
        self._get_active_handle(),
    )

  @property
  def max_context_tokens(self) -> int:
    """Returns maximum supported context tokens for the loaded LiteRT-LM file.

    - If the model is static (is_dynamic_context is False), this is the fixed
      context size.
    - If the model is dynamic (is_dynamic_context is True), this is the largest
      context size that can be set.
    """
    self._check_closed()
    max_context_tokens = _ffi.get_optional_checked(
        self._lib,
        "litert_lm_loaded_file_max_context_tokens",
        ctypes.c_uint32,
        self._handle,
    )
    return 0 if max_context_tokens is None else max_context_tokens

  @property
  def model_type(self) -> _ffi.LiteRtLmModelType:
    """Returns the model type of the loaded file."""
    self._check_closed()
    raw_type = _ffi.get_checked(
        self._lib,
        "litert_lm_loaded_file_model_type",
        ctypes.c_int,
        self._handle,
    )
    try:
      return _ffi.LiteRtLmModelType(raw_type)
    except ValueError:
      return _ffi.LiteRtLmModelType.UNKNOWN

  @property
  def is_embedding_model(self) -> bool:
    """Returns True if the loaded file is an embedding model."""
    return self.model_type == _ffi.LiteRtLmModelType.EMBEDDING

  @property
  def is_llm_model(self) -> bool:
    """Returns True if the loaded file is an LLM (generative) model."""
    return self.model_type == _ffi.LiteRtLmModelType.LLM

  @property
  def is_dynamic_context(self) -> bool:
    """Returns whether the model has dynamic context support."""
    self._check_closed()
    return _ffi.get_checked(
        self._lib,
        "litert_lm_loaded_file_is_dynamic_context",
        ctypes.c_bool,
        self._handle,
    )

  @property
  def min_runtime_version(self) -> str | None:
    """Returns minimum runtime version required, or None if not defined."""
    self._check_closed()
    version_bytes = _ffi.get_checked(
        self._lib,
        "litert_lm_loaded_file_min_runtime_version",
        ctypes.c_char_p,
        self._handle,
    )
    if version_bytes is None:
      return None
    return version_bytes.decode("utf-8")

  def supported_backends_for_modality(
      self, modality: _ffi.LiteRtLmModality
  ) -> list[str]:
    """Returns the list of supported backends for a given modality.

    The returned list is ordered by priority (first is default).

    Args:
      modality: The input modality to query backends for.

    Returns:
      A list of backend name strings (e.g. ["cpu", "gpu"]), where the first
      entry is the default/highest-priority backend.
    """
    self._check_closed()
    count = _ffi.get_checked(
        self._lib,
        "litert_lm_loaded_file_modality_supported_backends",
        ctypes.c_size_t,
        self._handle,
        int(modality),
        None,
        0,
    )
    if count <= 0:
      return []
    backends_arr = (ctypes.c_int * count)()
    written = _ffi.get_checked(
        self._lib,
        "litert_lm_loaded_file_modality_supported_backends",
        ctypes.c_size_t,
        self._handle,
        int(modality),
        backends_arr,
        count,
    )
    backend_map = {
        _ffi.LiteRtLmBackendType.CPU: "cpu",
        _ffi.LiteRtLmBackendType.GPU: "gpu",
        _ffi.LiteRtLmBackendType.NPU: "npu",
    }
    return [
        backend_map[b]
        for b in backends_arr[: min(count, written)]
        if b in backend_map
    ]

  def npu_brand_for_modality(
      self, modality: _ffi.LiteRtLmModality
  ) -> _ffi.LiteRtLmNpuBrand:
    """Returns the NPU brand of the model for a given modality.

    Args:
      modality: The input modality to query NPU brand for.

    Returns:
      The NpuBrand enum value for the modality.
    """
    self._check_closed()
    brand_val = _ffi.get_checked(
        self._lib,
        "litert_lm_loaded_file_modality_npu_brand",
        ctypes.c_int,
        self._handle,
        int(modality),
    )
    try:
      return _ffi.LiteRtLmNpuBrand(brand_val)
    except ValueError:
      return _ffi.LiteRtLmNpuBrand.UNKNOWN

  def soc_name_for_modality(
      self, modality: _ffi.LiteRtLmModality
  ) -> str | None:
    """Returns the NPU SoC name string for a given modality, or None if not set.

    Args:
      modality: The input modality to query SoC name for.

    Returns:
      The SoC name string (e.g. 'SM8750') or None.
    """
    self._check_closed()
    soc_bytes = _ffi.get_checked(
        self._lib,
        "litert_lm_loaded_file_modality_soc_name",
        ctypes.c_char_p,
        self._handle,
        int(modality),
    )
    if soc_bytes is None:
      return None
    return soc_bytes.decode("utf-8")
