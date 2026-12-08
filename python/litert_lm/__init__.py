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

"""LiteRT LM is a library for running GenAI models on devices."""

import sys as _sys
import warnings as _warnings

# pylint: disable=g-importing-member

from ._experimental_flags import ExperimentalFlags
from ._ffi import ActivationDataType
from ._ffi import KvCacheType
from ._ffi import LiteRtLmBackendType
from ._ffi import LiteRtLmConstraintProviderType
from ._ffi import LiteRtLmError
from ._ffi import LiteRtLmModality
from ._ffi import LiteRtLmModelType
from ._ffi import LiteRtLmNpuBrand
from ._ffi import LogSeverity
from ._ffi import set_min_log_severity
from ._ffi import SpeculativeDecodingMode
from ._ffi import StatusCode
from ._messages import Content
from ._messages import Contents
from ._messages import ExecutorStats
from ._messages import Message
from ._messages import Role
from ._messages import ToolCall
from ._messages import VideoFrame
from .benchmark import Benchmark
from .conversation import Conversation
from .embedding_engine import EmbeddingEngine
from .embedding_engine import EmbeddingOptions
from .embedding_engine import EmbeddingResponse
from .embedding_engine import InputOverflowStrategy
from .engine import Engine
from .interfaces import AbstractBenchmark
from .interfaces import AbstractConversation
from .interfaces import AbstractEngine
from .interfaces import AbstractSession
from .interfaces import Backend
from .interfaces import BenchmarkInfo
from .interfaces import ConstrainedDecodingConfig
from .interfaces import LoraConfig
from .interfaces import LoraRankConfig
from .interfaces import NoRepeatNgramConfig
from .interfaces import RepetitionPenaltyConfig
from .interfaces import ResponseFormat
from .interfaces import Responses
from .interfaces import SamplerConfig
from .interfaces import SpeculativeDecodingConfig
from .interfaces import SuppressTokensConfig
from .interfaces import ThinkingConfig
from .interfaces import Tool
from .interfaces import ToolEventHandler
from .model_info import EmbeddingCapability
from .model_info import LlmCapability
from .model_info import ModelInfo
from .model_info import SupportedModalities
from .session import Session
from .tools import tool_from_function

ModelType = LiteRtLmModelType

# Python 3.10 reached upstream end-of-life on 2026-10-01 (PEP 619). Support
# for it is deprecated and will be removed in the next release. FutureWarning
# (rather than DeprecationWarning) so end users see it even when this package
# is imported transitively (PEP 565 hides DeprecationWarning outside __main__).
if _sys.version_info < (3, 11):
  _warnings.warn(
      "litert-lm support for Python 3.10 is deprecated and will be removed in"
      " the next release, following Python 3.10's upstream end-of-life"
      " (https://peps.python.org/pep-0619/). Please upgrade to Python 3.11 or"
      " newer.",
      FutureWarning,
      stacklevel=2,
  )

__all__ = (
    "AbstractBenchmark",
    "AbstractConversation",
    "AbstractEngine",
    "AbstractSession",
    "ActivationDataType",
    "Backend",
    "Benchmark",
    "BenchmarkInfo",
    "ConstrainedDecodingConfig",
    "Content",
    "Contents",
    "Conversation",
    "EmbeddingCapability",
    "EmbeddingEngine",
    "EmbeddingOptions",
    "EmbeddingResponse",
    "Engine",
    "ExecutorStats",
    "ExperimentalFlags",
    "InputOverflowStrategy",
    "KvCacheType",
    "LiteRtLmBackendType",
    "LiteRtLmConstraintProviderType",
    "LiteRtLmError",
    "LiteRtLmModality",
    "LiteRtLmModelType",
    "LiteRtLmNpuBrand",
    "LlmCapability",
    "LogSeverity",
    "LoraConfig",
    "LoraRankConfig",
    "Message",
    "ModelInfo",
    "ModelType",
    "NoRepeatNgramConfig",
    "RepetitionPenaltyConfig",
    "ResponseFormat",
    "Responses",
    "Role",
    "SamplerConfig",
    "Session",
    "SpeculativeDecodingConfig",
    "SpeculativeDecodingMode",
    "StatusCode",
    "SupportedModalities",
    "SuppressTokensConfig",
    "ThinkingConfig",
    "Tool",
    "ToolCall",
    "ToolEventHandler",
    "VideoFrame",
    "set_min_log_severity",
    "tool_from_function",
)
