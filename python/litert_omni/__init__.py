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

"""Experimental Python bindings for the LiteRT-Omni C99 API.

WARNING: The LiteRT-Omni Python API is EXPERIMENTAL and subject to change or
removal without notice. API/ABI stability and backward compatibility are not
guaranteed.
"""

# pylint: disable=g-importing-member

from ._ffi import get_api_version
from ._ffi import is_model_registered
from ._ffi import list_registered_models
from ._ffi import LiteRtOmniError
from ._ffi import load_library
from ._ffi import LogSeverity
from ._ffi import set_min_log_severity
from ._ffi import StatusCode
from .engine import Engine
from .input_source import InputSource
from .interfaces import AbstractEngine
from .interfaces import AbstractInputSource
from .interfaces import AbstractSession
from .interfaces import AudioOutput
from .interfaces import Backend
from .interfaces import EndOfOutput
from .interfaces import EndOfOutputTurn
from .interfaces import GpuPrecision
from .interfaces import ImageOutput
from .interfaces import Output
from .interfaces import TextOutput
from .session import Session

__all__ = (
    "AbstractEngine",
    "AbstractInputSource",
    "AbstractSession",
    "AudioOutput",
    "Backend",
    "EndOfOutput",
    "EndOfOutputTurn",
    "Engine",
    "GpuPrecision",
    "ImageOutput",
    "InputSource",
    "LiteRtOmniError",
    "LogSeverity",
    "Output",
    "Session",
    "StatusCode",
    "TextOutput",
    "get_api_version",
    "is_model_registered",
    "list_registered_models",
    "load_library",
    "set_min_log_severity",
)
