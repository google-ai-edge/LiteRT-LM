// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_WEIGHT_STREAMING_SUPPORT_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_WEIGHT_STREAMING_SUPPORT_H_

#include <cstdint>
#include <optional>
#include <ostream>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/options/litert_weight_streaming_options.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/llm_executor_settings.h"

// What the LLM executor needs for a model whose weights NVIDIA's TensorRT-RTX
// backend streams from storage while the model runs (banks of expert records
// that it does not keep resident). Everything about weight streaming on the
// LiteRT-LM side lives here: the executor only calls
// AddNvidiaWeightStreamingOptions when it compiles its model.
namespace litert::lm {

// Runtime settings for backends that stream external weights. Unset fields
// leave the choice to the backend.
struct WeightStreamingSettings {
  using DirectIo = litert::WeightStreamingOptions::DirectIo;
  using Bank = litert::WeightStreamingOptions::Bank;

  // Nonnegative memory budgets. A zero device budget disables residency.
  std::optional<int64_t> device_cache_bytes;
  std::optional<int64_t> host_staging_bytes;
  // Number of threads reading from storage, from 1 to 64.
  std::optional<int32_t> io_threads;
  std::optional<DirectIo> direct_io;
  // Sidecar file ranges override container sections by external buffer group.
  // A zero length means through the end of the file.
  std::vector<Bank> banks;
};
std::ostream& operator<<(std::ostream& os,
                         const WeightStreamingSettings& settings);

// The weight streaming settings of the models of this process, by model file.
// An executor that compiles the model of `model_path` afterwards gets
// `settings`; setting a path again replaces its settings. `model_path` is the
// path of the model file as ModelAssets::GetPath() returns it, and "" names
// the models that were not loaded from a path.
//
// The table belongs to the process and is keyed by the model file, like the
// cache locations of SetDefaultNvidiaCacheLocations: two engines of the same
// model file share one entry. It is safe to call from several threads.
//
// A model without an entry streams with the backend's defaults, or with the
// budgets that LiteRT reads from the environment variables
// LITERT_NVIDIA_MOE_STREAM_DEVICE_CACHE_MB,
// LITERT_NVIDIA_MOE_STREAM_HOST_STAGING_MB, LITERT_NVIDIA_MOE_STREAM_IO_THREADS
// and LITERT_NVIDIA_MOE_STREAM_DIRECT_IO.
void SetNvidiaWeightStreamingSettings(absl::string_view model_path,
                                      WeightStreamingSettings settings);

// Removes the settings of `model_path`, if it has any.
void ClearNvidiaWeightStreamingSettings(absl::string_view model_path);

// The settings of `model_path`, or nullopt if none were set.
std::optional<WeightStreamingSettings> GetNvidiaWeightStreamingSettings(
    absl::string_view model_path);

// Sets the fields of `settings` that are set in the weight streaming options
// of `options`, and adds its banks. LiteRT validates the values: one that it
// refuses is an error.
absl::Status SetWeightStreamingOptions(const WeightStreamingSettings& settings,
                                       litert::Options& options);

// Adds to `compilation_options` the weight streaming settings that were set
// for the model file of `executor_settings`, and checks the streamed weights of
// the prefill-decode model of `resources`. The LLM executor calls it for that
// model, between CreateCompilationOptions() and SetExternalWeightOptions().
//
// An external buffer group that holds streamed buffers needs a source: a
// sidecar bank of its name in the settings, or a TFLiteWeights section of the
// container, which SetExternalWeightOptions() attaches. LiteRT reads the
// streamed buffers of a group from its bank when it has one; the section stays
// attached for the plain buffers of the group. A streamed group without either
// source is an error here, and so is a streamed buffer without a named group.
//
// A model with streamed buffers gets weight streaming options whether or not
// it has settings. A model without streamed buffers and without settings gets
// none, and neither does a resource format that does not expose its model
// buffer.
absl::Status AddNvidiaWeightStreamingOptions(
    const LlmExecutorSettings& executor_settings, ModelResources& resources,
    litert::Options& compilation_options);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_NVIDIA_WEIGHT_STREAMING_SUPPORT_H_
