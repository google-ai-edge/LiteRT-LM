// Copyright 2025 The ODML Authors.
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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_AUDIO_LITERT_COMPILED_MODEL_EXECUTOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_AUDIO_LITERT_COMPILED_MODEL_EXECUTOR_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_model.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/components/lora_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/audio/audio_executor.h"
#include "runtime/executor/audio/audio_executor_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/executor_stats.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/run_options.h"

namespace litert::lm {

// The context for streaming audio encoder model, which contains
// the state buffers of the audio encoder model.
class AudioStreamingContext : public AudioContext {
 public:
  explicit AudioStreamingContext(
      absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
          state_buffers)
      : state_buffers_(std::move(state_buffers)) {};

  absl::StatusOr<std::unique_ptr<AudioContext>> Clone() const override;

  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>&
  state_buffers() {
    return state_buffers_;
  }
  std::vector<float>& buffered_spectrogram() { return buffered_spectrogram_; }

  // Returns whether the next encoded chunk is the first chunk of the stream.
  //
  // args: none.
  // returns: true if no chunk has been encoded since the stream started.
  bool IsFirstChunk() const;

  // Sets whether the next encoded chunk is the first chunk of the stream.
  //
  // args:
  //   - is_first_chunk: true if no chunk has been encoded yet.
  // returns: none.
  void SetIsFirstChunk(bool is_first_chunk);

 private:
  // The state buffers of the audio encoder model. It includes the kv caches and
  // the convolution features and masks of the last timestamp.
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> state_buffers_;
  std::vector<float> buffered_spectrogram_;
  // Whether the next encoded chunk starts the stream and needs the left
  // context zero padding.
  bool is_first_chunk_ = true;
};

// The Audio Executor that uses the LiteRT CompiledModel to run the audio
// encoder and audio adapter models to encode the spectrogram tensor into audio
// soft token embeddings.
class AudioLiteRtCompiledModelExecutor : public AudioExecutor {
 public:
  // Create an AudioLiteRtCompiledModelExecutor to encode the spectrogram
  // LiteRT TensorBuffer into audio embeddings LiteRT TensorBuffer.
  // Args:
  //   - executor_settings: The audio executor settings.
  //   - env: The LiteRT environment.
  // Returns:
  //   A unique pointer to the AudioLiteRtCompiledModelExecutor if successful,
  //   or an error status if failed.
  static absl::StatusOr<std::unique_ptr<AudioLiteRtCompiledModelExecutor>>
  Create(AudioExecutorSettings executor_settings, Environment& env);

  // Create an AudioLiteRtCompiledModelExecutor to encode the spectrogram
  // LiteRT TensorBuffer into audio embeddings LiteRT TensorBuffer.
  // Args:
  //   - executor_settings: The audio executor settings.
  //   - env: The LiteRT environment.
  //   - resources: The model resources.
  // Returns:
  //   A unique pointer to the AudioLiteRtCompiledModelExecutor if successful,
  //   or an error status if failed.
  static absl::StatusOr<std::unique_ptr<AudioLiteRtCompiledModelExecutor>>
  Create(AudioExecutorSettings executor_settings, Environment& env,
         ModelResources& resources);

  // Creates an AudioLiteRtCompiledModelExecutor from the given
  // AudioExecutorSettings and ModelResources, sharing the ownership of
  // `resources`.
  //
  // The same resources can be shared with other executors (e.g. an
  // `EmbeddingLiteRtCompiledModelExecutor` created from the same model), so
  // that each executor can be created and destroyed independently: the
  // resources are released when the last executor using them is destroyed.
  // `env` must outlive the executor.
  //
  // Note: `ModelResources` is not thread-safe, and `Create()` mutates
  // `*resources` (e.g. it lazily loads the models). It must not be called
  // concurrently with other users of the same `ModelResources` instance across
  // threads without external synchronization.
  static absl::StatusOr<std::unique_ptr<AudioLiteRtCompiledModelExecutor>>
  Create(AudioExecutorSettings executor_settings, Environment& env,
         std::shared_ptr<ModelResources> resources);

  // Run the audio encoder and audio adapter models to encode the spectrogram
  // tensor into audio embeddings. It is caller's responsibility to ensure the
  // spectrogram tensor is valid and has the correct shape. It is assumed that
  // all the timestamps in the spectrogram tensor are valid. The input buffer is
  // read-locked for the duration of this call.
  // Args:
  //   - spectrogram_tensor: The float32 spectrogram tensor to encode, in shape
  //     of [..., timestamp, frequency_bins]. It must hold a single sequence
  //     (the leading dimensions must have a product of 1).
  // Returns:
  //   A ExecutorAudioData object containing the audio embeddings and the
  //   number of valid tokens.
  absl::StatusOr<ExecutorAudioData> Encode(
      const TensorBuffer& spectrogram_tensor) override;

  // Run the audio encoder and audio adapter models to encode the spectrogram
  // tensor into audio embeddings. It is caller's responsibility to ensure the
  // spectrogram tensor is valid and has the correct shape.
  // The spectrogram mask is used to indicate the valid timestamps in the
  // spectrogram tensor. Both input buffers are read-locked for the duration of
  // this call.
  // Args:
  //   - spectrogram_tensor: The float32 spectrogram tensor to encode, in shape
  //     of [..., timestamp, frequency_bins]. It must hold a single sequence
  //     (the leading dimensions must have a product of 1).
  //   - spectrogram_mask: The bool or 8-bit integer spectrogram mask to
  //     indicate the valid timestamps in the spectrogram tensor, in shape of
  //     [..., timestamp]. It must hold a single sequence as well.
  // Returns:
  //   A ExecutorAudioData object containing the audio embeddings and the
  //   number of valid tokens.
  absl::StatusOr<ExecutorAudioData> Encode(
      const TensorBuffer& spectrogram_tensor,
      const TensorBuffer& spectrogram_mask);

  // Reset the audio encoder, which will be a stateful object when streaming
  // model is used.
  absl::Status Reset() override { return audio_encoder_->Reset(); }

  // Flush any buffered spectrogram frames from intermediate streaming Encode()
  // calls. Processes remaining frames with zero-padding to produce final
  // audio embeddings. Returns empty ExecutorAudioData (0 tokens) if nothing
  // is buffered.
  absl::StatusOr<ExecutorAudioData> Flush() override;

  // Get the audio executor properties.
  absl::StatusOr<AudioExecutorProperties> GetAudioExecutorProperties()
      const override {
    return executor_properties_;
  }

  // Create a new audio context for the audio executor.
  absl::StatusOr<std::unique_ptr<AudioContext>> CreateNewContext() override;

  // Clone the audio context for the audio executor.
  absl::StatusOr<std::unique_ptr<AudioContext>> CloneContext() override;

  // Clone the audio context from the given audio context.
  absl::StatusOr<std::unique_ptr<AudioContext>> CloneContext(
      const AudioContext& audio_context) override;

  // Restore the audio context for the audio executor.
  absl::Status RestoreContext(
      std::unique_ptr<AudioContext> audio_context) override;

  // Loads the LoRA model into the audio executor.
  absl::Status LoadLoRA(uint32_t lora_id,
                        const ModelAssets& model_assets) override {
    return audio_encoder_->LoadLoRA(lora_id, model_assets);
  }

  // Sets the current LoRA ID to use.
  absl::Status UseLoRA(std::optional<uint32_t> lora_id) override {
    return audio_encoder_->UseLoRA(lora_id);
  }

  absl::Status StartProfiling() override;
  absl::StatusOr<ExecutorStats> StopProfiling() override;

  absl::Status SetRunOptions(RunOptionsFactory run_options_factory) override {
    run_options_factory_ = std::move(run_options_factory);
    return absl::OkStatus();
  }

 private:
  // The Audio Encoder LiteRT CompiledModel wrapper manage the input and
  // output buffers of the audio encoder model. It is not expected to be used
  // directly by the user. It is used by the AudioLiteRtCompiledModelExecutor
  // to encode the spectrogram tensor into audio embeddings. The user should
  // use the AudioLiteRtCompiledModelExecutor instead.
  class AudioEncoder {
   public:
    virtual ~AudioEncoder() = default;

    virtual absl::Status Reset() = 0;

    // Loads the LoRA model into the audio encoder.
    virtual absl::Status LoadLoRA(uint32_t lora_id,
                                  const ModelAssets& model_assets);

    // Sets the current LoRA ID to use.
    virtual absl::Status UseLoRA(std::optional<uint32_t> lora_id);

    virtual bool IsStreaming() const = 0;

    const CompiledModel& GetCompiledModel() const { return compiled_model_; }

    CompiledModel& GetMutableCompiledModel() { return compiled_model_; }

    const absl::flat_hash_map<absl::string_view, TensorBuffer>&
    GetInputBuffersMap() const {
      return input_buffers_map_;
    }

    absl::flat_hash_map<absl::string_view, TensorBuffer>&
    GetMutableInputBuffersMap() {
      return input_buffers_map_;
    }

    const absl::flat_hash_map<absl::string_view, TensorBuffer>&
    GetOutputBuffersMap() const {
      return output_buffers_map_;
    }

    absl::flat_hash_map<absl::string_view, TensorBuffer>&
    GetMutableOutputBuffersMap() {
      return output_buffers_map_;
    }

    const TensorBuffer* GetInputMaskBuffer() const {
      return input_mask_buffer_;
    }

    TensorBuffer* GetMutableInputMaskBuffer() { return input_mask_buffer_; }

    const TensorBuffer& GetInputSpectrogramBuffer() const {
      return *spectrogram_buffer_;
    }

    TensorBuffer& GetMutableInputSpectrogramBuffer() {
      return *spectrogram_buffer_;
    }

    const TensorBuffer* GetOutputMaskBuffer() const {
      return output_mask_buffer_;
    }

    TensorBuffer* GetMutableOutputMaskBuffer() { return output_mask_buffer_; }

    const TensorBuffer& GetOutputFeaturesBuffer() const {
      return *output_features_buffer_;
    }

    TensorBuffer& GetMutableOutputFeaturesBuffer() {
      return *output_features_buffer_;
    }

    LoraManager* GetMutableLoraManager() { return lora_manager_.get(); }

    const std::vector<float>& GetBufferedSpectrogram() const {
      return buffered_spectrogram_;
    }

    std::vector<float>& GetMutableBufferedSpectrogram() {
      return buffered_spectrogram_;
    }

   protected:
    AudioEncoder() = default;

    // Stores `compiled_model`, creates and zero-initializes the signature 0
    // input and output buffer maps, and binds the required spectrogram input
    // and features output buffer pointers.
    absl::Status InitializeBuffers(const Model& model,
                                   CompiledModel compiled_model);

    // Zero-fills all input buffers except LoRA weight buffers and the optional
    // `skip_input_name` buffer.
    absl::Status ClearNonLoraInputBuffers(
        absl::string_view skip_input_name = "");

    CompiledModel compiled_model_;

    // The input buffer for the spectrogram mask.
    TensorBuffer* input_mask_buffer_ = nullptr;
    // The input buffer for the spectrogram tensor.
    TensorBuffer* spectrogram_buffer_ = nullptr;
    // The output buffer for the valid tokens mask.
    TensorBuffer* output_mask_buffer_ = nullptr;
    // The output buffer for the features.
    TensorBuffer* output_features_buffer_ = nullptr;

    // The input names for the audio encoder model.
    std::vector<std::string> input_names_;

    // The output names for the audio encoder model.
    std::vector<std::string> output_names_;

    // The input buffers map for the audio encoder model.
    absl::flat_hash_map<absl::string_view, TensorBuffer> input_buffers_map_;
    // The output buffers map for the audio encoder model.
    absl::flat_hash_map<absl::string_view, TensorBuffer> output_buffers_map_;

    std::unique_ptr<LoraManager> lora_manager_;

    std::vector<float> buffered_spectrogram_;
  };

  // Audio Encoder for static LiteRT model, where the whole audio is provided at
  // once.
  class AudioStaticEncoder : public AudioEncoder {
   public:
    // Create an AudioStaticEncoder to run audio static encoder LiteRT
    // CompiledModel.
    static absl::StatusOr<std::unique_ptr<AudioStaticEncoder>> Create(
        const AudioExecutorSettings& executor_settings, Environment& env,
        const Model* absl_nonnull model, ModelResources& resources);

    absl::Status Reset() override { return ClearNonLoraInputBuffers(); }

    bool IsStreaming() const override { return false; }

   private:
    AudioStaticEncoder() = default;
  };

  // Audio Encoder for streaming LiteRT model, where the audio is provided in
  // streaming fashion.
  //
  // For streaming audio encoder model, the input buffers map contains two
  // parts:
  // 1. The inputs from the new audio segment. It includes
  //  - segment_values: The spectrogram segment.
  //  - segment_mask: The spectrogram mask.
  // 2. The inputs from the internal state. It includes
  //  - prev_features: The previous features.
  //  - prev_mask: The previous mask.
  //  - prev_conv_out_mask: The previous conv out mask.
  //  and for each transformer layer (12 layers for gemma3n):
  //    - prev_q_{layer_idx}: The previous q tensor.
  //    - prev_k_{layer_idx}: The previous k tensor.
  //    - prev_v_{layer_idx}: The previous v tensor.
  //    - conv_padding_{layer_idx}: The conv padding.
  //  and for each subsample layer (2 layers for gemma3n):
  //  - feature_states_{layer_idx}: The feature states.
  //
  // For streaming audio encoder model, the output buffers map contains two
  // parts:
  // 1. The outputs from the new audio segment. It includes
  //  - features: The features.
  //  - mask: The valid tokens mask.
  // 2. The outputs from the internal state, and are used for next round of
  //    input. It includes
  //  - prev_features: The previous features.
  //  - prev_mask: The previous mask.
  //  - prev_conv_out_mask: The previous conv out mask.
  //  and for each transformer layer (12 layers for gemma3n):
  //    - prev_q_{layer_idx}: The previous q tensor.
  //    - prev_k_{layer_idx}: The previous k tensor.
  //    - prev_v_{layer_idx}: The previous v tensor.
  //    - conv_padding_{layer_idx}: The conv padding.
  //  and for each subsample layer (2 layers for gemma3n):
  //  -
  class AudioStreamingEncoder : public AudioEncoder {
   public:
    // Create an AudioStreamingEncoder to run audio streaming encoder LiteRT
    // CompiledModel.
    static absl::StatusOr<std::unique_ptr<AudioStreamingEncoder>> Create(
        const AudioExecutorSettings& executor_settings, Environment& env,
        const Model* absl_nonnull model, ModelResources& resources);

    // Swap the internal state buffers between input and output buffers map, so
    // the previous state will be used for the current state.
    absl::Status SwapInternalStateBuffers();

    absl::Status Reset() override;

    bool IsStreaming() const override { return true; }

    // Returns whether the next encoded chunk is the first chunk of the
    // stream. The first chunk has no previous frames to use as the left
    // context of the subsampling convolution, so it is zero padded.
    //
    // args: none.
    // returns: true if no chunk has been encoded since the last reset.
    bool IsFirstChunk() const;

    // Sets whether the next encoded chunk is the first chunk of the stream.
    //
    // args:
    //   - is_first_chunk: true if no chunk has been encoded yet.
    // returns: none.
    void SetIsFirstChunk(bool is_first_chunk);

    absl::StatusOr<std::unique_ptr<AudioStreamingContext>> CreateNewContext();

    absl::StatusOr<std::unique_ptr<AudioStreamingContext>> CloneContext();

    absl::Status RestoreContext(
        std::unique_ptr<AudioStreamingContext> audio_streaming_context);

   private:
    enum class StateBufferInitMode { kZeroAndOnesPrevMask, kCopyCurrent };

    AudioStreamingEncoder(Environment& env, bool audio_buffering_enabled)
        : env_(env), audio_buffering_enabled_(audio_buffering_enabled) {}

    absl::StatusOr<absl::flat_hash_map<absl::string_view, TensorBuffer>>
    BuildStateBuffersMap(StateBufferInitMode mode) const;

    Environment& env_;
    bool audio_buffering_enabled_ = false;
    bool is_first_chunk_ = true;
  };

  // The Audio Adapter LiteRT CompiledModel wrapper manage the input and
  // output buffers of the audio adapter model. It is not expected to be used
  // directly by the user. It is used by the AudioLiteRtCompiledModelExecutor to
  // encode the audio embeddings into audio soft tokens. The user should use the
  // AudioLiteRtCompiledModelExecutor instead.
  class AudioAdapter {
   public:
    // Create an AudioAdapter to run audio adapter LiteRT CompiledModel.
    static absl::StatusOr<std::unique_ptr<AudioAdapter>> Create(
        const AudioExecutorSettings& executor_settings, Environment& env,
        const Model* absl_nonnull model, ModelResources& resources);

    const CompiledModel& GetCompiledModel() const { return compiled_model_; }

    CompiledModel& GetMutableCompiledModel() { return compiled_model_; }

    const std::vector<TensorBuffer>& GetInputBuffers() const {
      return input_buffers_;
    }

    std::vector<TensorBuffer>& GetMutableInputBuffers() {
      return input_buffers_;
    }

    const TensorBuffer& GetFeaturesBuffer() const { return *features_buffer_; }

    TensorBuffer& GetMutableFeaturesBuffer() { return *features_buffer_; }

    const TensorBuffer* GetMaskBuffer() const { return mask_buffer_; }

    TensorBuffer* GetMutableMaskBuffer() { return mask_buffer_; }

    const std::vector<TensorBuffer>& GetOutputBuffers() const {
      return output_buffers_;
    }
    std::vector<TensorBuffer>& GetMutableOutputBuffers() {
      return output_buffers_;
    }

   private:
    explicit AudioAdapter(CompiledModel compiled_model)
        : compiled_model_(std::move(compiled_model)) {}

    CompiledModel compiled_model_;
    // The input buffers for the audio adapter model.
    std::vector<TensorBuffer> input_buffers_;
    // The input buffers for the input features.
    TensorBuffer* features_buffer_ = nullptr;
    // The input buffer for the input mask.
    TensorBuffer* mask_buffer_ = nullptr;
    // The output buffers for the audio adapter model.
    std::vector<TensorBuffer> output_buffers_;
  };

  explicit AudioLiteRtCompiledModelExecutor(
      AudioExecutorSettings executor_settings,
      AudioExecutorProperties executor_properties, Environment& env,
      std::shared_ptr<ModelResources> resources,
      std::unique_ptr<AudioEncoder> audio_encoder,
      std::unique_ptr<AudioAdapter> audio_adapter, int sequence_length,
      int output_sequence_length, int spectrogram_feature_dimensions,
      int projected_audio_embedding_dimensions, int audio_embedding_dimensions,
      int encoder_shrinking_factor)
      : sequence_length_(sequence_length),
        output_sequence_length_(output_sequence_length),
        spectrogram_feature_dimensions_(spectrogram_feature_dimensions),
        projected_audio_embedding_dimensions_(
            projected_audio_embedding_dimensions),
        audio_embedding_dimensions_(audio_embedding_dimensions),
        encoder_shrinking_factor_(encoder_shrinking_factor),
        executor_settings_(std::move(executor_settings)),
        executor_properties_(std::move(executor_properties)),
        env_(env),
        resources_(std::move(resources)),
        audio_encoder_(std::move(audio_encoder)),
        audio_adapter_(std::move(audio_adapter)) {}

  // Run the audio encoder and audio adapter models to encode the spectrogram
  // tensor into audio embeddings.
  // Args:
  //   - spectrogram_tensor: The spectrogram tensor buffer to encode.
  //   - spectrogram_mask: Optional spectrogram mask to indicate the valid
  //   timestamps. When nullopt, all frames in `spectrogram_tensor` are valid.
  //   - projected_audio_embeddings: The output buffer for the projected audio
  //   embeddings to write into.
  //   - audio_embeddings: The output buffer for the audio
  //   embeddings (conformer output before adapter) to write into.
  // Returns:
  //   The number of valid tokens in the audio embeddings.
  absl::StatusOr<int> EncodeInternal(
      absl::Span<const float> spectrogram_tensor,
      std::optional<absl::Span<const uint8_t>> spectrogram_mask,
      absl::Span<float> projected_audio_embeddings,
      absl::Span<float> audio_embeddings);

  // Prepends any buffered streaming spectrogram frames and encodes the
  // spectrogram span (and optional mask span, where nullopt means all
  // `input_sequence_length` frames are valid).
  absl::StatusOr<ExecutorAudioData> EncodeSpectrogramData(
      absl::Span<const float> spectrogram_span,
      std::optional<absl::Span<const uint8_t>> spectrogram_mask_span,
      int input_sequence_length);

  // Encode the spectrogram tensor and optional mask tensor into audio
  // embeddings.
  // Args:
  //   - spectrogram_host_buffer: The spectrogram host buffer to encode.
  //   - spectrogram_mask_host_buffer: Optional mask indicating the valid
  //   timestamps. When nullopt, all `total_frames` frames are valid.
  //   - total_frames: The total number of frames in the spectrogram tensor.
  //   - is_flush: Whether the encode is a flush operation.
  // Returns:
  //   The ExecutorAudioData if successful, or an error status if failed.
  absl::StatusOr<ExecutorAudioData> EncodeSpecsAndMasks(
      absl::Span<const float> spectrogram_host_buffer,
      std::optional<absl::Span<const uint8_t>> spectrogram_mask_host_buffer,
      int total_frames, bool is_flush);

  struct LockedTensor {
    ::litert::TensorBuffer tensor;
    std::optional<::litert::TensorBufferScopedLock> lock;
    float* ptr;

    LockedTensor(::litert::TensorBuffer t, ::litert::TensorBufferScopedLock l,
                 float* p)
        : tensor(std::move(t)), lock(std::move(l)), ptr(p) {}
  };

  absl::StatusOr<LockedTensor> CreateAndLockAudioTensor(int num_tokens,
                                                        int dimensions);

  enum class AudioSubmodelKind {
    kStaticEncoder,
    kStreamingEncoder,
    kAdapter,
  };

  // Declared as a private static member because `CompiledModel::Create(env,
  // LiteRtModel, options)` is `protected` and friends this executor class.
  static absl::StatusOr<CompiledModel> CompileAudioSubmodel(
      AudioSubmodelKind kind, const AudioExecutorSettings& executor_settings,
      Environment& env, const Model& model, ModelResources& resources);

  // Returns whether `consumer` should take `producer` directly as its input
  // buffer instead of a host copy made by the executor.
  static bool ShouldShareProducerBuffer(TensorBufferType producer_type,
                                        size_t producer_packed_size,
                                        TensorBufferType consumer_type,
                                        size_t consumer_packed_size);
  static absl::StatusOr<bool> ShouldShareProducerBuffer(
      const TensorBuffer& producer, const TensorBuffer& consumer);

  friend class AudioLiteRtCompiledModelExecutorTest;

  int sequence_length_;
  int output_sequence_length_;
  int spectrogram_feature_dimensions_;
  int projected_audio_embedding_dimensions_;
  int audio_embedding_dimensions_;
  int encoder_shrinking_factor_;
  AudioExecutorSettings executor_settings_;
  AudioExecutorProperties executor_properties_;
  /// The LiteRT environment.
  Environment& env_;
  // Keeps the model resources alive if they are owned (or shared) by this
  // executor. Declared before the encoder and adapter, which refer to the
  // resources, so that they are destroyed first.
  std::shared_ptr<ModelResources> resources_;
  std::unique_ptr<AudioEncoder> audio_encoder_;
  std::unique_ptr<AudioAdapter> audio_adapter_;

  std::optional<ExecutorStats> latency_stats_;

  // The factory of the LiteRT options of every model run (see
  // SetRunOptions()), or empty to use the compile-time options.
  RunOptionsFactory run_options_factory_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_AUDIO_LITERT_COMPILED_MODEL_EXECUTOR_H_
