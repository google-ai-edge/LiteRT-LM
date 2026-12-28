# LiteRT-LM Streaming Multimodality Model Examples

This folder contains an **experimental** effort (aka **"LiteRT Omni"**) inside
LiteRT-LM to provide **rich model examples**, enabling LiteRT to run complex
**streaming multimodality models** from a single `.litertlm` model file. It
expands LiteRT-LM to run diverse models—such as **ASR**, **TTS**, **Diffusion**,
and more.

It exposes a single, modality-agnostic C++ interface (`OmniEngine` and
`OmniSession`) and a single command-line runner (`//omni:omni_runner`) that runs
every supported model across **CPU**, **GPU**, and **NPU** backends. It can
accept **Any input** (audio, text, and vision) and produce **Any output**.

Today it supports **Automatic Speech Recognition (ASR)**, **Text-to-Speech
(TTS)**, and **Text-to-Image** generation, and more models are coming.
Pre-converted on-device models are available in the Hugging Face
[`litert-community`](https://huggingface.co/litert-community).

## Supported Models

<!-- mdformat off(GitHub does not render multi-line table rows) -->

| Modality | Model Name (`--model_name`) | Hugging Face (`litert-community`) | Bazel Target | Input | Output |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Speech-to-Text** | `parakeet-tdt-0.6b-v3` | [parakeet-tdt-0.6b-v3](https://huggingface.co/litert-community/parakeet-tdt-0.6b-v3) | `//omni/speech2text:parakeet_tdt` | `AudioInputMetadata` + `AudioInput` | `TextOutput` |
| **Speech-to-Text** | `parakeet-ctc-0.6b` | [parakeet-ctc-0.6b](https://huggingface.co/litert-community/parakeet-ctc-0.6b) | `//omni/speech2text:parakeet_ctc` | `AudioInputMetadata` + `AudioInput` | `TextOutput` |
| **Speech-to-Text** | `whisper-tiny` | [whisper-tiny](https://huggingface.co/litert-community/whisper-tiny) | `//omni/speech2text:whisper` | `AudioInputMetadata` + `AudioInput` | `TextOutput` |
| **Speech-to-Text** | `qwen3-asr-0.6b` | [Qwen3-ASR-0.6B](https://huggingface.co/litert-community/Qwen3-ASR-0.6B) | `//omni/speech2text:qwen3_asr` | `AudioInputMetadata` + `AudioInput` | `TextOutput` |
| **Speech-to-Text** | `moonshine-tiny` | [moonshine-tiny](https://huggingface.co/litert-community/moonshine-tiny) | `//omni/speech2text:moonshine` | `AudioInputMetadata` + `AudioInput` | `TextOutput` |
| **Text-to-Speech** | `kokoro` (`kokoro-82m`) | [Kokoro-82M](https://huggingface.co/litert-community/Kokoro-82M) | `//omni/text2speech:kokoro` | `TextInput` | `AudioOutput` |
| **Text-to-Speech** | `qwen3-tts` | [Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/litert-community/Qwen3-TTS-12Hz-0.6B-Base) | `//omni/text2speech:qwen3_tts` | `TextInput` | `AudioOutput` |
| **Text-to-Image** | `bonsai-flux2` | [Bonsai-Image-ternary-4B](https://huggingface.co/litert-community/Bonsai-Image-ternary-4B) | `//omni/text2image:bonsai_flux2` | `ImageGenInputMetadata` *(optional)* + `TextInput` | `ImageOutput` |
| **Text-to-Image** | `flux2-klein` (`flux.2-klein-4b`) | [FLUX.2-klein-4B-LiteRT](https://huggingface.co/litert-community/FLUX.2-klein-4B-LiteRT) | `//omni/text2image:flux2_klein` | `ImageGenInputMetadata` *(optional)* + `TextInput` | `ImageOutput` |
| **Any-to-Any** | `minicpm-o-4.5` (`openbmb/MiniCPM-o-4_5`) | [MiniCPM-o-4_5](https://huggingface.co/openbmb/MiniCPM-o-4_5) | `//omni/any2any:minicpm_o` | `TextInput`, `ImageInput`, and/or `AudioInput` | `TextOutput` + `AudioOutput` |
| **Any-to-Any** | `qwen2.5-omni-3b` (`Qwen/Qwen2.5-Omni-3B`) | [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) | `//omni/any2any:qwen_omni_cc` | `TextInput`, `ImageInput`, and/or `AudioInput` | `TextOutput` + `AudioOutput` |

<!-- mdformat on -->

--------------------------------------------------------------------------------

## 1. Quick Start: Build and Run `omni_runner`

Run the commands below from the root of the LiteRT-LM GitHub repository (see
[Build and Run](https://github.com/google-ai-edge/LiteRT-LM/blob/main/docs/getting-started/build-and-run.md)
for prerequisites: Bazel from `.bazelversion`, and Android NDK r28b+ for Android
builds).

### Build once (Linux / macOS)

```sh
bazel build //omni:omni_runner
```

### Run ASR, TTS, or Text-to-Image with the same binary

`omni_runner` selects the task automatically from your input flags
(`--audio_path` for ASR, `--text` for TTS or Text-to-Image) and infers
`--model_name` from `--model_path` (file name or parent directory) when omitted:

```sh
# 1. Automatic Speech Recognition (ASR): WAV -> text transcript
bazel-bin/omni/omni_runner \
    --model_path=/path/to/parakeet-tdt-0.6b-v3.litertlm \
    --audio_path=runtime/components/testdata/audio_sample.wav

# 2. Text-to-Speech (TTS): text -> 24 kHz WAV file
bazel-bin/omni/omni_runner \
    --model_path=/path/to/kokoro.litertlm \
    --language=en-US \
    --text="Hello from LiteRT-Omni, running with a unified multimodal API." \
    --output_path=/tmp/hello.wav

# 3. Text-to-Image: text prompt -> PNG image
bazel-bin/omni/omni_runner \
    --model_path=/path/to/bonsai-flux2.litertlm \
    --text="A red fox sitting in fresh snow at sunrise" \
    --img_size=256 --steps=4 \
    --output_path=/tmp/fox.png

# 4. Any-to-Any (Multimodal LLM): image/audio/text -> text (+ optional audio)
bazel-bin/omni/omni_runner \
    --model_path=/path/to/minicpm-o-4.5.litertlm \
    --image_path=/path/to/photo.jpg \
    --text="Describe this image in detail." \
    --generate_audio=true \
    --output_path=/tmp/response.wav
```

### Run on Android (CPU & GPU)

```sh
export ANDROID_NDK_HOME=/path/to/android-ndk
bazel build --config=android_arm64 //omni:omni_runner

DEVICE_DIR=/data/local/tmp/omni
adb shell mkdir -p $DEVICE_DIR
adb push bazel-bin/omni/omni_runner \
    prebuilt/android_arm64/*.so \
    /path/to/parakeet-tdt-0.6b-v3.litertlm \
    /path/to/kokoro.litertlm \
    runtime/components/testdata/audio_sample.wav \
    $DEVICE_DIR

# ASR on Android GPU (compiled GPU programs & weights are cached in --cache_dir)
adb shell LD_LIBRARY_PATH=$DEVICE_DIR $DEVICE_DIR/omni_runner \
    --backend=gpu \
    --cache_dir=$DEVICE_DIR/cache \
    --model_path=$DEVICE_DIR/parakeet-tdt-0.6b-v3.litertlm \
    --audio_path=$DEVICE_DIR/audio_sample.wav

# TTS on Android CPU
adb shell $DEVICE_DIR/omni_runner \
    --model_path=$DEVICE_DIR/kokoro.litertlm \
    --language=en-US \
    --text="Hello from LiteRT-Omni on Android." \
    --output_path=$DEVICE_DIR/hello.wav
```

### Common `omni_runner` Flags

<!-- mdformat off(GitHub does not render multi-line table rows) -->

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model_path` | `""` | Path to a `.litertlm` package or model directory. |
| `--model_name` | *(inferred)* | Model name (e.g., `parakeet-tdt-0.6b-v3`, `kokoro`, `bonsai-flux2`, `minicpm-o-4.5`, `qwen2.5-omni-3b`). |
| `--backend` | `"cpu"` | Hardware accelerator: `cpu`, `gpu`, or `npu`. |
| `--cache_dir` | `"/tmp/omni_cache"` | Directory for downloaded models and serialized GPU/XNNPack/NPU caches. |
| `--litert_dispatch_lib_dir` | `""` | Directory containing LiteRT NPU dispatch and compiler plugin shared libraries (defaults to the model file's parent directory when empty). |
| `--npu_allow_cpu_fallback` | `false` | On NVIDIA NPU (Text-to-Image), allow CPU fallback instead of failing when a graph is not fully accelerated. |
| `--audio_path` | `""` | Input WAV file for ASR or Any-to-Any. |
| `--image_path` | `""` | Input PNG/JPEG/BMP image file for Any-to-Any. |
| `--text` | `""` | Input text prompt for TTS, Text-to-Image, or Any-to-Any. |
| `--output_path` | `""` | Output file path (`.wav` for TTS/Any-to-Any audio, `.png` for Text-to-Image/Any-to-Any image, or optional `.txt` for ASR/Any-to-Any text). |
| `--generate_audio` | `false` | Synthesize speech audio output in addition to text for Any-to-Any models. |
| `--generate_image` | `false` | Generate an output image instead of text for Any-to-Any models. |
| `--system_prompt` | *(model default)* | Optional system prompt override for Any-to-Any models. |
| `--max_new_tokens` | *(model default)* | Optional maximum number of text tokens to generate for Any-to-Any models. |
| `--max_tts_tokens` | *(model default)* | Optional maximum number of TTS audio frames to generate for Any-to-Any models. |
| `--temperature` | *(model default)* | Optional sampling temperature for Any-to-Any text generation. |
| `--tts_temperature` | *(model default)* | Optional TTS audio token sampling temperature for Any-to-Any models. |
| `--tts_top_k` | *(model default)* | Optional TTS audio token top-k sampling limit for Any-to-Any models. |
| `--cfg_weight` | *(model default)* | Optional classifier-free guidance weight for Any-to-Any image generation. |
| `--image_temperature` | *(model default)* | Optional sampling temperature for Any-to-Any image token generation. |
| `--language` / `--voice` | `""` / `""` | Optional TTS / Any-to-Any language code (BCP-47; defaults to `"en-US"` for TTS and model default for Any-to-Any) and optional voice ID (e.g., `af_heart`, `Chelsie`, `Ethan`). |
| `--img_size` / `--steps` / `--seed` | `0` / `4` / `42` | Text-to-Image resolution (`0` uses the bundle's static size; non-zero mismatches fail before compilation), denoising steps, and random seed (`--seed=0` is honoured; `--seed` is also used for Any-to-Any image generation). |
| `--num_images` | `1` | Number of images to generate in one Text-to-Image session (`<stem>_<iii>.<ext>` output naming for `N > 1`, preserving extension or defaulting to `.png`; image `i` uses seed `--seed + i`). |
| `--prompts_file` | `""` | UTF-8 file with one Text-to-Image prompt per line (image `i` uses line `i mod P`). |
| `--init_latent_path` | `""` | Float32 little-endian C-order `.npy` (v1/v2/v3) of shape `(K, 128, H/16, W/16)` (`K >= 1`) supplying deterministic initial denoiser latents (`i mod K`) instead of RNG. |
| `--final_latent_path` | `""` | Debug-only: saves final denoised latents (after the last step, before BN denormalization and unpatchify) as NPY 1.0 `'<f4'` `(1, 128, H/16, W/16)` (`<stem>_<iii>.<ext>` for `N > 1`, preserving extension or defaulting to `.npy`). |
| `--stage_dump_dir` | `""` | Debug-only (Text-to-Image): writes `init_latent.npy` and every graph invocation's output tensors as NPY 1.0 `'<f4'` files under `<dir>/img<iii>/`. Timings of a dump run are not valid. |

<!-- mdformat on -->

### Running FLUX.2-klein on NVIDIA NPU (TensorRT-RTX)

When `--backend=npu` is used with a dispatch library directory containing
`libLiteRtDispatch_Nvidia.so` (or `libLiteRtDispatch_Nvidia.dll` on Windows),
LiteRT-Omni automatically enables the NVIDIA TensorRT-RTX compilation and
dispatch path:

```sh
# Point the loader at the NVIDIA compiler/dispatch libraries and TensorRT-RTX
# runtime, and specify a writable --cache_dir for persisted TensorRT plans.
LITERT_NVIDIA_TENSORRT_RTX_LIBRARY=/path/to/TensorRT-RTX/lib/libtensorrt_rtx.so.1 \
LD_LIBRARY_PATH=/path/to/nvidia_libs:/path/to/TensorRT-RTX/lib \
omni_runner \
    --model_name=flux2-klein \
    --model_path=/path/to/flux2-klein-4b.litertlm \
    --backend=npu \
    --litert_dispatch_lib_dir=/path/to/nvidia_libs \
    --cache_dir=/tmp/flux2_nv_cache \
    --steps=4 --seed=42 \
    --text="A red fox sitting in fresh snow at sunrise" \
    --output_path=/tmp/fox.png
```

Key behaviors for Text-to-Image on NVIDIA NPU:

*   **Persistent disk caches**: `OmniRegistry` configures LiteRT's
    `kCompilerCacheDir` and sets `LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR`,
    `LITERT_NVIDIA_DISPATCH_RUNTIME_CACHE_DIR`, and `CUDA_CACHE_PATH` under
    `<cache_dir>/nvidia/{aot,runtime,cuda}` (preserving any caller-supplied
    values). FLUX.2 on NVIDIA NPU requires a writable cache directory;
    `--cache_dir=:nocache` or an unwritable/unresolved cache directory is
    rejected with `InvalidArgumentError` (or `PermissionDeniedError` for an
    explicit unwritable `--cache_dir`).
*   **Strict full acceleration by default**: Each of the 12 FLUX.2-klein graphs
    (3 text encoder shards, 8 DiT chunks, 1 VAE decoder) compiles with
    `LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=diffusion` (scoped to compilation
    and restored via RAII) and rejects partial acceleration, failing engine
    creation naming the failing graph. Pass `--npu_allow_cpu_fallback` to allow
    CPU fallback. Every graph emits an `OMNI_NPU_GRAPH
    {"name":...,"fully_accelerated":true|false}` info line on stderr.
*   **Warm multi-image benchmarking & machine-readable output**: Before engine
    creation, Text-to-Image runs print one flushed `OMNI_T2I_CONFIG {...}` JSON
    line to stdout (including sorted `LITERT_NVIDIA_*` environment variables).
    Each generated image prints one `OMNI_T2I_TIMING
    {"img_size":..,"steps":..,"seed":..,"init_ms":..,"text_encode_ms":..,"denoise_step_ms":[..],"vae_decode_ms":..,"total_ms":..}`
    JSON line to stdout. Use `--num_images=N` with `--prompts_file` and
    `--init_latent_path` to reuse one engine and session across warmup and timed
    images.
*   **Device-resident CUDA buffers**: Inter-shard buffers in the FLUX.2-klein
    text encoder and denoiser stay resident in CUDA memory by default. Set
    `LITERT_NVIDIA_OMNI_DEVICE_RESIDENT=0` (or `false`) to revert to host
    staging buffers for A/B debugging.
*   **Debug tensor dumps**: Use `--final_latent_path` to capture denoised
    latents (NCHW `[1, C, H/16, W/16]`) before VAE decoding, or
    `--stage_dump_dir=<dir>` to dump every graph's outputs
    (`<dir>/img<iii>/<nnn>_<resource>__<output>.npy` and packed `[1, tokens, C]`
    `<dir>/img<iii>/init_latent.npy`) for offline CPU-vs-NPU comparison.
    **Timings recorded during a `--stage_dump_dir` run are not valid** for
    benchmarking because every intermediate tensor is read back and written to
    disk.

--------------------------------------------------------------------------------

## 2. C++ API Quick Start

Every modality in LiteRT-Omni shares the exact same workflow:

1.  Create an `OmniEngine` once with your model name/path and `Settings`.
2.  Create a lightweight `OmniSession` connected to a `PushInputSource`.
3.  Push `OmniSession::Input` items (`AudioInput` or `TextInput`) and pull
    `OmniSession::Output` items (`TextOutput`, `AudioOutput`, or `ImageOutput`)
    via `ProcessNext()` and `Flush()`.

```cpp
#include "omni/omni_engine.h"
#include "omni/omni_session.h"

using ::litert::omni::OmniEngine;
using ::litert::omni::OmniSession;
using ::litert::omni::PushInputSource;

// 1. Load the engine once (model_name can be "parakeet-tdt-0.6b-v3",
//    "kokoro", "bonsai-flux2", etc.).
OmniEngine::Settings settings{
    .backend = OmniEngine::Settings::Backend::kGpu,
    .cache_dir = "/tmp/omni_cache",
    .model_path = "/path/to/model.litertlm",
};
ABSL_ASSIGN_OR_RETURN(auto engine, OmniEngine::Create("kokoro", settings));

// 2. Create a streaming session with a PushInputSource.
auto input_source = std::make_unique<PushInputSource>();
PushInputSource* raw_input = input_source.get();
ABSL_ASSIGN_OR_RETURN(auto session,
                      engine->CreateSession(std::move(input_source)));

// 3. Push inputs (TextInput for TTS / Text2Image, or AudioInput for ASR).
ABSL_RETURN_IF_ERROR(raw_input->PushInput(
    OmniSession::TextInput{.text = "Hello from LiteRT-Omni."}));
raw_input->Finish();

// 4. Pull outputs until the stream ends, then flush any trailing output.
while (true) {
  auto next = session->ProcessNext();
  if (!next.ok()) {
    if (absl::IsOutOfRange(next.status()) || absl::IsNotFound(next.status())) {
      ABSL_ASSIGN_OR_RETURN(auto tail, session->Flush());
      // Handle `tail` (TextOutput, AudioOutput, or ImageOutput)...
      break;
    }
    return next.status();
  }
  // Handle `*next` (TextOutput, AudioOutput, or ImageOutput)...
}
```

### Selective Linking to Minimize Binary Size

`//omni:omni_runner` links all supported ASR, TTS, and Text-to-Image model
targets so a single binary can run any model. In your own application, you can
depend on `//omni:omni_engine` and link **only** the specific model target(s)
you need from the [Supported Models](#supported-models) table above (e.g., only
`//omni/speech2text:parakeet_tdt`), avoiding pulling unused model
implementations or dependencies into your final binary or shared library:

```python
cc_binary(
    name = "my_asr_app",
    srcs = ["my_asr_app.cc"],
    deps = [
        "//omni:omni_engine",
        "//omni:omni_session",
        "//omni/speech2text:parakeet_tdt",  # Link only Parakeet-TDT
    ],
)
```

To build a standalone CLI runner that reuses `omni_runner`'s flags and workflow
while linking **only** your selected or out-of-tree `alwayslink = 1` model
libraries (without pulling in built-in Omni models), use the
`omni_runner_binary` macro (replace `//omni:omni_runner.bzl` with
`@litert_lm//omni:omni_runner.bzl` from an external repository):

```python
load("//omni:omni_runner.bzl", "omni_runner_binary")

omni_runner_binary(
    name = "my_custom_runner",
    models = [":my_custom_model"],  # alwayslink = 1 registering via OmniRegistry
)
```

Out-of-tree models can also store architecture-specific parameters in the
`google.protobuf.Any custom_model` field of `Speech2TextModelType`,
`Text2SpeechModelType`, `ImageGenModelType`, or `Any2AnyModelType` without
modifying LiteRT-LM's core metadata protos.

--------------------------------------------------------------------------------

## 3. Core Architecture

*   **`OmniEngine`** (`omni_engine.h`): Heavyweight, thread-safe engine that
    owns compiled LiteRT models, tokenizers, hardware accelerator environments
    (CPU, GPU, NPU), and worker thread pools. Creating an `OmniEngine` performs
    one-time model resolution and accelerator compilation.
*   **`OmniSession`** (`omni_session.h`): Lightweight, stateful streaming
    session created by `OmniEngine::CreateSession`. Multiple sessions can be
    created from a single `OmniEngine` with per-session configuration overrides:
    *   **Synchronous pulling**: Call `ProcessNext()` in a loop until
        `absl::OutOfRangeError` / `absl::NotFoundError`, then call `Flush()`.
    *   **Asynchronous streaming**: Call `ProcessAsync(callback)` to run stages
        concurrently on the engine's thread pool and receive `Output` chunks via
        callback.
*   **`MultiStagedSession` & `Stage<T>`** (`multi_staged_session.h`,
    `base/stage.h`): Composable pipeline engine that connects typed stages:
    *   **ASR**: `AudioSource` → `AudioPreprocessor` → `SpeechRecognizer` →
        `Detokenizer` → `TextMerger`
    *   **TTS**: `StreamTextSource` → `TextFrontend` → `AcousticModel` →
        `Vocoder`
    *   **Text-to-Image**: `PromptSource` → `TextEncoderStage` → `Denoiser` →
        `ImageDecoder`

--------------------------------------------------------------------------------

## 4. Three-Layer Configuration & Metadata

LiteRT-Omni separates runtime settings, model-intrinsic metadata, and per-stream
session configuration into three layers:

1.  **Layer 1 — Engine Settings & Factory Defaults** (`OmniEngine::Settings`,
    `OmniSessionFactory`):
    *   Hardware backend (`kCpu`, `kGpu`, `kNpu`), thread count, `cache_dir`,
        `model_path`, and fallback model/session defaults provided by the
        model's `SessionFactory`.
2.  **Layer 2 — `.litertlm` Package Metadata** (embedded in `.litertlm` files):
    *   `Speech2TextMetadata`, `Text2SpeechMetadata`, `Text2ImageMetadata`:
        Model-intrinsic parameters packaged with the weights (e.g., sample rate,
        mel spectrogram config, special token IDs).
3.  **Layer 3 — Session Config** (passed to `OmniEngine::Create`):
    *   `Speech2TextSessionConfig` (overlap ratio, text merger type),
        `Text2SpeechSessionConfig` (language, voice), `Text2ImageSessionConfig`
        (width, height, inference steps, seed).

```cpp
// Configure TTS voice and language when creating the engine:
litert::lm::proto::Text2SpeechSessionConfig tts_config;
tts_config.set_language("en-US");
tts_config.set_voice("af_heart");

ABSL_ASSIGN_OR_RETURN(
    auto engine,
    OmniEngine::Create("kokoro", settings, &tts_config));
```

--------------------------------------------------------------------------------

## 5. Extending LiteRT-Omni: Registering Custom Models

`OmniRegistry` (`omni_registry.h`) decouples `OmniEngine` from concrete model
implementations. To add a new model, implement an `OmniSessionFactory` and
register a `RegistrySpec` with `OmniRegistry::Get().RegisterSessionFactory`:

*   **`model_names`**: Canonical model name followed by any aliases.
*   **`get_session_factory`**: Callback that compiles shared model resources and
    returns an `OmniSessionFactory`.
*   **`session_config_type_id`**: Short key (`"Speech2Text"`, `"Text2Speech"`,
    `"Text2Image"`, which expands to `"litert.lm.proto.<Key>SessionConfig"` and
    `"litert.lm.proto.<Key>Metadata"`) or full proto type name.
*   **`model_remote_url`** *(optional)*: Default URL for automatic download when
    no local `model_path` is supplied.

```cpp
namespace litert::omni::asr {
namespace {

constexpr absl::string_view kModelNames[] = {
    "parakeet-tdt-0.6b-v3",
    "parakeet-tdt",
};

absl::StatusOr<std::unique_ptr<OmniSessionFactory>>
GetParakeetTdtSessionFactory(
    absl::string_view model_name, const OmniEngine::Settings& settings,
    const MessageLite* absl_nullable session_config,
    const MessageLite* absl_nullable metadata,
    ::litert::Environment& env, ::litert::Options& options,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  // Compile shared models/tokenizers once and return an OmniSessionFactory.
}

[[maybe_unused]] const bool kParakeetTdtRegistered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &GetParakeetTdtSessionFactory,
      .session_config_type_id = "Speech2Text",
      .model_remote_url =
          "https://huggingface.co/litert-community/parakeet-tdt-0.6b-v3/"
          "resolve/main/parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm",
  }));
  return true;
}();

}  // namespace
}  // namespace litert::omni::asr
```

> **Note on Static Registration**: Set `alwayslink = 1` on the `cc_library`
> target in `BUILD` so the linker retains the self-registration translation unit
> when linking binaries like `//omni:omni_runner`.

### Running Unit Tests

```sh
bazel test //omni/...
```
