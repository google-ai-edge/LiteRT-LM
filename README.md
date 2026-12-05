# LiteRT-LM

LiteRT-LM is Google's **production-ready** orchestration layer to run LLMs with
LiteRT, engineered for **high-performance**, **cross-platform** execution.

🔗 [Product Website](https://ai.google.dev/edge/litert-lm) | 💬✨
[Chat Demo](https://google-ai-edge.github.io/LiteRT-LM/web_demos/chat/index.html) | 🔎✨ [Embedding Demo](https://google-ai-edge.github.io/LiteRT-LM/web_demos/embedding_search/index.html) | 🚀✨ [Qwen 4 Demo](https://huggingface.co/blog/litert-community/qwen4-in-litertlm)

## 🔥 What's New: v0.20.0

-   * **NPU Executor Metadata & Default Behavior Change**:
    * Added `LlmNpuExecutorMetadata` to `ExecutorMetadata` proto and updated the
      runtime to resolve unset NPU execution flags
      (`enable_neon_for_npu_greedy_sampling, use_hw_masking_for_npu,
      use_hw_cache_update_for_npu, use_hw_ple_for_npu`) from `.litertlm`
      bundle metadata.
    * **Behavior Change**: Handwritten NPU components now default to disabled
      unless enabled in bundle metadata or runtime flags (except KV-cache
      updates on ring-buffer models).
-   * **Python 3.10 support is deprecated**. Python 3.10 reached upstream
    end-of-life on 2026-10-01 ([PEP 619](https://peps.python.org/pep-0619/)).
    Importing `litert_lm` on Python 3.10 now emits a `FutureWarning`.
    **0.20.0 is the last release that supports Python 3.10**. The next release
    (0.21.0) will require Python ≥ 3.11 and will no longer publish `cp310`
    wheels. If you are on Python 3.10, upgrade to 3.11 or newer, or pin
    `litert-lm==0.20.*`.
-   * **Benchmark init time**: No longer counts engine creation twice in the C,
    Kotlin, Swift and Python APIs and litert-lm benchmark.
-   * **litert_lm_main**: Now stops each reply after --max_output_tokens tokens
    when the flag is above 0.
-   * **Reproducible .litertlm builds**: With SOURCE_DATE_EPOCH set, litert-lm-builder
    now writes byte-identical files from the same inputs and uuid.

👉 Try Gemma4-E4B with MTP on Linux, macOS, Windows or Raspberry Pi with the
[LiteRT-LM CLI](https://ai.google.dev/edge/litert-lm/cli):

```bash
litert-lm run  \
   --from-huggingface-repo=litert-community/gemma-4-E4B-it-litert-lm \
   gemma-4-E4B-it.litertlm \
   --backend=gpu \
   --speculative-decoding=on \
   --prompt="What is the capital of France?"
```

👉 **New:** Run **Qwen4-35B-A3B** (multimodal MoE, tool calling, up to 1M
context) locally from a single `.litertlm` file — see the
[Blog Walkthrough](https://huggingface.co/blog/litert-community/qwen4-in-litertlm)
and [Model Card](https://huggingface.co/litert-community/Qwen4-35B-A3B).

## 🌟 Key Features

-   📱 **Cross-Platform Support**: Android, iOS, Web, Desktop, and IoT (e.g.
    Raspberry Pi).
-   🚀 **Hardware Acceleration**: Peak performance via GPU and NPU accelerators.
-   👁️ **Multi-Modality**: Support for vision and audio inputs.
-   🔧 **Tool Use**: Function calling support for agentic workflows.
-   📚 **Broad Model Support**: Gemma, Llama, Phi-4, Qwen, and more.

![](./docs/api/kotlin/demo.gif)

--------------------------------------------------------------------------------

## 🚀 Production-Ready for Google's Products

LiteRT-LM powers on-device GenAI experiences in **Chrome**, **Chromebook Plus**,
**Pixel Watch**, and more.

You can also try the
[Google AI Edge Gallery](https://github.com/google-ai-edge/gallery) app to run
models immediately on your device.

**Install the app today from Google Play**                                                                                                                                                                                           | **Install the app today from App Store**
:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: | :--------------------------------------:
<a href='https://play.google.com/store/apps/details?id=com.google.ai.edge.gallery'><img alt='Get it on Google Play' height="120" src='https://play.google.com/intl/en_us/badges/static/images/badges/en_badge_web_generic.png'/></a> | <a href="https://apps.apple.com/us/app/google-ai-edge-gallery/id6749645337?itscg=30200&itsct=apps_box_badge&mttnsubad=6749645337" style="display: inline-block;"> <img src="https://toolbox.marketingtools.apple.com/api/v2/badges/download-on-the-app-store/black/en-us?releaseDate=1771977600" alt="Download on the App Store" style="width: 246px; height: 90px; vertical-align: middle; object-fit: contain;" /></a>

### 📰 Blogs & Announcements

Link                                                                                                                                                                                                                        | Description
:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------
[Bringing Qwen 4 to Your Laptop: 1M Context Local Agentic Workflows with LiteRT-LM](https://huggingface.co/blog/litert-community/qwen4-in-litertlm)                                                                          | Run Qwen4-35B-A3B locally across Metal, NVIDIA TensorRT-RTX, and WebGPU from a single `.litertlm` package ([Model Card](https://huggingface.co/litert-community/Qwen4-35B-A3B)).
[Bringing Gemma 4 12B to your Laptop: Unlocking Local, Agentic Workflows with Google AI Edge](https://developers.googleblog.com/bringing-gemma-4-12b-to-your-laptop-unlocking-local-agentic-workflows-with-google-ai-edge/) | Bring agentic, multimodal AI capabilities to everyday laptops, enabling local data processing and visual insight generation.
[Blazing-fast on-device GenAI with LiteRT-LM](https://developers.googleblog.com/blazing-fast-on-device-genai-with-litert-lm/)                                                                                               | Unlock Gemma 4's full potential with blazing speed and incredible efficiency using newly added Swift, JavaScript, and Flutter APIs.
[Accelerating Gemma 4: faster inference with multi-token prediction drafters](https://blog.google/innovation-and-ai/technology/developers-tools/multi-token-prediction-gemma-4/)                                            | An overview of how Multi-Token Prediction (MTP) drafters are making Gemma 4 models up to 3x faster at inference.
[Bring state-of-the-art agentic skills to the edge with Gemma 4](https://developers.googleblog.com/bring-state-of-the-art-agentic-skills-to-the-edge-with-gemma-4/)                                                         | Deploy Gemma 4 in-app and across a broader range of devices with stellar performance and broad reach using LiteRT-LM.
[On-device GenAI in Chrome, Chromebook Plus and Pixel Watch](https://developers.googleblog.com/on-device-genai-in-chrome-chromebook-plus-and-pixel-watch-with-litert-lm/)                                                   | Deploy language models on wearables and browser-based platforms using LiteRT-LM at scale.
[On-device Function Calling in Google AI Edge Gallery](https://developers.googleblog.com/on-device-function-calling-in-google-ai-edge-gallery/)                                                                             | Explore how to fine-tune FunctionGemma and enable function calling capabilities powered by LiteRT-LM Tool Use APIs.
[Google AI Edge small language models, multimodality, and function calling](https://developers.googleblog.com/google-ai-edge-small-language-models-multimodality-rag-function-calling/)                                     | Latest insights on RAG, multimodality, and function calling for edge language models.

--------------------------------------------------------------------------------

## 🏃 Quick Start

### 🔗 Key Links

-   👉 [Technical Overview](https://ai.google.dev/edge/litert-lm/overview)
    including performance benchmarks, model support, and more.
-   👉 [LiteRT-LM CLI Guide](https://ai.google.dev/edge/litert-lm/cli) including
    installation, getting started, and advanced usage.

### ⚡ Quick Try (No Code)

Try LiteRT-LM immediately from your terminal without writing a single line of
code using [`uv`](https://docs.astral.sh/uv/getting-started/installation/):

```bash
uv tool install litert-lm

litert-lm run \
  --from-huggingface-repo=google/gemma-3n-E2B-it-litert-lm \
  gemma-3n-E2B-it-int4 \
  --prompt="What is the capital of France?"
```

--------------------------------------------------------------------------------

### 📚 Supported Language APIs

Ready to get started? Explore our language-specific guides and setup
instructions.

Language             | Status          | Best For...             | Documentation
:------------------- | :-------------- | :---------------------- | :------------
**Python**           | ✅ Stable        | Prototyping & Scripting | [Python Guide](https://ai.google.dev/edge/litert-lm/python)
**Kotlin**           | ✅ Stable        | Android apps & JVM      | [Kotlin Guide](https://ai.google.dev/edge/litert-lm/android)
**Swift**            | 🚀 Early Preview | Native iOS & macOS      | [Swift Guide](https://ai.google.dev/edge/litert-lm/swift)
**JavaScript (web)** | 🚀 Early Preview | Browser environments    | [JavaScript Guide](https://ai.google.dev/edge/litert-lm/js)
**Flutter**          | 🚀 Community     | Cross-platform mobile   | [Flutter Guide](https://ai.google.dev/edge/litert-lm/flutter)
**C++**              | ✅ Stable        | High-performance native | [C++ Guide](https://ai.google.dev/edge/litert-lm/cpp)
**.NET (C#)**        | 🚀 Community     | .NET & MAUI apps        | [LiteRtLmSharp](https://github.com/OrihuelaConde/LiteRtLmSharp)

#### 🏗️ Build From Source

This [guide](./docs/getting-started/build-and-run.md) shows how you can compile
LiteRT-LM from source. If you want to build the program from source, you should
checkout the stable
[![Latest Release](https://img.shields.io/github/v/release/google-ai-edge/LiteRT-LM)](https://github.com/google-ai-edge/LiteRT-LM/releases/latest)
tag.

--------------------------------------------------------------------------------
