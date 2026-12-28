# LiteRT-LM Python API

Python bindings for LiteRT-LM, the **production-ready** orchestration layer to
run LLMs with LiteRT, engineered for **high-performance**, **cross-platform**
execution.

- **Documentation**: [https://ai.google.dev/edge/litert-lm/python](https://ai.google.dev/edge/litert-lm/python)
- **GitHub**: [https://github.com/google-ai-edge/LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)

## Supported platforms

-   Linux (x86_64, ARM64)
-   macOS (Apple Silicon)
-   Windows (x86_64, ARM64)
-   Android (ARM64, x86_64)

Python 3.11 or later is required. On Windows ARM64 (e.g. Snapdragon), use a
native ARM64 Python, which is available for Python 3.11 or later. An x64 Python
running under emulation installs the x86_64 wheel instead.

## Errors

Failed calls and streams raise `litert_lm.LiteRtLmError`, a `RuntimeError`
whose `status_code` is a `litert_lm.StatusCode`: the same codes, with the same
names and values as `absl::StatusCode`, as the C API and the other LiteRT-LM
bindings (e.g. `INVALID_ARGUMENT`, `NOT_FOUND`, `RESOURCE_EXHAUSTED`).

```python
try:
  response = conversation.send_message("Hello")
except litert_lm.LiteRtLmError as e:
  if e.status_code == litert_lm.StatusCode.RESOURCE_EXHAUSTED:
    ...
```

Using an engine, conversation or session after `close()` raises
`FAILED_PRECONDITION`. Invalid arguments checked in Python still raise
`ValueError` or `TypeError`.

`cancel_process()` on a conversation or session makes the call or stream that
it interrupts raise `CANCELLED`, and later calls on that object raise
`FAILED_PRECONDITION`; `close()` still works. A cancel while nothing runs does
nothing. To continue after a cancel, clone the conversation or session before
the call. Stopping the iteration of a stream yourself (e.g. `break`) doesn't
raise.

## NPU

`litert_lm.Backend.NPU()` is supported on Windows. The LiteRT dispatch library
is bundled in the wheel, but the vendor runtime has to be installed separately:

-   **Windows x86_64 (Intel)**: install the OpenVINO version that the bundled
    dispatch library is built against with `pip install "litert-lm-api[intel]"`
    (`pip install "litert-lm-api-nightly[intel]"` for the nightly package).
-   **Windows ARM64 (Qualcomm Snapdragon)**: install the Qualcomm AI Runtime
    (QNN) libraries with `pip install ai-edge-litert-sdk-qualcomm`.
    Alternatively, add the `lib\aarch64-windows-msvc` directory of a Qualcomm AI
    Runtime SDK to `PATH` and its `lib\hexagon-v*\unsigned` directories to
    `ADSP_LIBRARY_PATH`.
