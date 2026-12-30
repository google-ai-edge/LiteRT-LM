# LiteRT-Omni Python API (Experimental)

> **WARNING — EXPERIMENTAL:** The LiteRT-Omni Python API is **experimental**
> and subject to change or removal without notice. API/ABI stability and
> backward compatibility are not guaranteed.

Python bindings for the LiteRT-Omni C99 API, supporting multimodal pipelines
(speech-to-text, text-to-speech, text-to-image, and any-to-any models) over
`Engine`, `Session`, and `InputSource`.

Python 3.11 or later is required.

## Quickstart

### Synchronous processing (`process_next` + `flush`)

```python
import litert_omni

with (
    litert_omni.Engine(
        "whisper",
        model_path="/path/to/whisper.litertlm",
        backend=litert_omni.Backend.CPU(thread_count=4),
    ) as engine,
    engine.create_session() as session,
):
  session.input_source.push_audio_metadata(sample_rate_hz=16000, num_channels=1)
  session.input_source.push_audio(pcm_float32_samples)
  session.input_source.push_end_of_input()

  while True:
    output = session.process_next()
    if output is None or isinstance(output, litert_omni.EndOfOutput):
      break
    if isinstance(output, litert_omni.TextOutput):
      print(output.confirmed_text, end="")

  flushed = session.flush()
  if isinstance(flushed, litert_omni.TextOutput):
    print(flushed.confirmed_text)
```

### Asynchronous streaming (`process_async`)

Push all inputs and `push_end_of_input()` before iterating `process_async()`:

```python
import litert_omni

with (
    litert_omni.Engine(
        "kokoro",
        cache_dir="/path/to/private_cache",
    ) as engine,
    engine.create_session() as session,
):
  session.input_source.push_text("Hello from LiteRT-Omni!")
  session.input_source.push_end_of_input()

  for output in session.process_async():
    if isinstance(output, litert_omni.AudioOutput):
      # `output.pcm_samples` is an `array.array('f')` copied from native memory.
      process_pcm(output.pcm_samples, output.sample_rate_hz)
```

### Task session configs and metadata (Protobuf)

`Engine(..., session_config=..., metadata=...)` accepts any generated LiteRT-LM
task protobuf message (auto-packed into `google.protobuf.Any`), a pre-packed
`google.protobuf.any_pb2.Any`, or raw serialized `Any` `bytes`:

```python
import litert_omni
from runtime.proto import speech2text_session_config_pb2

config = speech2text_session_config_pb2.Speech2TextSessionConfig(
    language="en-US",
    overlap_ratio=0.1,
)
with litert_omni.Engine("whisper", session_config=config) as engine:
  ...
```

## Errors

Failed C API calls and stream errors raise `litert_omni.LiteRtOmniError`, a
`RuntimeError` whose `status_code` is a `litert_omni.StatusCode` (1:1 with
`absl::StatusCode` / `LiteRtOmniStatusCode`).

```python
try:
  output = session.flush()
except litert_omni.LiteRtOmniError as err:
  if err.status_code == litert_omni.StatusCode.INVALID_ARGUMENT:
    ...
```

-   Using a closed `Engine`, `Session`, or `InputSource` (or pushing to an
    `InputSource` after closing its bound `Session`) raises `LiteRtOmniError`
    with `StatusCode.FAILED_PRECONDITION`.
-   Invalid Python argument types or dataclass values raise `TypeError` or
    `ValueError`.

## Lifecycle and Stopping Async Streams

-   `Engine`, `Session`, and `InputSource` may be closed in any order. If
    `Engine.create_session()` creates an `InputSource` implicitly, `Session`
    owns and closes it on `Session.close()`. If you pass an explicit
    `InputSource`, you remain responsible for closing it.
-   **Session concurrency caveats (`omni/c/engine.h`):** Some model families
    (for example, TTS, text-to-image, and any-to-any models) enforce a
    one-live-session-per-`Engine` lease and raise `LiteRtOmniError` if a second
    concurrent session is created while one is still open. Other models (such
    as ASR models) allow multiple sessions per `Engine` that share worker
    threads and must not run concurrent async processing.
-   **Interrupting an active stream:** Calling `Session.reset()`,
    `Session.process_next()`, `Session.flush()`, or `Session.close()` while a
    `process_async()` iterator has not yet reached completion stops the native
    scheduler and causes the iterator to raise `LiteRtOmniError` with
    `StatusCode.CANCELLED` (so truncated streams are never silently reported as
    complete). Stopping iteration yourself via `break` or `.close()` stops
    silently without raising.
-   **3-second native stop bound:** Stopping an active `process_async()` stream
    early — by breaking out of the loop, closing the generator, raising an
    exception or `KeyboardInterrupt` inside the loop body (all of which run
    `litert_omni_session_reset()` silently to leave the session reusable), or
    by calling `Session.reset()`, `Session.process_next()`, `Session.flush()`,
    or `Session.close()` — blocks synchronously while the native scheduler waits
    up to its **bounded 3-second stop timeout** for in-flight stages and
    callbacks to finish, and **aborts the process on timeout** (matching
    `omni/c/session.h`). For real models whose per-step execution can exceed 3
    seconds, drain `process_async()` to completion before closing or resetting
    the session.
-   **Custom shared libraries:** Call `litert_omni.load_library(path)` before
    creating engines/sources (or set `LITERT_OMNI_LIB_PATH`) to load a custom
    shared library linked with a custom model set. Only one shared library can
    be loaded per process: reloading the same resolved path is an idempotent
    no-op, while loading a different library raises `LiteRtOmniError` with
    `StatusCode.FAILED_PRECONDITION`.
