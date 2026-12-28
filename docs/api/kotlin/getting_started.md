# LiteRT-LM Kotlin API

The Kotlin API of LiteRT-LM for **Android** and **JVM (Linux, MacOS, Windows)**
with features like **GPU and NPU acceleration**, **multi-modality**, and
**tools use**.

## Introduction

Here is a sample terminal chat app built with the Kotlin API:

```kotlin
import com.google.ai.edge.litertlm.*

suspend fun main() {
  Engine.setNativeMinLogSeverity(LogSeverity.ERROR) // Hide log for TUI app

  val engineConfig = EngineConfig(modelPath = "/path/to/model.litertlm")
  Engine(engineConfig).use { engine ->
    engine.initialize()

    engine.createConversation().use { conversation ->
      while (true) {
        print("\n>>> ")
        conversation.sendMessageStream(readln()).collect { print(it) }
      }
    }
  }
}
```

![](demo.gif)

To try out the above sample, clone the repo and run with
[example/Main.kt](../../../kotlin/java/com/google/ai/edge/litertlm/example/Main.kt):

```bazel
bazel run -c opt //kotlin/java/com/google/ai/edge/litertlm/example:main -- <abs_model_path>
```

Available `.litertlm` models are on the
[HuggingFace LiteRT Community](https://huggingface.co/litert-community). The
above animation was using the
[Gemma3-1B-IT](https://huggingface.co/litert-community/Gemma3-1B-IT).

For Android sample, check out the
[Google AI Edge Gallery](https://github.com/google-ai-edge/gallery) app.

## Getting Started with Gradle

While LiteRT-LM is developed with Bazel, we provide the Maven packages for
Gradle/Maven users.

### 1. Add the Gradle dependency

```
dependencies {
    // For Android
    implementation("com.google.ai.edge.litertlm:litertlm-android:latest.release")

    // For JVM (Linux, MacOS, Windows)
    implementation("com.google.ai.edge.litertlm:litertlm-jvm:latest.release")
}
```

You can find the available versions on Google Maven in
[litertlm-android](https://maven.google.com/web/index.html#com.google.ai.edge.litertlm:litertlm-android)
and
[litertlm-jvm](https://maven.google.com/web/index.html#com.google.ai.edge.litertlm:litertlm-jvm).

`latest.release` can be used to get the latest release.

`litertlm-android` 0.17.0, 0.17.1, 0.18.0 and 0.18.1 carry Kotlin metadata 2.4.0
and bring kotlin-reflect 2.4.0 and kotlin-stdlib 2.4.0 onto the compile
classpath, so the Kotlin code in a consuming module needs Kotlin 2.3 or newer; a
2.2.x compiler fails with errors including `Class
'com.google.ai.edge.litertlm.Engine' was compiled with an incompatible version
of Kotlin. The actual metadata version is 2.4.0, but the compiler version 2.2.0
can read versions up to 2.3.0`. 0.16.1 carries metadata 2.3.0 and builds with
Kotlin 2.2 or newer.

Starting in `0.21.0`, `litertlm-android` depends on
`com.google.ai.edge.litert:litert-ynnpack` (a drop-in replacement for
`com.google.ai.edge.litert:litert` with YNNPACK CPU acceleration) and
`litert-gpu`. If your app also depends on `litert` or `litert-gpu`, replace
`litert` with `litert-ynnpack` and exclude `litert` from `litert-gpu` (or
exclude `litert-ynnpack` from `litertlm-android` and set
`ExperimentalFlags.enableYnnpack = false` before creating `Engine` if you prefer
standard `litert` without YNNPACK):

```kotlin
dependencies {
    implementation("com.google.ai.edge.litertlm:litertlm-android:latest.release")
    implementation("com.google.ai.edge.litert:litert-ynnpack:2.5.0") // instead of litert
    implementation("com.google.ai.edge.litert:litert-gpu:2.5.0") {
        exclude(group = "com.google.ai.edge.litert", module = "litert")
    }
}
```

### 2. Initialize the Engine

The `Engine` is the entry point to the API. Initialize it with the model path
and configuration. Remember to close the engine to release resources.

**Note:** The `engine.initialize()` method can take a significant amount of time
(e.g., up to 10 seconds) to load the model. It is strongly recommended to call
this on a background thread or coroutine to avoid blocking the UI thread.

```kotlin
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig

val engineConfig = EngineConfig(
    modelPath = "/path/to/your/model.litertlm", // Replace with your model path
    backend = Backend.CPU(), // Or Backend.GPU() and Backend.NPU("...")
    // Optional: Pick a writable dir. This can improve 2nd load time.
    // cacheDir = "/tmp/" or context.cacheDir.path (for Android)
)

val engine = Engine(engineConfig)
engine.initialize()
// ... Use the engine to create a conversation ...

// Close the engine when done
engine.close()
```

Omit `backend` to use the platform default: CPU on Android and desktop.

On Android, to use the GPU backend, the app needs to request the depending
native libraries explicitly by adding the following to your
`AndroidManifest.xml` inside the `<application>` tag:

```xml
  <application>
    <uses-native-library android:name="libvndksupport.so" android:required="false"/>
    <uses-native-library android:name="libOpenCL.so" android:required="false"/>
  </application>
```

To use the **NPU** backend, you might need to specify the directory containing
the NPU libraries. On Android, if the libraries are bundled with your app, set
it to `context.applicationInfo.nativeLibraryDir`. See [LiteRT-LM
NPU](https://ai.google.dev/edge/litert/next/litert_lm_npu#NPU) for more details
about the NPU native libraries.

```kotlin
val engineConfig = EngineConfig(
    modelPath = modelPath,
    backend = Backend.NPU(nativeLibraryDir = context.applicationInfo.nativeLibraryDir)
)
```

#### Delivering the model on Android with Play for On-device AI

`.litertlm` models are often hundreds of MB or more, so a released Android app
usually does not bundle the model in its APK. Google Play can deliver the model
to users' devices with
[Play for On-device AI](https://developer.android.com/google/play/on-device-ai):
put the model file in an AI pack module (under `src/main/assets/`), add the
module to your app bundle, and use the `AiPackManager` API from the Play AI
delivery library at runtime. Each AI pack can be up to 1.5 GB of compressed
download size. See the Play documentation for the project setup, overall app
size limits, and device targeting.

`EngineConfig` takes a file path, so choose the delivery mode accordingly:

-   **`fast-follow` or `on-demand` (recommended)**: Play extracts the pack into
    the app's internal storage. Once the pack status is `COMPLETED`,
    `getPackLocation(pack)?.assetsPath()` returns the directory that contains
    the model file, and you can pass the file path directly to `EngineConfig`.
-   **`install-time`**: The pack is installed as an APK and its assets are only
    readable as streams through `AssetManager`, with no file path.
    `getPackLocation(pack)?.assetsPath()` returns `null` for these packs. To use
    one, you would need to copy the model into app storage (e.g.,
    `context.filesDir`) first, which keeps two copies of the model on the
    device.

Files in the pack directory should not be modified, so set `cacheDir` to a
writable directory such as `context.cacheDir.path`. Otherwise, the engine places
its cache files next to the model, inside the pack directory.

```kotlin
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.android.play.core.aipacks.AiPackManagerFactory
import com.google.android.play.core.aipacks.AiPackState
import com.google.android.play.core.aipacks.AiPackStateUpdateListener
import com.google.android.play.core.aipacks.model.AiPackStatus
import java.io.File

val packName = "model_pack" // The name of your AI pack.
val modelFileName = "model.litertlm" // In the pack's src/main/assets/.
val aiPackManager = AiPackManagerFactory.getInstance(context.applicationContext)

fun createEngine(assetsPath: String): Engine {
    val engineConfig = EngineConfig(
        modelPath = File(assetsPath, modelFileName).path,
        backend = Backend.CPU(),
        // Keep cache files out of the pack directory.
        cacheDir = context.cacheDir.path,
    )
    // Remember to call engine.initialize() on a background thread.
    return Engine(engineConfig)
}

// `getPackLocation` returns null until the pack has been downloaded.
val assetsPath = aiPackManager.getPackLocation(packName)?.assetsPath()
if (assetsPath != null) {
    val engine = createEngine(assetsPath)
    // ... Initialize and use the engine ...
} else {
    aiPackManager.registerListener(object : AiPackStateUpdateListener {
        override fun onStateUpdate(state: AiPackState) {
            if (state.name() != packName) return
            when (state.status()) {
                AiPackStatus.COMPLETED -> {
                    aiPackManager.unregisterListener(this)
                    val path =
                        aiPackManager.getPackLocation(packName)?.assetsPath() ?: return
                    val engine = createEngine(path)
                    // ... Initialize and use the engine ...
                }
                AiPackStatus.FAILED, AiPackStatus.CANCELED -> {
                    aiPackManager.unregisterListener(this)
                    // Handle the error, e.g., with state.errorCode().
                }
                else -> {
                    // Show progress with state.bytesDownloaded() and
                    // state.totalBytesToDownload().
                }
            }
        }
    })
    // Requests the download. This fails if the app is not in the foreground.
    aiPackManager.fetch(listOf(packName))
}
```

Downloads can also wait for Wi-Fi or for user confirmation (`WAITING_FOR_WIFI`
and `REQUIRES_USER_CONFIRMATION` statuses). See the Play documentation for how
to handle these states with `showConfirmationDialog`.

### 3. Create a Conversation

Once the engine is initialized, create a `Conversation` instance. You can
provide a `ConversationConfig` to customize its behavior.

```kotlin
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.SamplerConfig

// Optional: Configure the system instruction, initial messages, sampling
// parameters, etc. SamplerConfig fields left unset keep the model's defaults,
// e.g. SamplerConfig(temperature = 0.8) only changes the temperature.
val conversationConfig = ConversationConfig(
    systemInstruction = Contents.of("You are a helpful assistant."),
    initialMessages = listOf(
        Message.user("What is the capital city of the United States?"),
        Message.model("Washington, D.C."),
    ),
    samplerConfig = SamplerConfig(topK = 10, topP = 0.95, temperature = 0.8),
)

val conversation = engine.createConversation(conversationConfig)
// Or with default config:
// val conversation = engine.createConversation()

// ... Use the conversation ...

// Close the conversation when done
conversation.close()
```

`Conversation` implements `AutoCloseable`, so you can use the `use` block for
automatic resource management for one-shot or short-lived conversations:

```kotlin
engine.createConversation(conversationConfig).use { conversation ->
    // Interact with the conversation
}
```

### 4. Sending Messages

There are three ways to send messages:

-   **`sendMessage(contents, extraContext): Message`**: Synchronous call that
    blocks until the model returns a complete response. This is simpler for
    basic request/response interactions.
-   **`sendMessageStream(contents, callback, extraContext)`**: Streaming call
    that returns right away and streams the response to a callback. This is
    better for long-running requests or when you want to display the response
    as it's being generated.
-   **`sendMessageStream(contents, extraContext): Flow<Message>`**: Streaming
    call that returns a Kotlin Flow of the response. This is the recommended
    approach for Coroutine users.

`sendMessageStream` was named `sendMessageAsync` before. `sendMessageAsync` is
deprecated and will be removed in a later release.

**Synchronous Example:**

```kotlin
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Message

print(conversation.sendMessage("What is the capital of France?"))
```

**Streaming Example with callback:**

Use `sendMessageStream` to send a message to the model and receive responses
through a callback.

```kotlin
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

val callback = object : MessageCallback {
    override fun onMessage(message: Message) {
        print(message)
    }

    override fun onDone() {
        // Streaming completed
    }

    override fun onError(throwable: Throwable) {
        // Error during streaming
    }
}

conversation.sendMessageStream("What is the capital of France?", callback)
```

**Streaming Example with Flow:**

Use `sendMessageStream` (without the callback arg) to send a message to the
model and receive responses through a Kotlin Flow.

```kotlin
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Message
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.launch

// Within a coroutine scope
conversation.sendMessageStream("What is the capital of France?")
    .catch { ... } // Error during streaming
    .collect { print(it.toString()) }
```

**How the turn ended:**

The message that ends a turn has a `finishReason`: the response of
`sendMessage`, or the last message of a stream, which has no content and comes
right before `onDone()` or the end of the Flow. A turn that fails or is
cancelled has no such message. The message also has the turn's `executorStats`,
e.g. speculative decoding rounds and accepted draft tokens, or null when the
turn has none. `finishReason` is one of:

*   `"stop"`: the model finished its response, or the response reached
    `maxOutputToken`.
*   `"max_tokens"`: the conversation filled the engine's context window
    (`EngineConfig.maxNumTokens`), which cut the response off.

More values may be added, so treat unknown ones as the end of the turn too.

```kotlin
conversation.sendMessageStream("What is the capital of France?").collect { message ->
    if (message.finishReason == null) {
        print(message)
    } else {
        println("\nMTP rounds: ${message.executorStats?.metrics?.get("mtp_rounds")}")
    }
}
```

### 5. Multi-Modality

Note: This only works with models with multi-modality support, e.g., the
[Gemma3n](https://huggingface.co/google/gemma-3n-E2B-it-litert-lm).

`Message` objects can contain different types of `Content`, including `Text`,
`ImageBytes`, `ImageFile`, and `AudioBytes`, `AudioFile`.

```kotlin
// Initialize the `visionBackend` and/or the `audioBackend`
val engineConfig = EngineConfig(
    modelPath = "/path/to/your/model.litertlm", // Replace with your model path
    backend = Backend.CPU(), // Or Backend.GPU() or Backend.NPU(...)
    visionBackend = Backend.GPU(), // Or Backend.NPU(...)
    audioBackend = Backend.CPU(), // Or Backend.NPU(...)
)

// Sends a message with multi-modality.
// See the Content class for other variants.
conversation.sendMessage(Contents.of(
    Content.ImageFile("/path/to/image"),
    Content.AudioBytes(audioBytes), // ByteArray of the audio
    Content.Text("Describe this image and audio."),
))
```

### 6. Defining and Using Tools

Note: This only works with models with tool support, e.g., the
[FunctionGemma](https://huggingface.co/google/functiongemma-270m-it).

There are two ways to define tools:

1.  With Kotlin functions (recommended for most cases)
2.  With Open API specification (full control of the tool spec and execution)

#### Defining Tools with Kotlin Functions

You can define custom Kotlin functions as tools that the model can call to
perform actions or fetch information.

Create a class implementing `ToolSet` and annotate methods with `@Tool` and
parameters with `@ToolParam`.

```kotlin
import com.google.ai.edge.litertlm.Tool
import com.google.ai.edge.litertlm.ToolParam

class SampleToolSet: ToolSet {
    @Tool(description = "Get the current weather for a city")
    fun getCurrentWeather(
        @ToolParam(description = "The city name, e.g., San Francisco") city: String,
        @ToolParam(description = "Optional country code, e.g., US") country: String? = null,
        @ToolParam(description = "Temperature unit (celsius or fahrenheit). Default: celsius") unit: String = "celsius"
    ): Map<String, Any> {
        // In a real application, you would call a weather API here
        return mapOf("temperature" to 25, "unit" to  unit, "condition" to "Sunny")
    }

    @Tool(description = "Get the sum of a list of numbers.")
    fun sum(
        @ToolParam(description = "The numbers, could be floating point.") numbers: List<Double>,
    ): Double {
        return numbers.sum()
    }
}
```

Behind the scenes, the API inspects these annotations and the function signature
to generate an OpenAPI-style schema. This schema describes the tool's
functionality, parameters (including their types and descriptions from
`@ToolParam`), and return type to the language model.

##### Parameter Types

The types for parameters annotated with `@ToolParam` can be `String`, `Int`,
`Boolean`, `Float`, `Double`, or a `List` of these types (e.g., `List<String>`).
Use nullable types (e.g., `String?`) to indicate nullable parameters. Set a
default value to indicate that the parameter is optional, and mention the
default value in the description in `@ToolParam`.

##### Return Type

The return type of your tool function can be any Kotlin type. The result will be
converted to a JSON element before being sent back to the model.

-   `List` types are converted to JSON arrays.
-   `Map` types are converted to JSON objects.
-   Primitive types (`String`, `Number`, `Boolean`) are converted to the
    corresponding JSON primitive.
-   Other types are converted to strings with the `toString()` method.

For structured data, returning `Map` or a data class that will be converted to a
JSON object is recommended.

#### Defining Tools with OpenAPI Specification

Alternatively, you can define a tool by implementing the `OpenApiTool` class and
providing the tool's description as a JSON string conforming to the Open API
specification. This method is useful if you already have an OpenAPI schema for
your tool or if you need fine-grained control over the tool's definition.

```kotlin
import com.google.ai.edge.litertlm.OpenApiTool

class SampleOpenApiTool : OpenApiTool {

    override fun getToolDescriptionJsonString(): String {
        return """
        {
          "name": "addition",
          "description": "Add all numbers.",
          "parameters": {
            "type": "object",
            "properties": {
              "numbers": {
                "type": "array",
                "items": {
                  "type": "number"
                }
              },
              "description": "The list of numbers to sum."
            },
            "required": [
              "numbers"
            ]
          }
        }
        """.trimIndent() // Tip: trim to save tokens
    }

    override fun execute(paramsJsonString: String): String {
        // Parse paramsJsonString with your choice of parser/deserializer and
        // execute the tool.

        // Return the result as a JSON string
        return """{"result": 1.4142}"""
    }
}
```

#### Registering Tools

Include instances of your tools in the `ConversationConfig`.

```kotlin
val conversation = engine.createConversation(
    ConversationConfig(
        tools = listOf(
            tool(SampleToolSet()),
            tool(SampleOpenApiTool()),
        ),
        // ... other configs
    )
)

// Send messages that might trigger the tool
conversation.sendMessageStream("What's the weather like in London?", callback)
```

The model will decide when to call the tool based on the conversation. The
results from the tool execution are automatically sent back to the model to
generate the final response.

#### Manual Tool Calling

By default, tool calls generated by the model are automatically executed by
LiteRT-LM and the results from the tool execution are automatically sent back to
the model to generate the next response.

If you want to manually execute tools and send results back to the model, you
can set `automaticToolCalling` in `ConversationConfig` to `false`.

```kotlin
val conversation = engine.createConversation(
    ConversationConfig(
        tools = listOf(
            tool(SampleOpenApiTool()),
        ),
        automaticToolCalling = false,
    )
)
```

If you disable automatic tool calling, you will need to manually execute tools
and send results back to the model in your application code. The `execute`
method of `OpenApiTool` will **not** be called automatically when
`automaticToolCalling` is set to `false`.

```kotlin
// Send a message that triggers a tool call.
val responseMessage = conversation.sendMessage("What's the weather like in London?")

// The model returns a Message with `toolCalls` populated.
if (responseMessage.toolCalls.isNotEmpty()) {
    val toolResponses = mutableListOf<Content.ToolResponse>()
    // There can be multiple tool calls in a single response.
    for (toolCall in responseMessage.toolCalls) {
        println("Model wants to call: ${toolCall.name} with arguments: ${toolCall.arguments}")

        // Execute the tool manually with your own logic. `executeTool` is just an example here.
        val toolResponseJson = executeTool(toolCall.name, toolCall.arguments)

        // Collect tool responses.
        toolResponses.add(Content.ToolResponse(toolCall.name, toolResponseJson))
    }

    // Use Message.tool to create the tool response message.
    val toolResponseMessage = Message.tool(Contents.of(toolResponses))

    // Send the tool response message to the model.
    val finalMessage = conversation.sendMessage(toolResponseMessage)
    println("Final answer: ${finalMessage.text}") // e.g., "The weather in London is 25c."
}
```

#### Example

To try out tool use, clone the repo and run with
[example/ToolMain.kt](../../../kotlin/java/com/google/ai/edge/litertlm/example/ToolMain.kt):

```bazel
bazel run -c opt //kotlin/java/com/google/ai/edge/litertlm/example:tool -- <abs_model_path>
```

### 7. Extra Template Context Variables

You can pass extra context variables to the prompt template for rendering.
This allows you to customize the model's behavior based on dynamic values.

`extraContext` is an optional `Map<String, Any>` that can be passed to
`sendMessage` and `sendMessageStream`. These variables are merged with the
extra context provided in the `Preface` (if any), with keys in the message-level
context overwriting those in the `Preface`.

```kotlin
val extraContext = mapOf(
    "user_name" to "Alice",
    "enable_thinking" to true
)

// Synchronous
val response = conversation.sendMessage("Hello!", extraContext = extraContext)

// Streaming with Flow
conversation.sendMessageStream("Hello!", extraContext = extraContext)
    .collect { ... }
```

These variables are used within the Jinja-style prompt templates, e.g.,
`{{ user_name }}` or `{% if enable_thinking %}`.

## Error Handling

API methods can throw `LiteRtLmJniException` for errors from the native layer or
standard Kotlin exceptions like `IllegalStateException` for lifecycle issues.
Always wrap API calls in try-catch blocks. The `onError` callback in
`MessageCallback` will also report errors during asynchronous operations.

A `LiteRtLmJniException` has a `statusCode`, a `StatusCode` with the same names
and values as the status codes of the native runtime (`absl::StatusCode`) and of
the C API (`LiteRtLmStatusCode`): `OK` (0), `CANCELLED` (1), `UNKNOWN` (2),
`INVALID_ARGUMENT` (3), `DEADLINE_EXCEEDED` (4), `NOT_FOUND` (5),
`ALREADY_EXISTS` (6), `PERMISSION_DENIED` (7), `RESOURCE_EXHAUSTED` (8),
`FAILED_PRECONDITION` (9), `ABORTED` (10), `OUT_OF_RANGE` (11),
`UNIMPLEMENTED` (12), `INTERNAL` (13), `UNAVAILABLE` (14), `DATA_LOSS` (15), and
`UNAUTHENTICATED` (16). Check the status code instead of the message, which may
change:

```kotlin
try {
    engine.initialize()
} catch (e: LiteRtLmJniException) {
    if (e.statusCode == StatusCode.NOT_FOUND) {
        // The model file doesn't exist, e.g. download it.
    }
}
```

Errors reported to `onError` or thrown by a `Flow` while a stream is running
have a status code too.

Errors detected by the Kotlin API itself are `LiteRtLmIllegalStateException`s:
`IllegalStateException`s, as before, with a status code. Using an object after
it was closed (or a session after `cancelProcess()`), before it was initialized,
or while a stream is running is `FAILED_PRECONDITION`. A turn whose model calls
tools in too many rounds is `RESOURCE_EXHAUSTED`. A full context window (KV
cache) is `RESOURCE_EXHAUSTED` too, as in the C API; its message tells it apart
from running out of memory.

Every error with a status code implements `LiteRtLmStatusException`, so you can
read the status code of any of them:

```kotlin
try {
    conversation.sendMessage("Hello!")
} catch (e: Exception) {
    when ((e as? LiteRtLmStatusException)?.statusCode) {
        StatusCode.FAILED_PRECONDITION -> { /* e.g. the conversation is closed */ }
        StatusCode.RESOURCE_EXHAUSTED -> { /* e.g. the context window is full */ }
        else -> throw e
    }
}
```

Argument checks done before calling the native layer throw a plain
`IllegalArgumentException` without a status code, as they report a misuse of the
API before any LiteRT-LM operation runs.

### Cancellation

`cancelProcess()` interrupts the call or stream that is running on a
`Conversation` or `Session`. The interrupted call throws a
`LiteRtLmCancellationException`, a `java.util.concurrent.CancellationException`
whose `statusCode` is `StatusCode.CANCELLED`: `sendMessage()` and the blocking
`Session` calls throw it instead of returning partial output, a stream's
`onError()` receives it, and a `Flow` throws it. Code that checks
`is CancellationException` keeps working.

The interrupted object can't be reused, but `close()` still works:

-   A `Conversation`'s later messages throw a `LiteRtLmJniException` with
    `StatusCode.FAILED_PRECONDITION`. A cancel while nothing is running does
    nothing, and the conversation stays usable. A cancel between two automatic
    tool calling rounds, e.g. while a tool runs, ends the message with
    `LiteRtLmCancellationException`; do not reuse the conversation afterwards, as
    the model's tool call is already in its history.
-   A `Session` can't be used after any `cancelProcess()`: its later calls throw
    a `LiteRtLmIllegalStateException` with `StatusCode.FAILED_PRECONDITION`.

A cancel that lands right before a call starts doesn't interrupt it. Clone the
conversation or session with `clone()` before a call that you may cancel, if
you need its state afterwards.
