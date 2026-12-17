# LiteRT-LM JS API

The JavaScript API of LiteRT-LM for running LLMs in the browser. This is an
early preview that runs in WebGPU and supports text, image, and audio input.
[LiteRT-LM](https://www.google.com/url?sa=D&q=https%3A%2F%2Fai.google.dev%2Fedge%2Flitert-lm%2F)
is the **production-ready** orchestration layer to run LLMs with LiteRT,
engineered for **high-performance**, **cross-platform** execution.

-   **Documentation**: [https://ai.google.dev/edge/litert-lm/js](https://ai.google.dev/edge/litert-lm/js)
-   **GitHub**: [https://github.com/google-ai-edge/LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)

## Supported Models

The LiteRT-LM JS API supports the models in the
[Web LLM Models](https://huggingface.co/collections/litert-community/web-llm-models)
collection on Hugging Face, including Gemma 4 E2B, E4B, 12B, 26B A4B, and 31B.
Load one by the URL of its model file, or by its repo with a `hf://` URI, which
chooses the repo's web model file (see [Load Models from Hugging Face](#load-models-from-hugging-face)):

```ts
const engine = await Engine.create({
  // The model's Hugging Face repo
  model: 'hf://litert-community/gemma-4-E2B-it-litert-lm',
  // Or the URL of a model file, on Hugging Face or anywhere else
  // model: 'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it-gpu.litertlm',
});
```

Some of these models are gated: Hugging Face only lets users who have accepted
the model's license download them. To load one, pass the access token of such a
user (see [Gated Models](#gated-models)).

All of these Gemma 4 models also accept images as input, and E2B, E4B, and 12B
also accept audio (see
[Multimodal Input](#multimodal-input-images-and-audio)).

## Introduction

Here is a sample REPL chat app built with the JavaScript API:

```ts
<div id="out" style="white-space: pre-wrap; font-family: monospace;"></div>
<input id="in" onkeydown="if(event.key === 'Enter') repl(this)">

<script type="module">
  import { Engine } from 'https://cdn.jsdelivr.net/npm/@litert-lm/core/+esm';
  const engine = await Engine.create({
    // Load the Gemma 4 E2B model
    model: 'hf://litert-community/gemma-4-E2B-it-litert-lm',
    // Or use the E4B model by swapping in this line
    // model: 'hf://litert-community/gemma-4-E4B-it-litert-lm',
  });
  const chat = await engine.createConversation();

  window.repl = async (el) => {
    const text = el.value;
    el.value = ''; // Clear immediately
    out.append(`\n>>> ${text}\nAI: `);

    for await (const chunk of chat.sendMessageStream(text)) {
      // The last chunk has no content, only how the turn ended.
      if (chunk.content) out.append(chunk.content[0].text);
    }
  };
</script>
```

## Getting Started

LiteRT-LM is available as an npm package. You can install the latest version
from npm or directly import it from a CDN:

```shell
# From npm
npm i --save @litert-lm/core

# From a CDN (in your JavaScript file)
import * as litertlm from 'https://cdn.jsdelivr.net/npm/@litert-lm/core/+esm';
```

### Initialize the Engine

The `Engine` is the entry point to the API. It handles model loading, session
creation, and resource management. Remember to `close` the engine to release
resources when the model is no longer needed.

**Note:** Initializing the engine can take several seconds to load the model.

```ts
import {Engine, EngineConfig} from '@litert-lm/core';

const engineConfig = {
  // A URL, a hf:// URI, a ReadableStream, or a Blob
  model: 'url/path/to/model.litertlm',

  // You can configure context length and other settings here
  maxNumTokens: 8192,
} satisfies EngineConfig;

const engine = await Engine.create(engineConfig);

// ... Use the engine to create a conversation ...

// Close the engine when done.
await engine.close();
```

### Load Models from Hugging Face

A `hf://<org>/<repo>[@<revision>][/<path>]` URI loads a model from the Hugging
Face Hub. Without a path, LiteRT-LM loads the repo's default model file, the
same whatever the engine's backend is: its `-gpu.litertlm` file if it has one,
which runs on WebGPU, and otherwise its other model file. If several files
match, it loads one and logs a warning that lists the others, which you can
load by giving their path. If you set a `backend` that the default file
doesn't run on, creating the engine fails with an error that names the file to
load instead:

```ts
// The repo's web model file.
model: 'hf://litert-community/gemma-4-E4B-it-litert-lm'

// A specific file at a specific revision (branch, tag, or commit).
model: 'hf://litert-community/gemma-4-E4B-it-litert-lm@main/gemma-4-E4B-it-gpu.litertlm'
```

The revision is resolved to its current commit before anything is downloaded,
so the file that's downloaded always matches its SHA-256. For exact control,
give the commit and the path (`hf://<org>/<repo>@<commit>/<path>`), or use a
plain URL.

### Gated Models

Hugging Face only lets users who have accepted a gated model's license download
it. To load a gated model, pass the access token of such a user, for example
from [Sign in with Hugging Face](https://huggingface.co/docs/hub/oauth), in a
`ModelSource`:

```ts
const engine = await Engine.create({
  model: {
    url: 'hf://litert-community/Gemma3-1B-IT',
    accessToken: userAccessToken,
  },
});
```

**Caution:** Don't embed your own access token in a web page: everyone who
loads the page can read it.

### Model Caching

In Chromium browsers (which support Storage Buckets), `Engine.create()` and
`EmbeddingEngine.create()` automatically cache models loaded from a URL,
`hf://` URI, or `ModelSource` in the Cache API, storing each `.litertlm` section
separately so shared sections are deduplicated and updates download only missing
sections. Pass `onModelLoadProgress`, `signal`, or `modelCache: false` in
`EngineConfig` / `EmbeddingEngineConfig` to track progress, cancel a download,
or disable caching:

```ts
const engine = await Engine.create({
  model: 'hf://litert-community/gemma-4-E2B-it-litert-lm',
  onModelLoadProgress: ({source, loadedBytes, totalBytes}) => {
    console.log(`${source}: ${loadedBytes} / ${totalBytes ?? '?'} bytes`);
  },
  // modelCache: false, // Opt out of caching
});
```

Use `@litert-lm/core/model-cache` (which has no dependency on the engine WASM
and works in service workers) to prefetch, inspect, import local `Blob`/`File`
models, or delete cached entries:

```ts
import {
  getDefaultModelCache,
  importModel,
  prefetchModel,
} from '@litert-lm/core/model-cache';

await prefetchModel('hf://litert-community/gemma-4-E2B-it-litert-lm');

const cache = getDefaultModelCache();
const entries = await cache?.list?.() ?? [];
if (entries[0]) {
  await cache?.delete?.(entries[0].key);
}

// Explicitly cache a local File or Blob (not cached automatically)
await importModel('https://local-model.example/custom.litertlm', localFile);
```

See the [Model Caching documentation](https://ai.google.dev/edge/litert-lm/js#model-caching)
for details, including caching on non-Chromium browsers with
`createCacheApiModelCache()`.

### Create a Conversation

Once the engine is initialized, create a `Conversation` instance. You can
provide a `ConversationConfig` to customize its behavior.

```ts
const conversation = await engine.createConversation({
  systemMessage: 'You are a helpful assistant',
});

await conversation.sendMessage({
  role: 'user',
  content: 'Write a poem',
});
```

### Send Messages

You can send messages with or without streaming.

#### Non-Streaming Example

```ts
// Simple string input
let response = await conversation.sendMessage("What is the capital of France?");
console.log(response.content[0].text);

// Or with full message structure
response = await conversation.sendMessage({role: 'user', content: '...'});
```

#### Streaming Example

```ts
// sendMessageStream returns a ReadableStream of response chunks
// (sendMessageStreaming is a deprecated alias that will be removed).
const stream = conversation.sendMessageStream('Tell me a long story.');

for await (const chunk of stream) {
  // Chunks are Records containing pieces of the response. The last one has no
  // content (see below).
  for (const item of chunk.content ?? []) {
    if (item.type === 'text') {
      console.log(item.text);
    }
  }
}
```

#### How the Turn Ended

The message that ends a turn has a `finish_reason`, which is how you detect the
end of a turn. That's the message `sendMessage` returns, or the last element of
the stream, which has no content. `finish_reason` is one of:

*   `'stop'`: the model finished its response, or the response reached
    `SessionConfig.maxOutputTokens`.
*   `'max_tokens'`: the conversation filled the engine's context window
    (`EngineConfig.maxNumTokens`), which cut the response off.
*   `'appended'`: the message was appended without a response.

The final message also has an `executor_stats` property with statistics about
the run (such as speculative decoding rounds and accepted draft tokens), or
`null` when none are available. Failed or cancelled turns do not emit an
end-of-turn message. When automatic tool calling runs multiple rounds, only the
last round emits one.

```ts
const response = await conversation.sendMessage('What is the capital of France?');
console.log(response.executor_stats?.metrics?.['mtp_rounds']);
```

#### Cancel Generation

You can cancel an ongoing generation explicitly by calling `cancel()` on the
`Conversation` instance:

```ts
// Cancel any ongoing generation
conversation.cancel();
```

If you are streaming the response, cancelling the stream (via `reader.cancel()`,
or by exiting a `for await...of` loop early such as with `break`) also calls
`conversation.cancel()` under the hood:

```ts
for await (const chunk of stream) {
  if (shouldStop()) {
    break; // Cancels the stream and underlying generation
  }
}
```

**Note:** Reusing a `Conversation` after cancelling an ongoing generation is not
supported. The underlying session is left in a cancelled state, and subsequent
`sendMessage()` or `sendMessageStream()` calls on that `Conversation` will fail
with `Task cancelled`. Call `await conversation.close()` and create a new
`Conversation` instead.

To continue from previous turns without re-prefilling if a turn is cancelled,
call `conversation.clone()` before starting the turn:

```ts
let conversation = await engine.createConversation();
// ... after any earlier turns ...
const checkpoint = await conversation.clone();
let stopped = false;
try {
  for await (const chunk of conversation.sendMessageStream('Tell me a long story.')) {
    if (shouldStop()) {
      stopped = true;
      break; // Cancels the stream and leaves `conversation` unusable
    }
  }
} catch (e) {
  stopped = true; // Cancelled via conversation.cancel() or failed
  throw e; // or handle the cancellation/error
} finally {
  if (stopped) {
    await conversation.close();
    conversation = checkpoint; // Continue from before the cancelled turn
  } else {
    await checkpoint.close();
  }
}
```

Alternatively, create a new conversation with the prior turns in
`initialMessages` (this re-prefills them).

### Multimodal Input (Images and Audio)

Some `.litertlm` models can take image and audio inputs alongside text. Check a
model's card to see which modalities it supports. For example, all Gemma 4
models accept images, and E2B, E4B, and 12B also accept audio (26B A4B and 31B
don't). Image and audio input are disabled by default. To enable them, set
`visionBackend`, `audioBackend`, or both (`Backend.GPU` or `Backend.CPU`) when
creating the engine:

```ts
import {Backend, Engine} from '@litert-lm/core';

const engine = await Engine.create({
  model: 'hf://litert-community/gemma-4-E2B-it-litert-lm',
  visionBackend: Backend.GPU, // Enables image input
  audioBackend: Backend.GPU,  // Enables audio input
});
const conversation = await engine.createConversation();
```

Then pass the message `content` as an array of parts. The `data` of an `image`
or `audio` part can be a `Blob` (including a `File`), an `ArrayBuffer`, a
`Uint8Array`, or a base64-encoded string:

```ts
const image = await (await fetch('/images/cat.jpg')).blob();
let response = await conversation.sendMessage({
  role: 'user',
  content: [
    {type: 'image', data: image},
    {type: 'text', text: 'Describe this image.'},
  ],
});

const audio = await (await fetch('/audio/recording.wav')).blob();
response = await conversation.sendMessage({
  role: 'user',
  content: [
    {type: 'audio', data: audio},
    {type: 'text', text: 'Transcribe this audio.'},
  ],
});
```

Supported image formats are JPEG, PNG, BMP, GIF, TGA, PSD, HDR, PPM, and PGM.
Supported audio formats are WAV, MP3, and FLAC. Their MIME types are exported as
`SUPPORTED_IMAGE_MIME_TYPES` and `SUPPORTED_AUDIO_MIME_TYPES`. Convert other
formats (such as WebP images, or WebM microphone recordings) in the browser
before sending them. See the
[documentation](https://ai.google.dev/edge/litert-lm/js#multimodal) for examples
and for settings such as `maxVisionTokensPerImage` and `maxNumImages`.

### Tool Calling

`Conversation` supports automatic tool calling out of the box. Pass tools with
an `execute` implementation in `ConversationConfig.tools`, and `sendMessage()`
and `sendMessageStream()` will automatically execute tool calls in parallel
and feed the results back to the model until it produces a final response:

```ts
import {ToolWithImplementation} from '@litert-lm/core';

const weatherTool: ToolWithImplementation = {
  name: 'get_current_weather',
  description: 'Gets the current weather for a city.',
  parameters: {
    type: 'object',
    properties: {
      city: {type: 'string', description: 'The city name.'},
    },
    required: ['city'],
  },
  execute: async ({city}) => ({city, temperature: 72, condition: 'sunny'}),
};

const conversation = await engine.createConversation({
  tools: [weatherTool],
});

const response = await conversation.sendMessage('What is the weather in Seattle?');
console.log(response.content);
```

#### Customizing or Extending Tool Calling

By default, `automaticToolCalling` is `true` when `tools` are provided. If you
want to approve tool calls, run tools asynchronously, fork conversations with
`clone()`, or otherwise customize the tool-calling loop, set
`automaticToolCalling: false` so `Conversation` returns `tool_calls` directly
without executing them:

```ts
const conversation = await engine.createConversation({
  tools: [weatherTool],
  automaticToolCalling: false,
});

const response = await conversation.sendMessage('What is the weather in Seattle?');
if (response.tool_calls?.length) {
  // Execute tools yourself and send back `{role: 'tool', content: [...]}`.
}
```

**Tip:** See
[`AutoToolChat`](https://github.com/google-ai-edge/LiteRT-LM/blob/main/js/packages/core/src/orchestration/auto_tool_chat.ts)
as an example wrapper that disables `automaticToolCalling` and implements a
custom tool-calling loop on top of `Conversation`.

### Thinking

For reasoning-capable models, configure thinking mode and token budgets via
`thinkingConfig` in `ConversationConfig`, and optionally override it per turn in
`sendMessage()` or `sendMessageStream()`:

```ts
const conversation = await engine.createConversation({
  thinkingConfig: {
    enableThinking: true, // Set to false to disable thinking
    thinkingTokenBudget: 1024, // -1 for unlimited
  },
});

const response = await conversation.sendMessage('Solve this logic puzzle step by step.');
if (response.channels?.['thought']) {
  console.log('Thought:', response.channels['thought']);
}
const answer = typeof response.content === 'string'
  ? response.content
  : response.content
      ?.map((part) => (part.type === 'text' ? part.text : ''))
      .join('');
console.log('Answer:', answer);

// Override thinking config for a single turn
const quickResponse = await conversation.sendMessage(
  'Give a concise answer.',
  { thinkingConfig: { thinkingTokenBudget: 256 } },
);
```

See the [Thinking documentation](https://ai.google.dev/edge/litert-lm/js#thinking)
for more details.
