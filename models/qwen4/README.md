# Qwen 4

Canonical LiteRT-LM prompt template and metadata configuration for the Qwen 4
model family.

## Chat Template

-   Canonical template: `chat_template.jinja`
-   Specification reference:
    [Qwen/Qwen4-35B-A3B `chat_template.jinja`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenizer-compat/chat_template.jinja)

### Features & Standardization

1.  **Reasoning Effort & Thinking Mode**:

    -   Every prompt starts with a `system` block
        `Reasoning effort is set to <effort>.`, followed by the tool list when
        `tools` are given. A user `system` message gets its own `system` block.
    -   Supports `reasoning_effort` in `extra_context` with values `'xhigh'`,
        `'high'` (default), `'low'` and `'off'`. `enable_thinking=false` maps
        to `'off'`.
    -   The generation prompt ends with `<think>`, or `<think></think>` when
        the effort is `'off'`. `<think>` and `</think>` have no surrounding
        newlines.
    -   `preserve_thinking` (in `extra_context`, default `false`) renders the
        `reasoning_content` (or `reasoning`) of past assistant turns as
        `<think>REASONING</think>` when `true`. Defaulting to `false` matches
        LiteRT-LM's default KV-cache channel filtering
        (`filter_channel_content_from_kv_cache = true`) and drops the reasoning
        of every past assistant turn (`<think></think>`). This differs from the
        release template, which drops it only before the last `user` turn:
        that would re-render earlier turns differently when a new user turn
        arrives and break LiteRT-LM's incremental multi-turn rendering.

2.  **XML Tool Calling**:

    -   Formats tool declarations inside `<tools>...</tools>` in the `system`
        turn after `Reasoning effort is set to <effort>.`.
    -   Formats assistant tool calls using `<tool_call>\n<function=name>` and
        `<parameter=key>\nvalue\n</parameter>` XML blocks, emitted immediately
        after assistant `content` and with no separator between parallel calls
        (`</tool_call><tool_call>`).
    -   Renders tool results with the `tool` role
        (`<|im_start|>tool\n...\n<|im_end|>`).
    -   Configures `qwen4` (`Qwen4DataProcessor`) and `ToolCallConfig`
        (`regex_syntax`) in `LlmMetadataProto.pbtext` to parse XML function
        calls and preprocess vision inputs.

3.  **Multimodal Placeholders**:

    -   Emits `<|vision_start|><|image_pad|><|vision_end|>` for `image` items
        and `<|vision_start|><|video_pad|><|vision_end|>` for `video` items,
        with optional `Picture N: ` / `Video N: ` labels when
        `add_vision_id=true`.

4.  **Thinking Channel & Stop Tokens**:

    -   Defines the `thought` reasoning channel (`<think>` .. `</think>`,
        `is_reasoning_channel: true`).
    -   Sets `stop_tokens` to `<|im_end|>` and `<|endoftext|>`, `pad_token` to
        `<|endoftext|>`, and default `TOP_P` sampling (`temperature: 1.0`,
        `k: 20`, `p: 0.95`) matching `generation_config.json`.
