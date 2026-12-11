# Inkling 2

Canonical LiteRT-LM prompt template and metadata configuration for the Thinking
Machines Inkling 2 model family (e.g. Inkling 2 Mini).

## Chat Template

-   Canonical template: `chat_template.jinja`
-   Specification reference:
    [thinkingmachines/Inkling-2-Mini `chat_template.jinja`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja)

### Features & Standardization

1.  **Role & Content Delimiters**:

    -   Uses Inkling 2's native role tokens (`<|message_system|>`,
        `<|message_user|>`, `<|message_model|>`, `<|message_tool|>`), content
        type markers (`<|content_text|>`, `<|content_image|>`,
        `<|content_thinking|>`, `<|content_xml|>`,
        `<|content_invoke_tool_json|>`), and per-segment `<|end_message|>`
        terminator.
    -   Assistant turns end with `<|content_model_end_sampling|>` (EOS token
        `200006`). No BOS token or trailing generation-prompt prefix is emitted;
        the model selects whether to begin decoding with
        `<|message_model|><|content_thinking|>`,
        `<|message_model|><|content_text|>`, or
        `<|message_model|>{function_name}<|content_invoke_tool_json|>`.

2.  **Thinking Mode Toggle**:

    -   Adheres strictly to the LiteRT-LM Chat Template Standard
        `enable_thinking` variable (defaults to `true`).
    -   Emits `<|message_system|><|content_text|>Thinking effort level:
        0.9<|end_message|>` when `enable_thinking` is `true` (matching the
        upstream default effort `0.9`), or `Thinking effort level: 0` when
        `enable_thinking` is `false`.
    -   Placed immediately before the first non-system message (or at the end
        when `messages` is empty or contains only `system` messages), keeping
        incremental multi-turn prefixes stable.
    -   `LlmMetadataProto.pbtext` defines the `thought` reasoning channel
        (`<|message_model|><|content_thinking|>` .. `<|end_message|>`,
        `is_reasoning_channel: true`).

3.  **Tool Calling**:

    -   Declares tools ahead of all conversation messages in a
        `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`
        block.
    -   Formats assistant tool calls as
        `<|message_model|>{name}<|content_invoke_tool_json|>{"name":"{name}","args":{...}}<|end_message|>`.
    -   Expands bundled LiteRT-LM `tool_response` items inside `role: "tool"`
        messages into individual
        `<|message_tool|>{name}<|content_text|>{response}<|end_message|>`
        segments.
    -   Uses `llm_model_type { generic_model {} }` with `text_content_config`
        (`start: "<|message_model|><|content_text|>"`,
        `end: "<|end_message|>"`) and `tool_call_config` (`json_syntax` with
        `payload_marker: "<|content_invoke_tool_json|>"`) in
        `LlmMetadataProto.pbtext` so assistant text segments and JSON tool
        calls are unwrapped cleanly without a model-specific data processor.

4.  **Multimodal Placeholders**:

    -   Emits `<|content_image|><|unused_200054|><|end_message|>` for `image`
        parts in `user` and `tool` messages. Raises an error on `audio` and
        `video` parts, matching upstream Inkling 2.

5.  **Deliberate Deviations from Upstream**:

    -   **Standard `enable_thinking` instead of `reasoning_effort`**: Uses only
        standard LiteRT-LM schema inputs (`messages`, `tools`,
        `enable_thinking`) so the template passes strict schema validation and
        works with the public LiteRT-LM API.
    -   **No `{% generation %}` tags**: Removed training-only Jinja2 extension
        tags unsupported by Minijinja.
    -   **Past reasoning omitted**: Past assistant turns omit
        `reasoning_content` so LiteRT-LM's KV-cache thought-channel filtering
        does not re-prefill prior thinking blocks.
    -   **Minijinja `| tojson` spacing**: Minijinja's `tojson` filter formats
        nested JSON objects/arrays with spaces after `:` and `,` (rather than
        Python's `separators=(",", ":")` kwargs).

## Model Conversion

To convert and package an Inkling 2 Mini checkpoint into `.litertlm` format
using `litert-torch`:

```bash
python -m litert_torch.generative.export_hf \
  --model=/path/to/Inkling-2-Mini \
  --litert_lm_llm_metadata_override=models/inkling2/LlmMetadataProto.pbtext \
  --output_dir=/path/to/output_dir
```
