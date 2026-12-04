# LFM3

Canonical LiteRT-LM prompt templates and metadata configuration for the Liquid
AI LFM3 model family (including `LiquidAI/LFM3-1.7B`).

## Chat Template

-   Canonical template: `chat_template.jinja`
-   Specification reference:
    [LiquidAI/LFM3-1.7B Chat Template](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/chat_template.jinja)

### Features & Standardization

1.  **Tool Calling**:

    -   Tool declarations are unwrapped to their inner function objects (with
        `defer_loading` stripped) and appended to the system prompt inside
        `<tools>...</tools>` tags.
    -   Assistant function calls use XML tags:
        `<tool_call>\n<function=name>\n<parameter=arg>\nvalue\n</parameter>\n</function>\n</tool_call>`,
        separated by a blank line (`\n\n`) for parallel tool calls.
    -   Tool responses are rendered under the `tool` role inside
        `<tool_response>...</tool_response>` tags. Bundled `tool_response`
        content items from parallel calls are emitted as consecutive `tool`
        turns.

2.  **Thinking Mode Toggle**:

    -   Uses the standard `enable_thinking` input variable (defaults to `true`).
    -   When `enable_thinking=true`, the generation prompt appends `<think>`.
    -   When `enable_thinking=false`, the generation prompt appends
        `<think></think>`.
    -   `LlmMetadataProto.pbtext` defines the `thought` channel with `<think>`
        and `</think>` delimiters.

3.  **Multimodal Placeholders**:

    -   `image` parts render as `<|vision_start|><|image|><|vision_end|>`.
    -   `video` parts render as `<|vision_start|><|video|><|vision_end|>`.

4.  **Deliberate Deviations from Upstream**:

    -   **Prefix stability for KV cache reuse**: Past assistant turns are
        rendered uniformly without retroactively stripping `<think>...</think>`
        blocks before the last user turn, and the non-standard
        `preserve_thinking` variable is omitted. Assistant turns without a
        closing `</think>` tag are prefixed with `<think></think>` to match
        LFM3's training format.
    -   **Dynamic tool loading & `CONTINUE_FINAL_MESSAGE_TAG`**: Upstream
        `tool_reference` / `additional_tools` dynamic tool-loading branches and
        `CONTINUE_FINAL_MESSAGE_TAG` handling are omitted because LiteRT-LM
        passes only the standard schema inputs.

## Model Conversion

To convert and package an LFM3 Hugging Face model into `.litertlm` format using
`litert-torch`:

```bash
python -m litert_torch.generative.export_hf \
  --model=/path/to/lfm3_checkpoint \
  --litert_lm_llm_metadata_override=models/lfm3/LlmMetadataProto.pbtext \
  --quantization_recipe=dynamic_wi4b32_afp32 \
  --output_dir=/path/to/output_dir
```
