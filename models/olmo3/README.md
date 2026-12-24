# OLMo 3 Instruct

LiteRT-LM chat template for the OLMo 3 Instruct models (for example
[allenai/Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct)),
ported from the upstream Hugging Face `chat_template.jinja`.

## Format

ChatML turns (`<|im_start|>{role}\n...<|im_end|>\n`) with:

*   **Default system prompt.** Without a system message, upstream always renders
    `You are a helpful function-calling AI assistant. ` plus either
    `You do not currently have access to any functions. <functions></functions>`
    or the function-calling instructions and
    `<functions>{tools json}</functions>`. This template keeps that block so
    single-turn prompts match upstream token for token.
*   **Tools.** Declarations are rendered as one JSON list inside
    `<functions>...</functions>` (appended to a user system message as well).
*   **Tool calls.** Prompt-history tool calls are rendered as
    `<function_calls>name(key=<json value>, ...)</function_calls>`, one call per
    line. Response-side tool-call parsing (`tool_call_config` /
    `supports_function_calling`) is left disabled pending a dedicated runtime
    parser for OLMo 3's Python-call-with-JSON syntax (RE2 `regex_syntax` cannot
    safely parse nested JSON arguments or string values containing `=`).
*   **Tool responses.** One `environment` turn per response (JSON for mappings /
    lists), also when LiteRT-LM bundles parallel responses in one `tool`
    message, matching upstream's one turn per tool message.
*   **No thinking mode.** The Instruct model has no reasoning channel
    (`OLMo-3-*-Think` is a separate model); `enable_thinking` is ignored.
*   **No BOS.** Upstream `apply_chat_template` adds none, so there is no
    `start_token`.

## Deviations from upstream

*   Upstream ends the *last* assistant message with `eos_token`
    (`<|endoftext|>`) instead of `<|im_end|>\n`. LiteRT-LM reuses the KV cache
    across turns, so every assistant turn ends with `<|im_end|>\n` here
    (prefix-stable). This only affects history ending on an assistant turn.
*   Upstream `message['functions']` / `message['function_calls']` string fields
    are not supported; use the standard `tools` / `tool_calls`.
