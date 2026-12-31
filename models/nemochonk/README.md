# NemoChonk

LiteRT-LM formats text conversations for
[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
using the Tekken v15 control tokens. The runtime prepends `<s>` (ID 1), so
[the template](chat_template.jinja) does not add it. Each assistant turn ends
with `</s>` (ID 2). The padding token is `<pad>` (ID 11).

## Chat format

-   System instructions use `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`. Each user turn
    uses `[INST]...[/INST]` without an additional generation prefix.
-   The first user turn is preceded by the tool definitions, if supplied, and a
    single `[MODEL_SETTINGS]...[/MODEL_SETTINGS]` block. The default reasoning
    effort is `high`; `enable_thinking=false` selects `low`. Override this by
    setting `reasoning_effort` in `extra_context` to `low`, `high`, or `max`.
-   The `thought` channel uses `[THINK]...[/THINK]`. The template omits past
    `reasoning_content` unless `preserve_thinking` is true in `extra_context`.
    Keep these settings fixed across turns to preserve the prompt prefix.
-   Tool definitions use `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`. Tool calls in
    the history use `[TOOL_CALLS]name[ARGS]json`, followed by one
    `[TOOL_RESULTS]...[/TOOL_RESULTS]` block per result. Structured values are
    serialized as JSON. Already serialized arguments and string results are
    inserted verbatim. The template formats history; the generic processor does
    not parse this model's generated tool calls into structured responses.

The template inserts user and tool text verbatim. Before rendering untrusted
content, validate that it does not contain reserved tokenizer markers.

## Tokenizer test data

[The tokenizer fixture](testdata/tekken_v15_tokenizer.json) is the Hugging Face
representation of a synthetic Tekken v15 vocabulary, not the model vocabulary.
The fixture reserves 40 IDs, with `<SPECIAL_k>` filling unused ranks. The
`[THINK]` and `[/THINK]` delimiters (34 and 35) are **not** control tokens: they
must survive decoding with `skip_special_tokens=true` so the runtime can
identify the reasoning channel.

The next 256 ranks encode bytes in ascending order. Synthetic merges exercise
rank priority (`bc` before `ab`), UTF-8 (`é`), and the Tekken v15 pre-tokenizer.
For example, its lookahead splits `1234567` into `1`, `234`, and `567`, even
though `12` is a valid merge. The test round-trips both raw text and a
conversation rendered from [the metadata](LlmMetadataProto.pbtext).
