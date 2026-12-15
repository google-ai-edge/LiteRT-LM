# LiteRT-LM CLI

Command-line tool for LiteRT-LM, the **production-ready** orchestration layer to
run LLMs with LiteRT, engineered for **high-performance**, **cross-platform**
execution.

- **Documentation**: [https://ai.google.dev/edge/litert-lm/cli](https://ai.google.dev/edge/litert-lm/cli)
- **GitHub**: [https://github.com/google-ai-edge/LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)

## Sampling with `litert-lm serve`

For `POST /v1/chat/completions`, omit all four sampling fields to use the
engine's sampler. If you send any of them, the server fills in missing values.
JSON `null` counts as omitted.

| Field | Default for partial requests | Effect |
| --- | --- | --- |
| `top_k` | Model value if greater than 1, otherwise `40` | Limits the number of candidate tokens. |
| `top_p` | `0.95` | Sets the cumulative probability cutoff. |
| `temperature` | `1.0` | Controls randomness. Zero selects greedy decoding. |
| `seed` | `0` | Initializes the random number generator. |

An explicit `top_k` always takes precedence. At `temperature=0`, decoding
is greedy and the server skips the model lookup. To see the model's
sampling settings, run `litert-lm describe <model_id>`.

For example, after importing a model as `qwen`, send this request body.

```json
{
  "model": "qwen,cpu",
  "messages": [{"role": "user", "content": "Invent a magical island name."}],
  "temperature": 1.5,
  "seed": 1,
  "reasoning_effort": "none",
  "max_completion_tokens": 32
}
```

Earlier versions, including 0.20.1, used `top_k=1` for partial requests
without `top_k`. To keep that greedy behavior, set `top_k=1` explicitly.
With the OpenAI Python client, pass this LiteRT-LM extension through
`extra_body={"top_k": 1}`. To enable sampling on 0.20.1, use a positive
temperature and `extra_body={"top_k": 40}`.
