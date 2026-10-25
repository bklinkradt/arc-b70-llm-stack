# Devstral Small 2 24B (llama.cpp SYCL, card 1)

Devstral Small 2 24B Instruct 2512 (Mistral, dense, architecture `mistral3`) by Unsloth,
Q4_K_M GGUF, on llama.cpp across card 1. Only the `devstral` GPU layout runs it:

```bash
make mode M=devstral     # Devstral on card 1, Qwen3.8-27B on card 0
make mode M=review       # or split / tp2 / big / coder to go back
```

- API: `http://localhost:8006/v1` (OpenAI) and `/v1/messages` (Anthropic), model
  `Devstral-Small-2`. Through the gateway, the same model name with an API key.
- Weights: `~/models/Devstral-Small-2-24B-GGUF/Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf`
  (14.3 GB). `DEVSTRAL_MODEL` (a path under `MODELS_DIR`) swaps in another GGUF; `make up`
  recreates the container with it.
- An image request takes card 1, so devstral stops and Qwen carries on; it loads again when
  the image model unloads (10 idle minutes). Requests for `Devstral-Small-2` fail in between.

## Settings

Copied from gemma (`../gemma`): llama.cpp b11669, flash attention, q8_0 KV cache,
`--kv-unified`, `--jinja`; four slots as in qwen-coder.

- **131072 context, not measured yet.** KV per token is 40 layers x 8 KV heads x 128 x 2
  = 81920 values, 85 KiB at q8_0, so 131072 tokens take 10.6 GiB; with 13.3 GiB of weights
  and 1-2 GiB of compute buffer that is ~26 of the card's 32 GB. Four slots share the pool,
  so one request can use all of it. If it fails to allocate at warm-up, lower `--ctx-size`.
- **Sampling**: `--temp 0.15`, the Devstral Small 2 model card's recommendation; the
  harness sends none. `--n-predict 8192` caps a runaway, as for qwen-coder.
- **Chat template**: the one embedded in the GGUF (Unsloth's copy of Mistral's). It raises
  on a second system message and on any role but user, assistant and tool, and requires
  user/assistant turns to alternate (tool calls and results excepted). The bake-off
  (`../gemma/README.md`) used a patched template for Claude Code, which sent extra system
  messages, and found Devstral dropped the `[TOOL_CALLS]` token on Claude Code's long prompt,
  writing tool calls as text. That patched template is not in this repo. The harness sends
  one system message, so the embedded one is used; check it with the harness's
  `scripts/probe_tool_calls.py` (short call, ~40k-token prompt, harness message order)
  before a run, and add `--chat-template-file` with a patched copy if it fails.
