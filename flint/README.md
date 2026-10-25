# Flint (llama.cpp SYCL, both cards)

Flint (Recursive, 39.8B MoE, ~2.5B active, architecture `flint`) as Unsloth's Q8_0 GGUF,
on llama.cpp across both cards. Only the `flint` GPU layout runs it:

```bash
make mode M=flint        # Flint on both cards, no Qwen3.8-27B
make mode M=tp2          # or split / review / big / coder / devstral / flash to go back
```

- API: `http://localhost:8008/v1` (OpenAI) and `/v1/messages` (Anthropic), model
  `flint`. Through the gateway, the same model name with an API key.
- Weights: `~/models/flint-GGUF/flint-Q8_0.gguf` (42.3 GB), from `unsloth/flint-GGUF`.
  `FLINT_MODEL` (a path under `MODELS_DIR`) swaps in another GGUF; `make up` recreates
  the container with it.
- An image request takes card 1, so flint stops and `qwen-vllm` serves chat on card 0
  until the image model unloads (10 idle minutes); then flint loads again.

## Measured (2026-10-23, b11804)

- **Placement**: 23.3 + 24.2 GB of VRAM used with the full 262144 context, so all the
  weights are on the cards.
- **Decode**: ~80 tok/s on short prompts, ~41 tok/s at a 44.7k-token prompt.
- **Prefill**: ~765 tok/s at 44.7k tokens.
- **Layout switch**: into `flint` 43-54 s from cold, 17 s with the GGUF still in the page
  cache; out of `flint` to `review` 75 s (Gemma ~30 s, Qwen3.8-27B 75 s).
- **Tool calls**: llama.cpp parses Flint's XML into OpenAI `tool_calls`, both directly and
  through the gateway: a single call, three parallel calls, a tool-result round trip, and
  5/5 runs of two parallel calls after a 44.7k-token prompt, with no XML left in the
  content or reasoning (the failure in llama.cpp issue #31000 did not show up).

Speed options and the long-context check are in
[`../llamacpp-bench/logs/2026-10-23-flint/`](../llamacpp-bench/logs/2026-10-23-flint/README.md):
an f16 KV cache decodes 25% faster at 45k tokens; 4-bit GGUFs don't speed up decode;
long-context answers are correct to 106k on SYCL.

**Use Recursive's setup in agent loops**: keep earlier turns' `reasoning_content` and send
no thinking budget. Dropping the reasoning made Flint re-read one file 17 times in a row;
a 4096-token budget made its answer run on past 20k tokens. With both as Recursive asks, a
harness planner replay (77.9k-token prompt) gave a correct, schema-valid plan: 19.5k
tokens, mostly reasoning, in 784 s (140 s prefill, 30 tok/s decode).

## Why Q8_0, not BF16

The BF16 checkpoint (`RecursiveSI/flint`, 79.6 GB) is bigger than the two cards' 64 GB,
so it would keep ~20 GB of experts in system RAM. Recursive's own serving kit is SGLang on
one B300 or H200 (NVIDIA only), and the checkpoint has no Transformers code, so vLLM can't
load it either. Q8_0 fits both cards with room for the full context.

## Settings

Copied from qwen-coder (`../qwen-coder`): `--fit`, layer split, flash attention, q8_0 KV
cache, `--kv-unified`, `--jinja`, four slots.

- **llama.cpp build**: b11804 (`c7fc50941`). Flint support landed in b11801 (PR #30928,
  2026-10-21); the stack's b11669 can't load it, so this is the one container on a newer
  build. The PR was checked on CPU, CUDA and Metal, not SYCL, and notes a 10-30% slowdown
  from its activation scaling.
- **262144 context**, the model's maximum. Only the 14 full-attention layers keep KV for
  the whole context (~3.7 GiB at 256k, q8_0); the 35 sliding-window layers keep 513 tokens.
- **Sampling**: temperature 1.0, top-p 0.95, top-k 20, from the model card; the harness
  sends none. `--n-predict 32768` is the default output budget, as the card asks for on
  hard problems.
- **Reasoning**: the template has no `enable_thinking` switch, and `reasoning_effort` does
  nothing either. A request's `"thinking_budget_tokens": N` (or `reasoning_budget_tokens`)
  caps it: llama.cpp ends the think block after N tokens, and 0 turns it off. It passes
  through the gateway. On one easy coding prompt, 0, 256 and 1024 all still answered
  correctly, tool calls included; quality on harder work is untested. No server default
  (`--reasoning-budget`) is set. Keep the returned `reasoning_content` in the history (the
  model card asks for it); the template sends it back as `<think>`.
- **Tool calls** are GLM-style XML, `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`,
  one or more per turn.
- **Chat template**: the one in the GGUF. The PR says the template needs a follow-up
  for hexadecimal string escapes, and llama.cpp issue #31000 reports tool calls left in
  the reasoning instead of sent (NVFP4, b11823, OpenCode). Probe tool calls before an
  agentic run.
