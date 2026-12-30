# Qwen4-35B-A3B (llama.cpp SYCL, card 1)

Qwen4-35B-A3B (Qwen, MoE, ~3B active, architecture `qwen4_moe`, Apache-2.0), ggml-org's
Q4_K_M GGUF, on llama.cpp on card 1. Only the `qwen4` GPU layout runs it:

```bash
make mode M=qwen4        # Qwen4 on card 1, Qwen3.8-27B on card 0
make mode M=review       # or any other layout to go back
```

- API: `http://localhost:8009/v1` (OpenAI) and `/v1/messages` (Anthropic), model
  `Qwen4-35B-A3B`. Through the gateway, the same model name with an API key.
- Weights: `~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-0000{1,2,3}-of-00003.gguf`
  (32.9 GB). The MTP sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf` is downloaded but not used.
  `QWEN4_MODEL` (a path under `MODELS_DIR`) swaps in another GGUF.
- An image request takes card 1, so qwen4 stops and Qwen3.8-27B carries on; it loads again
  when the image model unloads (10 idle minutes). Requests for `Qwen4-35B-A3B` fail in
  between.

## Image

`ghcr.io/ggml-org/llama.cpp:full-intel-b13499`, pinned by digest. `qwen4_moe` landed in
PR #33626 (first release b12969); the b11669 build gemma, gpt-oss, qwen-coder and devstral
pin cannot load it. Don't move the others to this build without re-measuring them.

## Measured (2026-12-20, card 1, Qwen3.8-27B serving on card 0)

| | |
|---|---|
| Load | ~44 s; the **first request** then takes ~73 s while the per-layer embedding table is read in |
| VRAM at 131k context | 22.6 GB of 32 GB |
| Decode | ~72 tok/s, thinking on or off |
| Prefill | 1,468 tok/s at 28k tokens, 1,175 tok/s at 58k |
| `sum(i*i for i in range(4))` | 14 (correct) |
| Tool calls, 2-3 required args | 12/12 complete (llama.cpp #34529 not seen) |
| Claude Code | fixed a planted bug with Edit in 106 s |

All without speculative decoding. These are smoke tests, not a coding-quality comparison
with Qwen3.8-27B; the agentic harness's writer and review benches would answer that.

## Settings

- `--fit on`, flash attention on (llama.cpp disables one unsupported SYCL path itself),
  q8_0 KV, `--kv-unified`, `--jinja`, two slots. Prompt sharing between slots is off for
  this architecture.
- **Sampling**: temp 0.6, top-p 0.95, top-k 20 (the model card's thinking-mode values);
  the harness sends none. `--n-predict 8192` is only a default for requests without
  `max_tokens`.
- Known upstream issue: llama.cpp #34341 (a Vulkan SET_ROWS crash on B580). This is the
  SYCL build and didn't hit it.
