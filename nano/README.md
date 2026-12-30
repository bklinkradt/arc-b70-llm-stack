# Mistral 5 Nano Preview (llama.cpp SYCL, both cards)

Mistral 5 Nano Preview (`NemoChonk-Nano-95B-A7B`: MoE 95.2B total / 6.7B active,
architecture `nemochonk`, hybrid linear attention, Mistral 5 Ecosystem open-weight licence,
released 2026-12-17), Unsloth's UD-Q4_K_XL GGUF, on llama.cpp across both cards. The `nano`
layout runs it and stops Qwen3.8-27B while it runs: `make mode M=nano`. The gateway model
is `Mistral-5-Nano`.

- API: `http://localhost:8012/v1`, model `Mistral-5-Nano`.
- Weights: `~/models/NemoChonk-Nano-95B-A7B-GGUF/UD-Q4_K_XL/` (two shards, 53.4 GB),
  from `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`. The MTP head is not downloaded.
- Image: llama.cpp b13499 (nemochonk landed in PR #35028, b13465).
- Reasoning effort: `reasoning_effort` (top level or `chat_template_kwargs`) low/high/max,
  default high; the GGUF's template writes it into `[MODEL_SETTINGS]` (checked with
  `/apply-template`). The harness's `enable_thinking` switch does not map onto it.

## Measured (2026-12-20, both cards)

| | |
|---|---|
| VRAM at 131k context | 29.6 + 26.9 GB of 64 (all weights on the GPUs; small KV, linear attention) |
| Load | ~40 s; the first request then takes ~75 s more |
| Decode | 59.5 tok/s at low and high |
| Prefill | 798 tok/s at 27k tokens, 525 tok/s at 56k |
| `sum(i*i for i in range(4))` | 14 at low and high |
| Tool calls, 2-3 required args | 12/12 |
| Claude Code | fixed a planted bug with Edit in 19 s |

It reasons at length even at low: ~3.5k tokens (10k characters) on a small coding prompt,
~5.7k at high. Smoke tests only, not a coding-quality comparison.
