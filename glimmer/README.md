# Muse Glimmer 1.5 30B (llama.cpp SYCL, card 1)

Muse Glimmer 1.5 (Meta, 30B dense, architecture `muse-glimmer`, Apache-2.0, released
2026-12-18), Meta's INT4 Q4_K GGUF plus its INT4 DFlash-2 drafter, on llama.cpp on card 1.
The `glimmer` layout runs it next to Qwen3.8-27B on card 0: `make mode M=glimmer`. The
gateway model is `Muse-Glimmer-1.5-30B`.

- API: `http://localhost:8011/v1`, model `Muse-Glimmer-1.5-30B`.
- Weights: `~/models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.7 GB)
  and `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.9 GB), from `meta-models/Muse-Glimmer-1.5-30B-GGUF`.
- Image: llama.cpp b13499 (as ../qwen4), which knows `muse-glimmer` and `draft-dflash2`.
- Reasoning effort is a request field: `reasoning_effort` (or `chat_template_kwargs`)
  low/medium/high/xhigh, default xhigh. The harness's `enable_thinking` switch does not map onto it.

## Measured (2026-12-20, card 1, Qwen3.8-27B on card 0)

| | DFlash-2 on (default) | off (`GLIMMER_SPEC=none`) |
|---|---|---|
| VRAM at 131k context | 19.9 GB of 32 | 16.9 GB |
| Load | ~50 s | ~50 s |
| Decode, effort low | 96.5 tok/s (85% drafts accepted) | 33.2 tok/s |
| Decode, effort xhigh | 79.8 tok/s (67% accepted) | 32.9 tok/s |
| Prefill 26k / 54k tokens | 853 / 801 tok/s | 863 / 812 tok/s |
| `sum(i*i for i in range(4))` | 14 at low and xhigh | 14 |
| Tool calls, 2-3 required args | 12/12 | 12/12 |
| Claude Code | fixed a planted bug with Edit in 54 s | |

Reasoning on a small coding prompt: ~140 characters at low, ~10k at xhigh (3.6k tokens).
Smoke tests only, not a coding-quality comparison.
