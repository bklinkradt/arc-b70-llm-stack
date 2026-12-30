# GLM-5.3-Flash (llama.cpp SYCL, both cards plus the CPU)

GLM-5.3-Flash (Z.ai, MIT; MoE with 288 routed experts, 8 active, plus one shared expert;
architecture `glm5-next`: hybrid KDA linear attention and MLA with a sparse indexer, 46
layers), Unsloth's UD-IQ3_XXS GGUF, on llama.cpp across both cards. The `glm` layout runs
it and stops Qwen3.8-27B while it runs: `make mode M=glm`. The gateway model is
`GLM-5.3-Flash`.

- API: `http://localhost:8013/v1` (OpenAI) and `/v1/messages` (Anthropic), model
  `GLM-5.3-Flash`. Through the gateway, the same model name with an API key.
- Weights: `~/models/GLM-5.3-Flash-GGUF/UD-IQ3_XXS/` (four shards, 120 GB), from
  `unsloth/GLM-5.3-Flash-GGUF`. `mmproj-F16.gguf` (vision) is downloaded but not loaded;
  it would cost VRAM the experts need. The MTP layer in the GGUF is unused.
- Image: llama.cpp b13499, the same build as qwen4, glimmer and nano (it knows `glm5-next`).
- Reasoning effort: `reasoning_effort` (top level or `chat_template_kwargs`) `low` or
  `high`; anything else, or nothing, is `max`. The template writes it into the system
  turn. The harness's `enable_thinking` switch does not map onto it.
- **One request at a time** (`--parallel 1`), and slow: suited to trying it, not to a team.

## Memory

The weights are twice the VRAM. `--fit` keeps attention, the shared experts and as many
routed experts as fit on the cards (31.0 + 31.0 GiB in use) and leaves ~55 GB of routed
experts to the CPU, which computes them from system RAM (91 GB, 12-core Ryzen 9 9900X).

- The CPU-held experts stay **memory-mapped** (`GLM_LOAD=auto`, the default), so they live
  in the page cache and the kernel can drop them under pressure. ~55 GB stayed available
  after a 56k-token prompt.
- `GLM_LOAD=none` reads them into RAM instead, as llama.cpp's load warning suggests. It
  prefilled ~30% faster but left ~1.5 GB of 91 available after a 56k-token prompt, with
  the GPU driver holding memory the kernel cannot reclaim. Not safe next to anything else.
- Prefill sends the CPU-held experts to the cards once per micro-batch, so
  `--ubatch-size 2048` (`GLM_UBATCH`; llama.cpp's default is 512) nearly doubles it.
- The first request after a load reads the experts in from disk and takes ~1.5 min
  longer.

## Measured (2026-12-21, both cards, `reasoning_effort: low` unless noted)

| | mapped, ubatch 512 | **mapped, ubatch 2048 (default)** | read into RAM, ubatch 2048 |
|---|---|---|---|
| Load | ~75 s | ~75 s | ~2 min |
| Decode | 11-16 tok/s (16 at high) | 14.5 tok/s | 15.8 tok/s |
| Prefill, 26k tokens | 133 tok/s | 227 tok/s | 300 tok/s |
| Prefill, 56k tokens | 107 tok/s | 163 tok/s | 195 tok/s |
| RAM available after 56k | ~58 GB | ~55 GB | ~1.5 GB |

| | |
|---|---|
| `sum(i*i for i in range(4))` | 14 at low and high, direct and through the gateway |
| Tool calls, 2-3 required args | 12/12 complete (ubatch 512), 6/6 at low with each 2048 setup |
| Gateway | effort low/high/default passed through (top level and `chat_template_kwargs`), tool call, streaming |
| Claude Code | fixed a planted bug with Edit in 95 s |

For comparison, Nano decodes at ~60 tok/s and prefills at 525-800 tok/s on the same cards.
At ~15 tok/s decode and ~200 tok/s prefill a harness writer turn on a 26k-token prompt
spends ~2 minutes before its first token, so it is a quality trial at best. Smoke tests
only, not a coding-quality comparison.

## Verdict: too slow for harness work on these cards (2026-12-21)

The agentic_harness writer bench on `local-glm` was stopped before it wrote a test. Its
first writer request (~22k tokens) prefilled at only ~28 tok/s: the run's sandbox needed
RAM, and the kernel evicted the mapped experts, so prefill read them from disk again. At
that rate one writer turn would outlast the harness's stage clock. The layout stays
available for chat or one-off use (`make mode M=glm`). It is not a harness writer or
reviewer here, and it would need more VRAM (experts on the cards) to become one.
