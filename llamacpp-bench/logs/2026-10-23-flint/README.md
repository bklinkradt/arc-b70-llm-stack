# Flint on the B70s: long context, speed and 4-bit quality (2026-10-23)

Run with `../../flint-bench.sh` (stop / longctx / bench / quality / spec / restore) on
llama.cpp b11804 (`c7fc50941`), SYCL, and the same commit built for Vulkan on Mesa 26.2.
Two agentic-harness runs on Flint failed with runaway answers and repeated tool calls
past ~75k tokens; the question was whether that was Flint or the SYCL backend, which
the llama.cpp Flint PR never tested, and whether a 4-bit GGUF would speed it up.

## Long context: the backend is fine

`longctx.txt`: a passphrase hidden mid-prompt in this repo's text (topped up with
Python's standard library), asked for at the end, two runs per size, thinking budget 1024.

- Correct and ended normally (finish `stop`, 84-1033 tokens) at every size from 30k to
  106.5k prompt tokens, on Q8_0 SYCL across both cards, UD-Q4_K_XL SYCL on card 1 and
  UD-Q4_K_XL Vulkan on card 1.
- Perplexity of UD-Q4_K_XL on the same 65536 tokens: 9.78 in 4096-token windows, 8.79 in
  one 65536-token window. More context helps, as it should if attention is right.

So the backend isn't the cause. Nor, it turned out, was the model: a later replay of the
harness planner with Recursive's setup (earlier reasoning kept, no thinking budget) gave
a correct plan, so the failures came from dropping earlier reasoning and from the
thinking budget. (The code-edit test below also looped, but at temperature 0 with
thinking off, where reasoning models often loop; it says little about normal use.)

## Speed (`bench-sycl.md`, llama-bench, tok/s)

| | KV | pp2048 | tg128 | pp2048 @ 45k | tg128 @ 45k |
|---|---|---:|---:|---:|---:|
| Q8_0, both cards (production) | q8_0 | 1759 | 84.8 | 535 | 43.7 |
| Q8_0, both cards | f16 | 1758 | 89.5 | 532 | **54.5** |
| UD-Q4_K_XL, card 1 | q8_0 | 1551 | 85.9 | 486 | 45.7 |
| UD-Q4_K_XL, card 1 | f16 | 1543 | 90.2 | 489 | **57.8** |
| Recursive q4_1, card 1 | f16 | 1101 | 84.4 | 443 | 55.1 |
| UD-Q4_K_XL, both cards | f16 | 1560 | 91.2 | 513 | 55.0 |

- **4-bit doesn't speed up decode**: half the weight bytes, ~1% faster. Decode is bound by
  per-token kernel overhead (2.5B active over 49 layers of small kernels), not memory
  bandwidth, which is where Recursive's fused Metal "megakernel" gets its 125 tok/s.
- **f16 KV cache: +25% decode at 45k** on both Q8_0 and Q4, prefill unchanged. Costs
  ~3.7 GiB more VRAM at 262144 context.
- Splitting across two cards costs nothing; one card holds Q4 with the full context.
- **Vulkan is slower at length**: at 106.5k, 14.4 vs 27.9 tok/s decode and 178 vs 423
  tok/s prefill (`longctx.txt`). Not benchmarked further.

## 4-bit quality (`quality.txt`, KL divergence against Q8_0, 60 x 2048 tokens)

| | Mean KLD | Same top token | PPL ratio |
|---|---:|---:|---:|
| UD-Q4_K_XL | 0.206 | 89.6% | 1.027 |
| Recursive q4_1 | 0.434 | 83.0% | 1.005 |

UD-Q4_K_XL stays closer to Q8_0. For scale, the vLLM Flint PR reports BF16 agreeing with
an FP32 reference on only 90-96% of top tokens: the model is ill-conditioned.

## N-gram speculative decoding (`spec.txt`, UD-Q4_K_XL card 1, code edit)

| spec-type | decode tok/s, 3 runs |
|---|---|
| none | 78.6, 85.2, 82.5 |
| ngram-mod | 161.2, 93.3, 116.8 |
| ngram-simple | 110.7, 131.7, 138.6 |

1.4-1.9x on output that repeats the prompt, but confounded: most runs looped to the
8192-token cap, and repeated text is easy to draft. Retest on runs that end normally
before relying on it.

## SYCL against CPU on the same weights (`numerics.txt`)

`flint-bench.sh numerics-cpu` / `numerics-sycl`: KL divergence of SYCL Q8_0 (both cards)
against llama.cpp's CPU backend on the same Q8_0 file and the same commit (CPU image
`full-b11804`), 16 x 2048 tokens. Before this, llama.cpp's rendered prompt and token ids for
one agent conversation (tools, reasoning, tool calls and results, escaped tags, NUL, Unicode)
matched the reference (jinja2 + Hugging Face tokenizers) byte for byte.

| SYCL setting | Mean KLD | Median KLD | Same top token | PPL vs CPU |
|---|---:|---:|---:|---:|
| defaults (production) | 0.148 | 0.0072 | 91.0% | +2.6% |
| `GGML_SYCL_FA_ONEDNN=0` | 0.145 | 0.0072 | 90.9% | +2.3% |
| `-fa off` | 0.148 | 0.0071 | 90.9% | +3.1% |
| `GGML_SYCL_DYNAMIC_PRECISION=F32` | 0.151 | 0.0072 | 90.8% | +3.4% |
| `GGML_SYCL_ENABLE_FUSION=0` | 0.143 | 0.0072 | 91.1% | +2.4% |
| `GGML_SYCL_ENABLE_OPT=0` | 0.151 | 0.0071 | 91.0% | +1.3% |

Far from the ~0.001-0.01 two backends usually show on identical weights, but no switch
moves it, and it matches the vLLM PR's 90-96% top-token agreement between BF16 and FP32:
Flint amplifies ordinary rounding differences, with a small median and a heavy tail. The
CPU backend quantizes activations too, so it isn't ground truth; settling which side is
closer needs a BF16 reference. These runs exercise the prompt-processing kernels, not
single-token decode.
