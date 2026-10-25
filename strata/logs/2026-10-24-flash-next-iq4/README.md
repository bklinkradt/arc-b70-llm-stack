# Flash-Next UD-IQ4_XS with every expert in VRAM (2026-10-24)

Strata v0.1.45 (local branch `local-serve`, ba7527d7), both B70s, unsloth UD-IQ4_XS. The
question: does the 4-bit quant beat production's IQ3_XXS once nothing spills to RAM?

The n-gram embedding table (`per_layer_token_embd`, IQ4_NL, 26.8 GiB) was never in VRAM:
Strata reads its rows from the GGUF through the page cache (`PLE direct read` in the engine
log), for both quants. What spilled on 2026-10-20 was experts: 666 read over PCIe and 1,496
run on the CPU.

## Fitting the experts ([`strata-ud-iq4_xs-fit.json`](strata-ud-iq4_xs-fit.json))

| | Experts in VRAM | Over PCIe | On the CPU |
|---|---:|---:|---:|
| 2026-10-20: auto split, 2048 MiB reserve, `NO_HOST=0` | 22,414 | 666 | 1,496 |
| auto split, 512 MiB reserve, `NO_HOST=1` | refused: card 1 835 short | | |
| **`layer_split: 25`, `STRATA_STAGE_TRIM=1`, 512 MiB reserve** | **24,472** | **104** | **0** |

An explicit split lets card 0 drop its copy of the dense weights for layers 25-47, which
`auto` can't (`generate.cpp`: card 0's arena is built before the auto split is known), and
moves two layers off card 1. 415 MiB of VRAM is left free. Without the trim it is refused
again (741 short).

## Speed and the repro (`strata-bench.sh`, [`ud-iq4_xs-fit-default/`](ud-iq4_xs-fit-default/))

| | IQ3_XXS (10-20) | UD-IQ4_XS 10-20 | UD-IQ4_XS fit |
|---|---:|---:|---:|
| Decode code / prose (tok/s) | 85.7 / 67.3 | 87.1 / 63.7 | **90.3 / 69.9** |
| Prefill, ~55k-token prompt (tok/s) | ~2,300 | ~1,980 | 1,921 |
| Canary `range(4)` / `range(5)` | wrong / right | wrong / right | wrong / right |

`repro.py` (5 rounds, temperature 0, thinking off) on today's prompt, which is built from
this repo's files and so differs from 10-20's ([`repro-variant.sh`](repro-variant.sh)):

| Run | Short (early-stopped) rounds |
|---|---:|
| IQ3_XXS, production config | 0/5 |
| UD-IQ4_XS fit, production env (`NO_HOST=1`, `DEVICE_PLAN=1`) | 3/5, twice (deterministic) |
| UD-IQ4_XS fit, `NO_HOST=0`, `DEVICE_PLAN=0` | 1/5 |
| UD-IQ4_XS fit, production env, no prefix reuse | 1/5 |
| UD-IQ4_XS, the 10-20 config again (0/5 on 10-20's prompt) | 1/5 |

Every failure is the same shape: the reply ends with `stop` after 15-66 tokens mid-code
(`base_url: str = "http://localhost:`), so `<|im_end|>` was the argmax. Not garbage,
replacement characters or loops. Round 4 stops at 64 tokens in every UD-IQ4_XS config. The
prefix cache isn't the cause, nor is the fit: the 10-20 config does it too. It looks like
UD-IQ4_XS itself, made worse by the device-built verify plan. Five rounds is a small sample.

## Quality: the yardstick doesn't run on SYCL ([`yardstick/`](yardstick/))

`tools/quant_quality.py run` (teacher-forced, `STRATA_LOGPOS`) in the `strata-sycl-dev`
container, one card. With every expert on the CPU (its default) both quants give perplexity
~147-150 and the text's next token is the argmax at 31% of positions; with 15,425 experts on
the GPU (`--gpu-experts 14000`) every log-probability is NaN. Strata's published figures for
the same set are perplexity ~4.1. So this path is broken on the SYCL port and the IQ4/IQ3
comparison in `compare-iq4-vs-iq3.txt` is meaningless. Serving is unaffected.

Strata's own yardstick (docs/QUANTS.md, R9700 HIP, against Q8_0): UD-IQ4_XS 88.9% same top
token, KL 0.101, perplexity 4.120; IQ3_XXS 84.5%, 0.202, 4.119. Twice as close to Q8_0 in
distribution, no better in perplexity.

## Verdict

Production stays on IQ3_XXS. UD-IQ4_XS now fits and decodes ~5% faster, but prefills ~15%
slower and ends replies early on long prompts where IQ3_XXS doesn't.
