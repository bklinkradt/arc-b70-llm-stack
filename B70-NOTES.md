# Arc Pro B70 pitfalls and fixes

Everything here cost time to find. Each entry gives the symptom, the cause, the fix, and
where the detail lives. Test machine: 2× Intel Arc Pro B70 (32 GB), each on PCIe Gen5 x8,
Fedora 44, kernel 7.2.7 (`xe` driver, GuC 70.72.1), vLLM v0.30.0 XPU. Findings are dated
because this stack moves fast: re-check anything older than a few months.

## Hardware and PCIe

### A card links at Gen4 even though the BIOS forces Gen5 (2026-10-01)
- **Symptom:** one card at 16 GT/s, the other at 32 GT/s. Forcing Gen5 in the BIOS
  doesn't help, and swapping slots moves the problem with the card.
- **Cause:** a setting stored on the card itself, "PCIe Gen4 Downgrade", visible in
  `sudo xpu-smi config -d <id>`. Reading it needs root; without root it shows N/A.
- **Fix:** `sudo xpu-smi config -d <id> --pciedowngrade 0`, then a full power-off. A
  reboot isn't enough.

### `lspci` says the GPU is at 2.5 GT/s x1
- **Cause:** the GPU sits behind a PCIe switch on the card (`8086:e2f0` / `8086:e2ff`),
  and its own link is virtual. The real link is on the card's upstream bridge (the
  `e2ff` device) and on the CPU root port above it.
- **Check:** `cat /sys/bus/pci/devices/<bridge>/current_link_{speed,width}`, or look for
  the kernel line "available PCIe bandwidth" in `dmesg`.
- **Does Gen4 vs Gen5 matter?** Not for single-card decode (~49 tok/s either way). It
  does for TP=2: the all-reduce runs at ~28 GB/s, the Gen5 x8 copy limit.

### Each card draws ~46 W at idle (fixed 2026-10-16)
- **Symptom:** ~46 W per card with nothing running, model loaded or not, with the GPU
  cores in C6. The card's own counters split it as ~26 W GPU package and ~20 W for the
  rest (VRAM, power circuitry, fan, on-card switch).
- **Cause:** PCIe ASPM was disabled in the BIOS, so the CPU root ports reported "ASPM not
  supported" (`sudo lspci -vv -s 00:01.1`). Linux could only enable L1 on the virtual
  link inside the card.
- **Didn't help:** a lower clock floor (`tile0/gt0/freq0/min_freq` 1200 → 400 MHz), since
  the GPU cores are already idle. Runtime suspend can't help while a model is loaded,
  because a compute context keeps the card awake.
- **Fix:** enable PCIe ASPM in the BIOS (Gigabyte X870E, BIOS F3c). Afterwards
  `cat /sys/bus/pci/devices/<e2ff bridge>/link/l1_aspm` reads 1 on both cards.
- **Result:** fans dropped from ~1450 to ~90 rpm and VRAM from 46-50 °C to 28 °C at
  idle. Speed didn't change: gpt-oss-120b across both cards still decodes at 88 tok/s,
  and 384-390 / 47-48 tok/s prefill / decode at 36k tokens. One-card Qwen decodes at
  74 tok/s. No AER errors or xe faults.
- **Caveat:** with ASPM on, the cards' power telemetry (hwmon energy counters, and
  `xpu-smi`, which feeds Grafana) is wrong at idle. Readings jump between 0, 5 and
  30 W, and the package reads higher than the whole card. Use a wall meter for idle
  numbers.

## vLLM on XPU

### TP=2 hangs both cards (fixed 2026-10-01)
- **Symptom:** `--tensor-parallel-size=2` freezes, the kernel logs `xe ... Check job
  timeout ... not started` on both cards at the same moment, then GT resets,
  devcoredumps and `UR_RESULT_ERROR_DEVICE_LOST`.
- **Cause:** oneCCL's SYCL all-reduce kernels on Intel compute runtime 26.27 / IGC 2.38.2,
  the versions in `vllm/vllm-openai-xpu:v0.30.0`. Not oneCCL itself, and not PCIe.
- **Workaround that loses the gain:** `CCL_ENABLE_SYCL_KERNELS=0` is stable but
  host-staged (~4 GB/s, ~100 µs per decode all-reduce), so TP=2 is no faster than one card.
- **Fix:** upgrade to compute runtime 26.35 + IGC 2.41.5
  ([`qwen-vllm/runtime-26.35/Dockerfile`](qwen-vllm/runtime-26.35/Dockerfile), a plain
  `dpkg -i` on top of the upstream image). TP=2 then decodes at 109 vs 71 tok/s and
  prefills ~1.75x faster. Details:
  [qwen-vllm/README.md](qwen-vllm/README.md#tensor-parallel-tp2). Measure your own cards
  with [`qwen-vllm/linkbench.py`](qwen-vllm/linkbench.py).

### Long MTP generations turn into gibberish (fixed 2026-09-26)
- **Symptom:** with MTP speculative decoding and prefix caching both on, about 1 in 5
  long replies degenerate into newline floods or gibberish once they cross a 2048-token
  cache block.
- **Cause:** the GDN conv-state kernels in Intel's `intel/llm-scaler-vllm:0.26.0-b2`
  lack vllm-xpu-kernels #544/#545.
- **Fix:** upstream `vllm/vllm-openai-xpu:v0.30.0` (vllm-xpu-kernels 0.1.14.1). Check any
  image with [`qwen-vllm/repro.py`](qwen-vllm/repro.py), whose ~21k-token agent-style
  prompts catch this and short benchmarks don't. The analysis is in
  [`qwen-vllm/docs/intel-xpu-stack.html`](qwen-vllm/docs/intel-xpu-stack.html).

### `oneCCL: ... ze_data was not initialized`
- **Cause:** oneCCL `dlopen`s the unversioned `libze_loader.so`, which only the
  `libze-dev` package provides. vLLM initialises oneCCL even on one GPU.
- **Fix:** keep `libze-dev` installed in custom images.

### oneCCL can't find the GPUs in Docker
- **Cause:** oneCCL scans `/dev/dri/by-path`, and device passthrough doesn't create
  those symlinks.
- **Fix:** pass `/dev/dri` and mount `/dev/dri/by-path:/dev/dri/by-path:ro`
  ([`qwen-vllm/docker-compose.yml`](qwen-vllm/docker-compose.yml)).

### Picking a card
- Level Zero lists only Intel GPUs, in PCI order, so an AMD or other iGPU never shifts
  the numbering. `ZE_AFFINITY_MASK=0`, `1` or `0,1` picks cards.
- Vulkan ignores `ZE_AFFINITY_MASK`; to hide a card from Vulkan, pass only its
  `/dev/dri/by-path/pci-…` nodes.

### Settings that didn't help
- **XPU graphs:** no decode gain, 2.5 GiB of VRAM vLLM doesn't budget for, and with MTP
  they pad state slots in a way the SYCL GDN kernels don't handle. Leave
  `VLLM_XPU_ENABLE_XPU_GRAPH=0`.
- **fp8 KV cache and fp16 dtype:** no meaningful gain.
- **Compute runtime 26.35 on one card:** same speed as 26.27. It only matters for TP=2.
- **FP8 weights instead of INT4 (2026-10-02):** `Qwen3.8-27B-FP8` (block-wise e4m3) on
  TP=2 decodes ~43% slower (62 / 46 vs 109 / 83 tok/s code / prose) and prefills 20–37%
  slower, with bf16 or fp16 activations alike. The block-scaled FP8 GEMM is the cost,
  not just the extra bytes. [Numbers](qwen-vllm/logs/2026-10-02-fp8-tp2/summary.txt).
- **FP8 weights for quality (2026-10-19):** INT4 answers `sum(i * i for i in range(4))`
  as 30 (correct 14) with thinking off; FP8 answers 14. So `vllm-tp2` served FP8 to the
  agentic harness for a trial: canary 6/6, `repro.py` 0/40 corrupted, 62 / 44 tok/s, a
  341k-token KV cache (bf16; INT4's FP8 cache holds 882k). The harness showed no
  advantage over INT4, so TP=2 went back to INT4: FP8 costs ~43% decode for nothing
  measurable. The canary failure doesn't carry over to real work, at least for the
  harness. [Validation](qwen-vllm/logs/2026-10-19-fp8-prod/validate.txt).

### MTP draft depth
3 drafts is best for Qwen3.8-27B: ~68–72 tok/s on code and ~50–53 on prose, vs ~31
without MTP. Depth 4 gains 2–4% on code and loses 4–7% on prose.
[Sweep](qwen-vllm/README.md#mtp-draft-depth).

### Benchmark at temperature 0
With MTP, sampling at 0.7 changes how many drafts are accepted, which swings decode by
20+ tok/s between runs. At temperature 0, runs repeat within ±1.5 tok/s.
[`qwen-vllm/bench.py`](qwen-vllm/bench.py) takes the temperature as an argument.

## llama.cpp on the B70 (2026-09-29/30)

- **Mesa version decides Vulkan speed.** On Mesa 26.2 Vulkan decodes 1.58x faster than
  on Mesa 26.0.8 for the 27B, and beats SYCL at decode. SYCL still wins prompt
  processing. Mesa comes from the container image, not the host. Treat any Vulkan
  numbers from before Mesa 26.1 as stale.
- **`--split-mode row` is broken** on SYCL for every model tried (`pre-allocated tensor
  ... in a buffer (SYCL_Split) that cannot run the operation`).
- **`--split-mode tensor` faults the copy engine** under concurrent requests
  (`xe: Engine memory CAT error, class=bcs`).
- **vLLM is still ~1.5x the best llama.cpp figure** for serving this model.

Details: [llamacpp-bench/README.md](llamacpp-bench/README.md).

## GLM-5.3-Flash on llama.cpp, experts on the CPU (2026-12-21)

- Loads on the b13499 build (`glm5-next`). UD-IQ3_XXS is 120 GB: `--fit` fills both
  cards (31.0 + 31.0 GiB) and leaves ~55 GB of routed experts to the CPU.
- **Slow:** ~15 tok/s decode (Ryzen 9 9900X, two-channel DDR5), and prefill
  163-227 tok/s at 56k-26k tokens with `--ubatch-size 2048`, against 107-133 at the
  default 512: each micro-batch sends the CPU-held experts to the cards.
- **Keep the experts mapped.** `--load-mode none` prefilled ~30% faster but left
  ~1.5 GB of 91 GB available after a 56k-token prompt; mapped, ~55 GB stayed available.
- Canary 14, 12/12 complete tool calls, Claude Code fixed a planted bug in 95 s.
  Thinking is `reasoning_effort` low/high/max. Details: [glm-flash/README.md](glm-flash/README.md).

## Muse Glimmer 1.5 30B and Mistral 5 Nano on llama.cpp (2026-12-20)

- Both load on the same b13499 build as Qwen4 (`muse-glimmer`, `nemochonk`).
- **Glimmer fits card 1:** 19.9 GB at 131k context with its DFlash-2 drafter (16.9 GB
  without). The drafter roughly triples decode: 80-97 tok/s against ~33. Prefill
  ~850 tok/s at 26k and ~800 at 54k tokens. A "dflash requires ctx_other" line during
  `--fit` is normal. Details: [glimmer/README.md](glimmer/README.md).
- **Nano needs both cards:** 29.6 + 26.9 GB, all weights on the GPUs. Decode ~60 tok/s;
  prefill 798 tok/s at 27k but 525 at 56k. The first request after a load takes ~75 s.
  Details: [nano/README.md](nano/README.md).
- Both: canary 14 (correct), 12/12 complete tool calls. Thinking is `reasoning_effort`,
  not `enable_thinking`.

## Qwen4-35B-A3B on llama.cpp (2026-12-20)

- **Needs a newer llama.cpp than the rest of the stack.** `qwen4_moe` arrived in PR
  #33626 (b12969); the b11669 build gemma, gpt-oss, qwen-coder and devstral pin can't load
  it. `qwen4/` pins `full-intel-b13499` by digest. Intel image tags lag the release
  numbers: there was no `full-intel-b13510`, so page GHCR's tag list for the newest one.
- **SYCL disables one flash-attention path itself.** The log says layer 3's "Flash
  Attention over K/V rows ... CPU ... set to disabled". It runs fine and the measured
  speeds include it. Prompt reuse across slots is also disabled for this architecture.
- **The first request after a load is slow** (~73 s, then 27 s on a later load) while the
  per-layer embedding table is read; later requests run at full speed.
- **Fits one card with room to spare:** 22.6 GB at 131k context, Q4_K_M, q8_0 KV. Decode
  ~72 tok/s (thinking on or off), prefill 1,468 tok/s at 28k and 1,175 at 58k tokens,
  canary 14 (correct), 12/12 complete tool calls. Details: [qwen4/README.md](qwen4/README.md).
- llama.cpp #34341 (Vulkan SET_ROWS crash at layer 3 on a B580) doesn't apply to the SYCL
  build; untested on Vulkan here.

## Strata on the B70 (2026-10-20)

[Strata](https://github.com/Niko1221/Strata) v0.1.45, SYCL port, built in its
`strata-sycl-dev` Docker image with `AOT=bmg-g31`. Checkout and models are in
`~/strata-work`, outside this repo. Models: Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS and
unsloth UD-IQ4_XS, both cards, `--layer-split auto`, 128K context, int8 KV, MTP drafts.

| Both cards | IQ3_XXS, default env | IQ3_XXS, `NO_HOST=0`, `DEVICE_PLAN=0` | UD-IQ4_XS, default env | UD-IQ4_XS, `NO_HOST=0`, `DEVICE_PLAN=0` |
|---|---:|---:|---:|---:|
| Decode, code / prose (tok/s) | 85.7 / 67.3 | 85.2 / 67.1 | refused at load | 87.1 / 63.7 |
| Prefill at 4k / 17k / 63k (tok/s) | 1,447 / 2,118 / 2,341 | | | 1,135 / 1,740 / 1,980 |
| `repro.py`, ~55k-token prompts | 0/5 corrupted | 0/5 corrupted | | 0/5 corrupted |
| xe kernel faults | 0 | 0 | | 0 |
| Canary `range(4)` / `range(5)`, 3 tries each | wrong 3/3 / right 3/3 | same | | same |

- **Prefill is the reason to use it:** IQ3_XXS prefills 2,341 tok/s at 63k tokens
  (`prefill.py`); gpt-oss-120b manages 318 at 60k. Decode is level with gpt-oss (~88)
  and with Qwen3.8-27B TP=2 (109 / 83).
- **UD-IQ4_XS gains nothing over IQ3_XXS:** same decode, ~15–20% slower prefill, and the
  same canary failure.
- **UD-IQ4_XS only starts with `STRATA_VERIFY_NO_HOST=0`.** With setup's env it is
  refused at load: "1496 experts of the later layer-split stages are neither in VRAM nor
  mirrored". Auto-split puts layers 0–22 on card 0 and 23–47 on card 1; 91% of experts
  are resident, 666 are read from pinned RAM over PCIe and 1,496 run on the CPU (0.2% of
  the routed mass). Setup's automatic `NO_HOST=0` for splits (#1980, below) didn't fire
  for this model; not traced.
- **The r/IntelArcPro env tweak doesn't apply when everything fits in VRAM.**
  `STRATA_VERIFY_NO_HOST=0` and `STRATA_VERIFY_DEVICE_PLAN=0` reportedly give 1.5–2.9x
  decode on a single card whose experts spill to RAM. Here they change nothing:
  auto-split put all 24,576 experts in VRAM, layers 0–25 on card 0 (13,312) and 26–47 on
  card 1 (11,264). Check placement in `strata-<model>.log`, not the server's stdout.
- **It fails the INT4 canary** the same way production Qwen does: `sum(i * i for i in
  range(4))` comes back as 30, at 3-bit and 4-bit alike.
- **`./setup.sh --backend sycl` starts the server at the end** and takes the cards.
  Pass `--no-start` to only download and pack. It also fetches a ~5 GB MTP layer from
  the BF16 checkpoint, with no rate limit.
- **On a split, setup sets `STRATA_VERIFY_NO_HOST=0` by itself** when the experts likely
  won't fit (more than 80% of total VRAM; #1980). Otherwise a later stage is refused at
  start. So for bigger quants the "default" already includes half of the tweak.
- Both links probe at 28.7 GB/s host→device, so Gen5 x8 is doing its job.

[Results](strata/logs/2026-10-20-flash-next/), measured with
[`strata/strata-bench.sh`](strata/strata-bench.sh).

### Strata breaks forced tool calls (fixed locally 2026-10-20)
- **Symptom:** in the agentic harness, tool calls named ` read_file`, `=read_file` or
  `paths` (a parameter of `read_file`), five times in a row, so the planner and test
  writer fell back to another model.
- **Cause:** with `tool_choice: "required"`, which pydantic-ai sends whenever a reply
  must be a tool call, Strata writes the reply's opening `<tool_call>\n<function=`
  itself. Qwen's tokenizer merges the `=` into the name (`function` `=read` `_file`),
  so a prompt ending on a lone `=` is a split the model never saw. Names that tokenize as
  `=` `final` (`final_result`) were unaffected. Separately, the streaming path doesn't
  strip the name, so a streaming client also gets the stray space. Both are still in
  upstream v0.2.1.3.
- **Fix:** force only `<tool_call>\n` and let the model write `<function=NAME>`, and strip
  the streamed name ([patch](strata/logs/2026-10-20-flash-next/harness-trial/toolcall-boundary-fix.patch),
  Strata's 405 tests pass). Not sent upstream.
- **Harness trial with the fix:** one coding task with every stage on Flash-Next (the
  gateway's Qwen and Gemma routes pointed at Strata). IQ3_XXS: no fallbacks, review
  approved, 28/28 tests, 24 min. UD-IQ4_XS: no fallbacks, every tool call clean. Both
  quants also passed a 16-request live check with the harness's tools and parallel calls
  ([`livecheck.py`](strata/logs/2026-10-20-flash-next/harness-trial/livecheck.py)).
  On the `flash` layout IQ3_XXS then took two more tasks: one approved in 24 min (INT4
  Qwen: 21), one rejected after three implement attempts (INT4's first try failed too).
  No tool-call problems. Its test writer is the weak stage, 56–62 turns to INT4's 8–17,
  so it stays a candidate rather than replacing Qwen3.8-27B. The full comparison is in
  the harness, not here.
