# Qwen3.8-Flash-Next (Strata SYCL, both cards)

Qwen3.8-Flash-Next, GSQ-RCO IQ3_XXS quant, on [Strata](https://github.com/Niko1221/Strata)'s
SYCL engine across both B70s. Only the `flash` GPU layout runs it:

```bash
make mode M=flash        # Flash-Next on both cards; Qwen3.8-27B stops
make mode M=review       # or split / tp2 / big to go back
```

- API: `http://localhost:8007/v1` (OpenAI) and `/v1/messages` (Anthropic), model
  `Qwen3.8-Flash-Next`. Through the gateway, the same model name with an API key.
- An image request takes card 1, so flash-next stops and `qwen-vllm` serves chat on card 0
  until the image model unloads (10 idle minutes); then flash-next loads again.
  Requests for `Qwen3.8-Flash-Next` fail in between. Same as `big`.
- **One request at a time.** Strata queues concurrent requests (FIFO), and the queue
  time counts against the gateway's 1800 s timeout. It suits one agent, not a team.

## Why

Measured 2026-10-20 ([B70-NOTES.md](../B70-NOTES.md#strata-on-the-b70-2026-10-20)):
prefill 1,447 / 2,118 / 2,341 tok/s at 4k / 17k / 63k tokens (gpt-oss-120b: 318 at 60k);
decode 85.7 / 67.3 tok/s code / prose (Qwen3.8-27B TP=2: 109 / 83). In the agentic
harness it got two of three coding tasks approved (INT4 Qwen also failed the third on its
first try), and caught 14/15 known-bad tests in the spec check against INT4 Qwen's 19/25,
never thinking into the output cap. Its test writer is the weak stage: 56–62 turns to
INT4's 8–17. One run each, so it's a candidate, not a replacement for Qwen3.8-27B.

## Setup

Strata's checkout, engine build and models stay outside this repo, in `STRATA_DIR`
(default `~/strata-work`), mounted at `/work`:

1. `git clone https://github.com/Niko1221/Strata ~/strata-work/Strata`, check out v0.1.45
   and apply [the tool-call fix](../strata/logs/2026-10-20-flash-next/harness-trial/toolcall-boundary-fix.patch)
   (here: local branch `local-serve`, commit ba7527d7). Without it, requests with
   `tool_choice: "required"` (pydantic-ai, so the harness) get broken tool names.
2. `./setup.sh --backend sycl --model IQ3_XXS --gpus 0,1 --data-dir ~/strata-work/Strata-data --no-start`:
   builds the `strata-sycl-dev` image and the engine (`build-sycl-aot/strata`, `AOT=bmg-g31`),
   downloads the model (~76 GB) and the ~5 GB MTP layer, and packs it.
3. `make build && make up` builds `local-serve/flash-next` on top of `strata-sycl-dev`
   (Strata's Python packages, [requirements.txt](requirements.txt)) and creates the
   container.

## Settings

[strata-iq3_xxs.json](strata-iq3_xxs.json) is the config setup wrote, with container
paths, the host and port, and two names the server answers to: `allowed_hosts` (Strata
refuses unknown Host headers; the gateway calls it `flash-next`) and `aliases`.

- `--layer-split auto`: layers 0–25 on card 0, 26–47 on card 1, all 24,576 experts in
  VRAM. 128K context, int8 KV (32K resident), MTP with 4 drafts.
- `env` carries the switches upstream's `sycl/serve/strata-sycl.sh` would set
  (`STRATA_VERIFY_DEVICE_PLAN=1`, `STRATA_VERIFY_NO_HOST=1`, `STRATA_STAGER_THREADS=12`),
  because here the server starts the engine itself instead of through `docker run`. To
  turn one off, remove it or set it to `"0"` (the engine treats both as off).
- The r/IntelArcPro tweak (`NO_HOST=0`, `DEVICE_PLAN=0`) changes nothing for IQ3_XXS, since
  nothing spills to RAM.

## Other quants

`FLASH_CONFIG` picks the config; `make up` recreates the container with it, and a plain
`make up` goes back to IQ3_XXS:

```bash
FLASH_CONFIG=strata-ud-q4_k_xl.json make up && make mode M=flash
```

- [strata-ud-iq4_xs.json](strata-ud-iq4_xs.json): Unsloth UD-IQ4_XS, fitted so every expert
  is on the GPU (`layer_split: 25`, `STRATA_STAGE_TRIM=1`, 512 MiB reserve).
- [strata-ud-q4_k_xl.json](strata-ud-q4_k_xl.json): Unsloth UD-Q4_K_XL, 77% of the experts
  in VRAM and 16 GiB page-locked in RAM, where the CPU computes them.

Neither replaces IQ3_XXS
([2026-10-25](../strata/logs/2026-10-25-flash-next-q4k/README.md)). UD-Q4_K_XL lost to it in
the harness, and only on passes where it reasoned briefly, which happened only with CPU
experts. UD-IQ4_XS matched it in the spec check, but prefills ~15% slower and ended more
replies early on 2026-10-24. Both are setup's packs in `STRATA_DIR` (`--family unsloth`).
- Logs: the server's go to `docker logs flash-next`, the engine's (expert placement,
  load) to `$STRATA_DIR/Strata/strata-flash-next.log`.
