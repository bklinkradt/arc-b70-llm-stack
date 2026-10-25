# Flash-Next UD-Q4_K_XL with experts in RAM (2026-10-25)

Strata v0.1.45 (local branch `local-serve`, ba7527d7), both B70s, unsloth UD-Q4_K_XL
(111.3 GB, revision `38bb39e`, packed by `setup.sh --family unsloth --model UD-Q4_K_XL
--resident-budget-gib 24 --no-start`). Follows
[2026-10-24's UD-IQ4_XS fit](../2026-10-24-flash-next-iq4/README.md).

## Placement ([`strata-ud-q4_k_xl-trial.json`](strata-ud-q4_k_xl-trial.json), [`engine-load.log`](engine-load.log))

`layer_split: 25`, `STRATA_STAGE_TRIM=1`, 512 MiB VRAM reserve, `--resident-budget-gib 24`,
`STRATA_VERIFY_NO_HOST=0` and `DEVICE_PLAN=0` (the CPU computes the experts outside VRAM), no
`--stream-experts` (which needs every expert in VRAM; setup had added it from an earlier config).

- 19,031 of 24,576 experts in VRAM (77%); the other 5,545 (16.2 GiB) page-locked in RAM. No
  file reads. Loaded in 30 s from a warm page cache.
- On the xe driver the GPU can't read pageable host memory, so `--pcie-frac` defaults to 0 and
  the CPU computes every miss.
- Decode hit the VRAM cache for 97.5-98.9% of routed experts.

## Results (`strata-bench.sh`, [`ud-q4_k_xl-trial-default/`](ud-q4_k_xl-trial-default/))

| | IQ3_XXS (production) | UD-IQ4_XS fit (10-24) | UD-Q4_K_XL |
|---|---:|---:|---:|
| Decode code / prose (tok/s) | 85.7 / 67.3 | 90.3 / 69.9 | 88.2 / 68.6 |
| Prefill, ~55k-token prompt (tok/s) | ~2,300 | 1,921 | 1,658 |
| Canary `range(4)` / `range(5)` | wrong / right | wrong / right | wrong / right |
| Repro, temperature 0 | 0/5 | 1-3/5 | 1/5 (round 4) |
| Strata's yardstick vs Q8_0 (QUANTS.md): same top token, KL | 84.5%, 0.202 | 88.9%, 0.101 | 93.1%, 0.056 |

Strata's docs put UD-Q4_K_XL's KL at 0.086 with experts in RAM and its default
`STRATA_ROUTE_TAIL_SKIP=7`; `=0` restores 0.056 for 4-10% of decode. That doesn't apply here:
the SYCL port's own `generate.cpp` and `expert_source.cpp` (`sycl/src/`) have no tail skip, so
nothing is skipped. Not measured here: the yardstick doesn't run on SYCL (10-24's README).

## The round-4 early stop is not the quant ([`round4-probe.py`](round4-probe.py))

`repro.py`'s conversation replayed at temperature 0 through round 3, then round 4 ("refactor it
into a small class with a configurable base_url and timeout", thinking off) sampled 8 times at
temperature 0.7:

| | Replies ending under 400 characters |
|---|---:|
| UD-Q4_K_XL | 7/8 |
| IQ3_XXS | 4/8 |

Every short reply ends with `stop` 58-71 tokens in, mostly right after
`def __init__(self, base_url: str, api_key: str, timeout: int = 300)`. IQ3_XXS's clean 0/5 at
temperature 0 was one lucky draw. Whether it's the model with thinking off or Strata is untested
(no other engine runs Flash-Next here).

## After the trial

qwen-vllm's first start on card 0 after these runs hit an xe fault at 07:13 (`Engine memory CAT
error`, class bcs, engine reset, devcoredump) and hung loading weights; `docker restart
qwen-vllm` fixed it, with no faults since.

## Harness comparison (same day, after the trial)

The agentic harness ran both quants in the `flash` layout (`FLASH_CONFIG=strata-ud-q4_k_xl.json`
for UD-Q4_K_XL), one request at a time:

| | IQ3_XXS | UD-Q4_K_XL |
|---|---:|---:|
| Spec check: known-bad tests caught, 3 passes over two tasks' stored checks, thinking on | 14/15 | 9/15 |
| Spec check: minutes per pass | 3.3-6.2 | 2.1-4.2 |
| Test writer: valid tests (fail before the change, pass after), two tasks x 2 repeats | 46/57 | 16/41 |
| Test writer: wrong tests | 3 | 22 |
| Test writer: seconds per run | 315-585 | 255-411 |

- In the spec check's larger task (57 tests, 3 known bad), UD-Q4_K_XL found all three in the
  first pass, then flagged nothing in the next two: ~3k output tokens of reasoning against
  10-15k for IQ3_XXS.
- In the test writer, one UD-Q4_K_XL run's 13 tests all failed on the merged change from one
  type error, and one run hit the 60-tool-call cap with two helper functions called but never
  defined. On the larger task its other run was as good as IQ3_XXS (16/17 valid, every
  criterion proven).
- No reply was cut short or retried in either arm, so the early stop above didn't show up.
- Two repeats per quant, and IQ3_XXS's own runs of these tasks have varied widely before. The
  spec-check gap is the clearest signal.

## Follow-up: the CPU expert path, not 4-bit (same evening)

Two more spec-check replays (same two tasks, thinking on, 3 passes):
UD-IQ4_XS with every expert on the GPU ([`flash-next/strata-ud-iq4_xs.json`](../../../flash-next/strata-ud-iq4_xs.json),
10-24's fit: 104 read over PCIe, none on the CPU), and UD-Q4_K_XL again, unchanged.

| | Experts on the CPU | Caught | Short passes on the larger task |
|---|---:|---:|---:|
| IQ3_XXS | 0 | 14/15 | 0/3 |
| UD-IQ4_XS, fitted | 0 | 14/15 | 0/3 |
| UD-Q4_K_XL, morning | 5,545 | 9/15 | 2/3 |
| UD-Q4_K_XL, repeat | 5,545 | 12/15 | 1/3 |

Every UD-Q4_K_XL miss is a short pass: ~3k output tokens, every test called consistent, none
flagged. Its long passes (10-16k tokens) caught all three, as the others did (13-17k). So
the short-reasoning mode shows up in 3 of 6 passes with experts on the CPU, and in 0 of 6 with
every expert on the GPU, including an Unsloth 4-bit quant. The suspect is the SYCL port's CPU
expert path (perplexity ~150 in 10-24's yardstick), not 4-bit. It isn't separated from the
K-quant type yet: UD-Q4_K_XL is the only K-quant and the only one with CPU experts. A small
sample (one-sided Fisher p≈0.09): a strong lead, not proof.

## Verdict

UD-Q4_K_XL runs as fast as IQ3_XXS at decode and is much closer to Q8_0 by Strata's
measurement, for ~28% slower long prefill and 16 GiB of pinned RAM, but in the harness it did
worse at both checking and writing tests, likely from its CPU-computed experts (above). The
`flash` layout stays on IQ3_XXS; on this port, don't run a quant that leaves experts to the CPU.
`flash-next/strata-ud-q4_k_xl.json` stays as the switch for a rerun.
