# Qwen3-Coder-Next (llama.cpp SYCL, both cards)

Qwen3-Coder-Next (80B MoE, 3B active; hybrid Gated DeltaNet + attention, architecture
`qwen3next`) on llama.cpp across both B70s. Only the `coder` GPU layout runs it:

```bash
make mode M=coder        # Qwen3-Coder-Next on both cards; Qwen3.8-27B stops
make mode M=review       # or split / tp2 / big to go back
```

- API: `http://localhost:8005/v1` (OpenAI) and `/v1/messages` (Anthropic), model
  `Qwen3-Coder-Next`. Through the gateway, the same model name with an API key.
- Weights: `hf download unsloth/Qwen3-Coder-Next-GGUF Qwen3-Coder-Next-UD-Q4_K_XL.gguf
  --local-dir ~/models/Qwen3-Coder-Next-GGUF` (46.2 GB). `QWEN_CODER_MODEL` (a path under
  `MODELS_DIR`) swaps in another GGUF; `make up` recreates the container with it.
- An image request takes card 1, so qwen-coder stops and `qwen-vllm` serves chat on card 0
  until the image model unloads (10 idle minutes); then qwen-coder loads again.
  Requests for `Qwen3-Coder-Next` fail in between. Same as `big`.

## Settings

Copied from gpt-oss (`../gpt-oss/README.md`): llama.cpp b11669, `--split-mode layer`,
`--fit on` to place the weights, flash attention, q8_0 KV cache, 4 slots sharing one KV
pool (`--kv-unified`), `--jinja`.

- **131072 context, not measured yet.** The model's native context is 256k; the harness
  needs prompt plus up to 32k output, with prompts almost always under 90k. Only a quarter
  of the layers are full attention (the rest are Gated DeltaNet, with a small fixed state),
  so the KV cache should be small, but nobody has loaded this on the B70s yet. If it runs
  out of memory at warm-up, lower `--ctx-size`; if `--fit` moves weights to system RAM
  (a large `CPU_Mapped model buffer` in the log), that is the same warning.
- **Sampling is not set on the server.** Qwen recommends temperature 0.7, top_p 0.8,
  top_k 20 and repetition_penalty 1.05 for Qwen3-Coder; send them per request (the
  gateway passes them through), as gpt-oss's setup sets no defaults either.
- **Whether b11669 runs `qwen3next` on SYCL is unverified.** llama.cpp added the
  architecture in late 2025, before b11669, but the Gated DeltaNet kernels on the SYCL
  backend have not been tried here. Check decode speed and output quality on first load.
