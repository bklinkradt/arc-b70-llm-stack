#!/usr/bin/env bash
# Flint speed and quality on the B70s: Q8_0 on both cards (production) against 4-bit
# GGUFs on one card, q8_0 vs f16 KV cache, SYCL vs Vulkan, and n-gram speculative
# decoding. Takes both cards: llama-swap and every model container must be stopped first
# (`flint-bench.sh stop`); `flint-bench.sh restore` gives them back. Results go to
# logs/2026-10-23-flint/.
#
#   flint-bench.sh stop | longctx | bench | vulkan | quality | spec | restore
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/logs/2026-10-23-flint
MODELS=${MODELS_DIR:-$HOME/models}
SYCL=ghcr.io/ggml-org/llama.cpp:full-intel@sha256:7bebe3c3eddac49b8f86684cf9ed9caf4e12bd5a9391e15f61ee3f7d306a8041
VULKAN=llamacpp-vulkan-mesa26:c7fc50941
# The same commit's CPU build, as the numerics reference (the SYCL image won't start without a GPU).
CPU=ghcr.io/ggml-org/llama.cpp:full-b11804@sha256:1bc53f701fb0c394ce9200d1370e1f8d187f28705be7f93d4a88c18dd8e126e5
Q8=flint-GGUF/flint-Q8_0.gguf
Q4K=flint-GGUF/flint-UD-Q4_K_XL.gguf
Q41=flint-int4-gguf/flint-int4-q4_1.gguf
CARD1=0000:08:00.0
mkdir -p "$OUT"

# SYCL on the cards in $1 (Level Zero indices, as in ZE_AFFINITY_MASK).
sycl() {
  local mask=$1; shift
  docker run --rm --device /dev/dri --group-add "${VIDEO_GID:-39}" --group-add "${RENDER_GID:-105}" \
    -e ZE_AFFINITY_MASK="$mask" -e ONEAPI_DEVICE_SELECTOR='level_zero:*' \
    -v "$MODELS":/models:ro -v "$OUT":/out "$@"
}

# Vulkan on card 1 only: Vulkan ignores ZE_AFFINITY_MASK, so pass just that card's nodes.
vulkan() {
  docker run --rm \
    --device "$(readlink -f /dev/dri/by-path/pci-$CARD1-card)":/dev/dri/card2 \
    --device "$(readlink -f /dev/dri/by-path/pci-$CARD1-render)":/dev/dri/renderD129 \
    --group-add "${VIDEO_GID:-39}" --group-add "${RENDER_GID:-105}" \
    -v "$MODELS":/models:ro -v "$OUT":/out "$@"
}

# pp2048 and tg128 at an empty context and after 45000 tokens (about a harness prompt).
BENCH_ARGS=(-p 2048 -n 128 -d 0,45000 -fa 1 -ngl 999 -r 2 -o md)

stop() {
  docker stop llama-swap qwen-vllm qwen-vllm-2 qwen-vllm-tp2 qwen-image gemma gpt-oss \
    qwen-coder devstral flash-next flint >/dev/null 2>&1 || true
  docker ps --format '{{.Names}}' | grep -E '^(flint|qwen-vllm.*|gemma|gpt-oss|qwen-coder|devstral|flash-next|qwen-image)$' \
    && { echo "model containers still running" >&2; exit 1; } || echo "cards free"
}

restore() {
  # llama-swap's entrypoint reconciles the saved layout when it starts.
  docker start llama-swap
}

bench() {
  {
    echo "## Q8_0, both cards (layer split)"
    for kv in q8_0 f16; do
      sycl 0,1 --entrypoint /app/llama-bench $SYCL -m /models/$Q8 -sm layer -ctk $kv -ctv $kv "${BENCH_ARGS[@]}"
    done
    echo "## UD-Q4_K_XL, card 1"
    for kv in q8_0 f16; do
      sycl 1 --entrypoint /app/llama-bench $SYCL -m /models/$Q4K -ctk $kv -ctv $kv "${BENCH_ARGS[@]}"
    done
    echo "## Recursive q4_1, card 1"
    sycl 1 --entrypoint /app/llama-bench $SYCL -m /models/$Q41 -ctk f16 -ctv f16 "${BENCH_ARGS[@]}"
    echo "## UD-Q4_K_XL, both cards (layer split)"
    sycl 0,1 --entrypoint /app/llama-bench $SYCL -m /models/$Q4K -sm layer -ctk f16 -ctv f16 "${BENCH_ARGS[@]}"
  } 2>&1 | tee "$OUT/bench-sycl.md"
}

vulkan_bench() {
  {
    echo "## UD-Q4_K_XL, card 1, Vulkan (Mesa 26.2)"
    vulkan --entrypoint /app/llama-bench $VULKAN -m /models/$Q4K -ctk f16 -ctv f16 "${BENCH_ARGS[@]}"
  } 2>&1 | tee "$OUT/bench-vulkan.md"
}

# KL divergence of each 4-bit GGUF against Q8_0 on this repo's own text and code.
quality() {
  corpus
  local args=(-f /out/corpus.txt -c 2048 --chunks 60 -fa on -ngl 999)
  sycl 0,1 --entrypoint /app/llama-perplexity $SYCL -m /models/$Q8 "${args[@]}" \
    --kl-divergence-base /out/q8.kld 2>&1 | tail -5 | tee "$OUT/quality.txt"
  for m in $Q4K $Q41; do
    echo "## $m" | tee -a "$OUT/quality.txt"
    sycl 1 --entrypoint /app/llama-perplexity $SYCL -m /models/$m "${args[@]}" \
      --kl-divergence-base /out/q8.kld --kl-divergence 2>&1 |
      grep -E "Mean PPL|Mean    KLD|Maximum KLD|99.0%   KLD|Same top p" | tee -a "$OUT/quality.txt"
  done
  # Q8_0's logits for the comparison come to ~18 GB; the corpus is rebuilt on demand.
  rm -f "$OUT/q8.kld" "$OUT/corpus.txt"
}

# N-gram speculative decoding on a code edit: the model rewrites a file with one change,
# so most of the output repeats the prompt. Needs a server, so this runs one per setting.
spec() {
  local model=${SPEC_MODEL:-$Q4K} mask=${SPEC_MASK:-1}
  for st in none ngram-mod ngram-simple; do
    sycl "$mask" -d --name flint-spec -p 127.0.0.1:8099:8000 --entrypoint /app/llama-server $SYCL \
      -m /models/$model --host 0.0.0.0 --port 8000 -ngl 999 -c 65536 -fa on --jinja \
      --spec-type $st >/dev/null
    until curl -sf localhost:8099/health >/dev/null; do sleep 2; done
    echo "## spec-type $st ($model, cards $mask)" | tee -a "$OUT/spec.txt"
    python3 -I "$HERE/flint-spec-probe.py" http://localhost:8099/v1 "$HERE/../gateway/llama-swap/gpu-layout.sh" \
      | tee -a "$OUT/spec.txt"
    docker rm -f flint-spec >/dev/null
  done
}

corpus() {
  [ -s "$OUT/corpus.txt" ] && return
  find "$HERE/.." -path '*/logs' -prune -o -path '*/.git' -prune -o -type f \
    \( -name '*.md' -o -name '*.py' -o -name '*.sh' -o -name '*.yml' -o -name '*.yaml' \) -print0 |
    sort -z | xargs -0 cat > "$OUT/corpus.txt"
  # The repo is only ~300 KB; Python's standard library tops it up past 120k tokens.
  find /usr/lib64/python3*/ -maxdepth 1 -name '*.py' -print0 | sort -z | xargs -0 cat >> "$OUT/corpus.txt"
  truncate -s 1500000 "$OUT/corpus.txt"
}

# Is the long-context failure Flint or the backend? The same needle test on the
# production setup (Q8_0, SYCL, both cards) and on UD-Q4_K_XL on card 1 with SYCL and
# with Vulkan; then perplexity on a 65536-token window against 4096-token windows of the
# same text, which should not get worse with more context if attention is computed right.
longctx() {
  corpus
  local srv=(-m /models/MODEL --host 0.0.0.0 --port 8000 -ngl 999 -fa on --jinja
             -ctk q8_0 -ctv q8_0 -c 131072 --parallel 1)
  local sizes=${LONGCTX_SIZES:-30000,60000,90000,120000}
  run() {  # name, runner, mask-or-empty, image, model
    local name=$1 runner=$2 mask=$3 image=$4 model=$5 args=("${srv[@]}")
    args[1]=/models/$model
    if [ "$runner" = sycl ]; then
      sycl "$mask" -d --name flint-longctx -p 127.0.0.1:8099:8000 --entrypoint /app/llama-server $image "${args[@]}" >/dev/null
    else
      vulkan -d --name flint-longctx -p 127.0.0.1:8099:8000 --entrypoint /app/llama-server $image "${args[@]}" >/dev/null
    fi
    for _ in $(seq 1 300); do curl -sf localhost:8099/health >/dev/null && break; sleep 2; done
    echo "## $name" | tee -a "$OUT/longctx.txt"
    python3 -I "$HERE/flint-longctx.py" http://localhost:8099/v1 "$OUT/corpus.txt" \
      "$sizes" 2 | tee -a "$OUT/longctx.txt"
    docker logs flint-longctx > "$OUT/longctx-$name.log" 2>&1
    docker rm -f flint-longctx >/dev/null
  }
  # LONGCTX_RUNS picks a subset, e.g. "q8-sycl-2cards q4k-vulkan-card1 ppl".
  local runs=${LONGCTX_RUNS:-q8-sycl-2cards q4k-sycl-card1 q4k-vulkan-card1 ppl}
  [[ " $runs " == *" q8-sycl-2cards "* ]] && run q8-sycl-2cards sycl 0,1 $SYCL $Q8 || true
  [[ " $runs " == *" q4k-sycl-card1 "* ]] && run q4k-sycl-card1 sycl 1 $SYCL $Q4K || true
  [[ " $runs " == *" q4k-vulkan-card1 "* ]] && run q4k-vulkan-card1 vulkan "" $VULKAN $Q4K || true
  [[ " $runs " == *" ppl "* ]] || return 0

  echo "## perplexity, UD-Q4_K_XL card 1: 16 x 4096 vs 1 x 65536 of the same text" | tee -a "$OUT/longctx.txt"
  for c in 4096 65536; do
    local chunks=$(( 65536 / c ))
    echo "SYCL   c=$c: $(sycl 1 --entrypoint /app/llama-perplexity $SYCL -m /models/$Q4K -f /out/corpus.txt \
      -c $c -b 2048 --chunks $chunks -fa on -ngl 999 -ctk q8_0 -ctv q8_0 2>&1 | grep -E 'Final estimate')" | tee -a "$OUT/longctx.txt"
  done
}

# SYCL against llama.cpp's CPU backend on the same Q8_0 file: with identical weights the
# two should agree almost exactly, so a large KL divergence means SYCL computes Flint
# wrongly (the PR's activation scaling for F16 was only checked on CPU, CUDA and Metal).
# numerics-cpu needs no GPU and can run while flint serves; numerics-sycl needs both cards.
KLD_DIR=${KLD_DIR:-$OUT}
NUM_ARGS=(-f /out/corpus.txt -c 2048 --chunks 16 -fa on)
numerics_cpu() {
  corpus
  docker run --rm -v "$MODELS":/models:ro -v "$OUT":/out -v "$KLD_DIR":/kld --entrypoint /app/llama-perplexity $CPU \
    -m /models/$Q8 "${NUM_ARGS[@]}" -t "$(nproc)" --kl-divergence-base /kld/cpu-q8.kld 2>&1 | tee "$OUT/numerics-cpu.log" |
    grep -E "Final estimate" | sed 's/^/CPU  Q8_0: /' | tee "$OUT/numerics.txt"
}
# NUM_VARIANT names a run; NUM_ENV (e.g. "-e GGML_SYCL_DISABLE_OPT=1") and NUM_EXTRA (e.g.
# "-fa off", which overrides NUM_ARGS) change it. KEEP_KLD=1 keeps the CPU logits for the next variant.
numerics_sycl() {
  local name=${NUM_VARIANT:-default}
  # shellcheck disable=SC2086
  sycl 0,1 -v "$KLD_DIR":/kld ${NUM_ENV:-} --entrypoint /app/llama-perplexity $SYCL -m /models/$Q8 \
    "${NUM_ARGS[@]}" -ngl 999 ${NUM_EXTRA:-} \
    --kl-divergence-base /kld/cpu-q8.kld --kl-divergence 2>&1 | tee "$OUT/numerics-sycl-$name.log" |
    grep -E "Mean PPL\(Q\)/|Mean    KLD|Maximum KLD|99.0%   KLD|Median  KLD|Same top p" |
    sed "s/^/SYCL ($name) vs CPU: /" | tee -a "$OUT/numerics.txt"
  [ -n "${KEEP_KLD:-}" ] || rm -f "$KLD_DIR/cpu-q8.kld"
}

case ${1:-} in
  numerics-cpu) numerics_cpu ;;
  numerics-sycl) numerics_sycl ;;
  stop) stop ;;
  longctx) longctx ;;
  bench) bench ;;
  vulkan) vulkan_bench ;;
  quality) quality ;;
  spec) spec ;;
  restore) restore ;;
  *) sed -n 2,9p "$0"; exit 1 ;;
esac
