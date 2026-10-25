#!/usr/bin/env bash
# One Strata benchmark pass: strata-bench.sh <tag> <default|override|nohost1>
#   tag       the config setup wrote, strata-<tag>.json (e.g. iq3_xxs)
#   default   the env setup wrote
#   override  plus the r/IntelArcPro thread's STRATA_VERIFY_NO_HOST=0 and STRATA_VERIFY_DEVICE_PLAN=0
#   nohost1   STRATA_VERIFY_NO_HOST=1, for a config where setup turned it off
# STRATA_DIR is the Strata checkout (default ~/strata-work/Strata); results go to OUT_DIR/<tag>-<variant>
# (default ./logs/results). Expects the cards to be free already (llama-swap and the model containers stopped).
set -uo pipefail
tag=$1 variant=$2
here=$(cd "$(dirname "$0")" && pwd)
strata=${STRATA_DIR:-$HOME/strata-work/Strata}
qv=$here/../qwen-vllm
out=${OUT_DIR:-$here/logs/results}/$tag-$variant
mkdir -p "$out"
cfg=$strata/strata-$tag.json
[ -f "$cfg.orig" ] || cp "$cfg" "$cfg.orig"
python3 - "$cfg.orig" "$cfg" "$variant" <<'EOF'
import json, sys
src, dst, variant = sys.argv[1:]
c = json.load(open(src))
if variant == "override":
    c.setdefault("env", {}).update({"STRATA_VERIFY_NO_HOST": "0", "STRATA_VERIFY_DEVICE_PLAN": "0"})
elif variant == "nohost1":                  # the wrapper's strict default, for a config where setup turned it off
    c.setdefault("env", {})["STRATA_VERIFY_NO_HOST"] = "1"
json.dump(c, open(dst, "w"), indent=1)
print("env:", json.dumps(c.get("env", {})))
EOF
cp "$cfg" "$out/config.json"
port=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('port', 8080))" "$cfg")
url=http://127.0.0.1:$port
since=$(date '+%Y-%m-%d %H:%M:%S')

echo "[$(date +%T)] start $tag $variant on :$port"
setsid "$strata/run-$tag.sh" > "$out/server.log" 2>&1 &
pgid=$!
stop() {
    docker rm -f strata-sycl-serve >/dev/null 2>&1
    kill -- -$pgid 2>/dev/null
    wait $pgid 2>/dev/null
}
trap stop EXIT
for i in $(seq 1 120); do
    curl -sf "$url/health" >/dev/null && break
    kill -0 $pgid 2>/dev/null || { echo "server exited during load; see $out/server.log"; exit 1; }
    sleep 5
done
curl -sf "$url/health" >/dev/null || { echo "server not up after 10 min"; exit 1; }
model=$(curl -s "$url/v1/models" | python3 -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])")
echo "[$(date +%T)] up as $model"

echo "== canary (expect 14 and 30), 3 each" | tee "$out/canary.txt"
for n in 4 5; do
    for r in 1 2 3; do
        curl -s "$url/v1/chat/completions" -H 'Content-Type: application/json' -d "$(python3 -c "
import json,sys; print(json.dumps({'model': sys.argv[1], 'temperature': 0, 'max_tokens': 16,
 'chat_template_kwargs': {'enable_thinking': False},
 'messages': [{'role': 'user', 'content': 'What does this Python expression evaluate to? Answer only the integer:\nsum(i * i for i in range($n))'}]}))" "$model")" \
        | python3 -c "import json,sys; print('range($n):', json.load(sys.stdin)['choices'][0]['message']['content'].strip())" | tee -a "$out/canary.txt"
    done
done

export BENCH_URL=$url BENCH_MODEL=$model
for kind in code prose; do
    echo "== bench $kind" ; python3 "$qv/bench.py" 3 $kind 1 0 2>&1 | tee "$out/bench-$kind.txt" | tail -4
done
echo "== repro (5 rounds, ~21k-token prompts)"
python3 "$qv/repro.py" 5 cache > "$out/repro.txt" 2>&1; echo "repro exit $?" | tee -a "$out/repro.txt"; tail -5 "$out/repro.txt"

journalctl -k --since "$since" --no-pager 2>/dev/null | grep -iE "xe .*(error|fault|reset|wedged)|gpu hang" > "$out/xe-faults.txt"
echo "xe kernel errors: $(wc -l < "$out/xe-faults.txt")"
echo "[$(date +%T)] done $tag $variant -> $out"
