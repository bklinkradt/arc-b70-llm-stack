#!/usr/bin/env bash
# repro-variant.sh <name> <json-patch-python-expr...>: copy the fit config, apply edits, start, run repro (cache), stop.
set -uo pipefail
name=$1; edit=$2
st=$HOME/strata-work/Strata; out=~/code/local-serve/strata/logs/2026-10-24-flash-next-iq4/repro-$name
mkdir -p $out
python3 - "$st/strata-ud-iq4_xs-fit.json.orig" "$st/strata-ud-iq4_xs-fit.json" "$edit" <<'PY'
import json,sys
c=json.load(open(sys.argv[1])); a=c['args']; e=c['env']
exec(sys.argv[3])
json.dump(c,open(sys.argv[2],'w'),indent=1)
print("layer_split",c.get('layer_split'),"env",e,"args",' '.join(a[-8:]))
PY
cp $st/strata-ud-iq4_xs-fit.json $out/config.json
log=$st/strata-unsloth-ud-iq4_xs-fit.log; : > $log
setsid $st/run-ud-iq4_xs-fit.sh > $out/server.log 2>&1 & pg=$!
trap 'docker rm -f strata-sycl-serve >/dev/null 2>&1; kill -- -$pg 2>/dev/null; wait $pg 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -sf localhost:8091/health | grep -q '"loaded": *true' && break; kill -0 $pg 2>/dev/null || { echo "server died"; grep -E 'REFUSED' $log; exit 1; }; sleep 5; done
grep -E 'experts resident|missing from VRAM|not in VRAM|VRAM free with' $log | grep -v KV
m=$(curl -s localhost:8091/v1/models | python3 -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])")
BENCH_URL=http://127.0.0.1:8091 BENCH_MODEL=$m python3 ~/code/local-serve/qwen-vllm/repro.py 5 ${MODE:-cache} > $out/repro.txt 2>&1
grep -E '^round|corrupted' $out/repro.txt
grep -E 'prompt [0-9]{5} tokens' $log | sed 's/.*= //' > $out/engine-prompts.txt
cp $log $out/engine.log
