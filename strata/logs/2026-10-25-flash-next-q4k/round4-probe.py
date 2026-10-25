"""Replay repro.py's conversation (temperature 0 for rounds 1-3), then sample round 4 N times at T=0.7; count early stops."""
import json, os, sys, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../qwen-vllm"))
import repro as R
URL = os.environ["BENCH_URL"] + "/v1/chat/completions"; MODEL = os.environ["BENCH_MODEL"]; N = int(sys.argv[1])
def chat(messages, temp):
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": 700, "temperature": temp,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    with urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=600) as r:
        d = json.load(r)
    return d["choices"][0]["message"]["content"] or "", d["usage"]["completion_tokens"], d["choices"][0].get("finish_reason")
msgs = [{"role": "system", "content": R.SYSTEM}]
for i in range(3):
    msgs.append({"role": "user", "content": R.ASKS[i]}); t, n, f = chat(msgs, 0.0); msgs.append({"role": "assistant", "content": t})
msgs.append({"role": "user", "content": R.ASKS[3]})
bad = 0
for k in range(N):
    t, n, f = chat(msgs, 0.7); c = R.corrupt(t); bad += c
    print(f"sample {k+1}: {n:3d} tok finish={f} {'EARLY/CORRUPT' if c else 'ok'}" + (f"  tail={t[-80:]!r}" if c else ""), flush=True)
print(f"round-4 early stops: {bad}/{N}")
