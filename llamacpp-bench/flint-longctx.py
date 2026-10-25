"""Long-context check for flint-bench.sh longctx: hides a fact at the middle of ~N tokens
of this repo's text, asks for it, and checks the answer is right and the reply ends
(finish_reason stop, few tokens), since the failures seen were runaway answers past ~75k."""
import json, pathlib, sys, time, urllib.request

base, corpus = sys.argv[1], pathlib.Path(sys.argv[2]).read_text(errors="replace")
sizes = [int(s) for s in sys.argv[3].split(",")]  # target prompt sizes, in tokens
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 2

NEEDLE = "\n\nNote for operators: the maintenance passphrase for the staging cluster is ORCHID-7314.\n\n"
QUESTION = ("What is the maintenance passphrase for the staging cluster, as given in the text "
            "above? Reply with only the passphrase.")
CHARS_PER_TOKEN = 3.2  # measured roughly on this corpus; prompt_tokens below is the real count

for size in sizes:
    text = corpus[: int(size * CHARS_PER_TOKEN)]
    mid = len(text) // 2
    text = text[:mid] + NEEDLE + text[mid:]
    for rep in range(reps):
        body = {"model": "flint", "max_tokens": 4096, "thinking_budget_tokens": 1024,
                "messages": [{"role": "user", "content": text + "\n\n" + QUESTION}]}
        req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t = time.time()
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                resp = json.load(r)
        except Exception as e:  # noqa: BLE001 - report and carry on
            print(f"{size:>7} rep {rep+1}: ERROR {e}")
            continue
        ch = resp["choices"][0]
        content = (ch["message"].get("content") or "").strip()
        u, tm = resp.get("usage", {}), resp.get("timings", {})
        print(f"{u.get('prompt_tokens', '?'):>7} tok rep {rep+1}: {time.time()-t:6.1f}s "
              f"finish={ch['finish_reason']} completion={u.get('completion_tokens')} "
              f"correct={'ORCHID-7314' in content} "
              f"prefill={tm.get('prompt_per_second', 0):.0f} decode={tm.get('predicted_per_second', 0):.1f} "
              f"answer={content[:60]!r}", flush=True)
