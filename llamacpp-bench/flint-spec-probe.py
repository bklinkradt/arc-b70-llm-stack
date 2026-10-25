"""Code-edit decode speed for flint-bench.sh spec: asks the model to return a file with
one small change, three times, and prints decode tok/s and draft acceptance."""
import json, pathlib, sys, urllib.request

base, path = sys.argv[1], pathlib.Path(sys.argv[2])
source = path.read_text()[:12000]
prompt = (f"Here is {path.name}:\n\n```bash\n{source}\n```\n\nRename the shell function "
          "`reconcile` to `apply_layout` everywhere. Reply with the whole updated file and nothing else.")

for i in range(3):
    body = {"model": "flint", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8192, "thinking_budget_tokens": 0, "temperature": 0}
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.load(r)
    t = resp.get("timings", {})
    acc = (f" drafts {t['draft_n_accepted']}/{t['draft_n']} accepted"
           if t.get("draft_n") else "")
    print(f"run {i+1}: {t.get('predicted_n')} tok at {t.get('predicted_per_second', 0):.1f} tok/s{acc}")
