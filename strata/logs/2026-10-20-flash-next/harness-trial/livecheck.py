# Live tool-call check through the agentic harness proxy (:4001, alias lan-strong): livecheck.py <tools.json>
# tools.json: the harness request's tool list in OpenAI form; the proxy master key in env K
import json,sys,os,urllib.request
tools=json.load(open(sys.argv[1])); key=os.environ["K"]
prompt=("You are writing tests for a small Python calculator package. Before writing anything, read calc/operations.py, "
        "calc/parser.py and tests/test_operations.py, and search for 'def evaluate'. Do all of these reads at once.")
def call(choice, stream, thinking):
    body={"model":"lan-strong","messages":[{"role":"user","content":prompt}],"tools":tools,"tool_choice":choice,
          "parallel_tool_calls":True,"max_tokens":4096,"stream":stream,"chat_template_kwargs":{"enable_thinking":thinking}}
    r=urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:4001/v1/chat/completions",json.dumps(body).encode(),
        {"Content-Type":"application/json","Authorization":"Bearer "+key}),timeout=900)
    if not stream:
        m=json.load(r)["choices"][0]["message"]
        return [(c["function"]["name"],c["function"]["arguments"]) for c in m.get("tool_calls") or []], (m.get("content") or "")[:80]
    calls={}; text=""
    for line in r:
        line=line.decode().strip()
        if not line.startswith("data: ") or line=="data: [DONE]": continue
        d=json.loads(line[6:])["choices"]
        if not d: continue
        dl=d[0].get("delta",{}); text+=dl.get("content") or ""
        for tc in dl.get("tool_calls") or []:
            c=calls.setdefault(tc["index"],["",""]); f=tc.get("function",{})
            c[0]+=f.get("name") or ""; c[1]+=f.get("arguments") or ""
    return [tuple(calls[i]) for i in sorted(calls)], text[:80]
bad=0
for choice in ("required","auto"):
    for stream in (True,False):
        for thinking in (False,True):
            for rep in range(3 if choice=="required" else 1):
                calls,text=call(choice,stream,thinking)
                names=[n for n,_ in calls]
                ok=bool(calls) and all(n in {t["function"]["name"] for t in tools} for n in names) and all(isinstance(json.loads(a or "{}"),dict) for _,a in calls)
                bad+= not ok
                print(f"{choice:8} stream={stream!s:5} think={thinking!s:5} #{rep}: {'OK ' if ok else 'BAD'} {names} {[a[:90] for _,a in calls]} {text!r}", flush=True)
print("bad responses:", bad)
