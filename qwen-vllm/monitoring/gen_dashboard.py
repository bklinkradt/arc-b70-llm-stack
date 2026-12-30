#!/usr/bin/env python3
"""Generate monitoring/grafana/dashboards/vllm.json (Grafana reloads it within ~10 s)."""
import json
import os
DS={"type":"prometheus","uid":"prometheus"}
# Reference categorical order (dark-mode steps); fixed order, never cycled.
C=["#3987e5","#d95926","#199e70","#c98500","#9560d9","#d9529a"]
GOOD,WARN,CRIT="#0ca30c","#fab219","#d03b3b"
RI="$__rate_interval"
panels=[];pid=[0]
def nid(): pid[0]+=1; return pid[0]
def row(title,y): panels.append({"type":"row","title":title,"id":nid(),"collapsed":False,"gridPos":{"h":1,"w":24,"x":0,"y":y},"panels":[]})
def stat(title,expr,unit,x,y,w=4,decimals=1,desc="",thresholds=None,color=C[0]):
    steps=thresholds or [{"color":color,"value":None}]
    panels.append({"type":"stat","title":title,"description":desc,"id":nid(),"datasource":DS,
      "gridPos":{"h":4,"w":w,"x":x,"y":y},
      "targets":[{"refId":"A","expr":expr,"instant":False,"range":True,"datasource":DS}],
      "fieldConfig":{"defaults":{"unit":unit,**({"decimals":decimals} if decimals is not None else {}),"color":{"mode":"thresholds"},
        "thresholds":{"mode":"absolute","steps":steps},"noValue":"idle"},"overrides":[]},
      "options":{"reduceOptions":{"calcs":["lastNotNull"],"fields":"","values":False},
        "colorMode":"value","graphMode":"area","textMode":"value","justifyMode":"center","orientation":"auto"}})
def ts(title,targets,unit,x,y,w=12,h=8,desc="",minv=0,maxv=None,decimals=None,series=None,stack=False,palette=False):
    # series: names of label-driven series (legend "card {{device}}") to colour in order.
    names=series or [t[1] for t in targets]
    ov=[{"matcher":{"id":"byName","options":n},"properties":[{"id":"color","value":{"mode":"fixed","fixedColor":C[i]}}]} for i,n in enumerate(names)]
    d={"unit":unit,"min":minv,"color":{"mode":"fixed","fixedColor":C[0]},
       "custom":{"lineWidth":2,"fillOpacity":8,"showPoints":"never","spanNulls":30000,"axisSoftMin":0,"gradientMode":"none"}}
    if stack:  # stacked areas: the top edge is the combined total
        d["custom"].update({"stacking":{"mode":"normal","group":"A"},"fillOpacity":35})
    if palette:  # series named by a label whose values are not known here (models)
        d["color"]={"mode":"palette-classic"}; ov=[]; names=names+["(legend)"]
    if maxv is not None: d["max"]=maxv
    if decimals is not None: d["decimals"]=decimals
    panels.append({"type":"timeseries","title":title,"description":desc,"id":nid(),"datasource":DS,
      "gridPos":{"h":h,"w":w,"x":x,"y":y},
      "targets":[{"refId":chr(65+i),"expr":e,"legendFormat":l,"datasource":DS} for i,(e,l) in enumerate(targets)],
      "fieldConfig":{"defaults":d,"overrides":ov if len(names)>1 else []},
      "options":{"legend":{"showLegend":len(names)>1,"displayMode":"list","placement":"bottom"},
                 "tooltip":{"mode":"multi","sort":"none"}}})


def V(m,w=RI): return f"sum(rate(vllm:{m}[{w}]))"
def q(p,m,w=RI): return f"histogram_quantile({p}, sum by (le) (rate(vllm:{m}_bucket[{w}])))"
HIT=lambda w: f'{V("prefix_cache_hits_total",w)} / {V("prefix_cache_queries_total",w)}'

# A card counts as busy while it reads more than 5 GB/s: idle cards read ~0-10 MB/s,
# decode and prefill tens of GB/s.
BUSY=lambda dev: f'avg_over_time((max(xpu_memory_read_bytes_per_second{{device="{dev}"}}) > bool 5e9)[1h:10s])'

# Cards by Level Zero index, as in layouts.conf and ZE_AFFINITY_MASK; xpu-smi's device
# ids follow the same PCI order (gpu-exporter's XPU_DEVICES).
CARD_PCI={"0":"03:00.0","1":"08:00.0"}
CARDS=[f"card {c}" for c in CARD_PCI]
def per_card(metric): return f'max by (device) ({metric})'
# With PCIe ASPM on, the cards' idle power readings jump between ~0 and ~35 W from one
# sample to the next (B70-NOTES.md), so power is averaged. Readings under load are steady.
def POWER(w,dev=None):
    sel=f'{{device="{dev}"}}' if dev else ""
    return f'max by (device) (avg_over_time(xpu_power_watts{sel}[{w}]))'
PWR_NOTE=(" Averaged over {w}: with PCIe ASPM on, idle readings jump between ~0 and ~35 W, so idle "
          "figures are rough; use a wall meter for those. Readings under load are reliable.")

# Both cards together: what matters with a model on both cards and for the whole box.
def total(*exprs): return " + ".join(f"({e} or vector(0))" for e in exprs)
GEN=lambda w: total(f"sum(rate(vllm:generation_tokens_total[{w}]))",f"sum(rate(llamacpp:tokens_predicted_total[{w}]))")
# llama.cpp's prompt_tokens_total counts only computed tokens (vLLM's includes cached ones).
PROMPT=lambda w: total(f"sum(rate(vllm:prompt_tokens_total[{w}]))",f"sum(rate(llamacpp:prompt_tokens_total[{w}]))",
                       f"sum(rate(llamacpp:prompt_tokens_cached_total[{w}]))")

# --- Cluster: GPU layout and what runs on each card (layout_exporter.py) ---------------
# These panels get ids from 101 so the ids of the panels below stay as they were.
cluster=[];cid=[100]
def cnid(): cid[0]+=1; return cid[0]
GREY="#8e8e8e"
def name_stat(title,expr,legend,x,y,w,steps,desc="",mappings=None,noval="no data"):
    """Stat that shows each series' legend (a label value) coloured by its value."""
    cluster.append({"type":"stat","title":title,"description":desc,"id":cnid(),"datasource":DS,
      "gridPos":{"h":4,"w":w,"x":x,"y":y},
      "targets":[{"refId":"A","expr":expr,"legendFormat":legend,"instant":True,"range":False,"datasource":DS}],
      "fieldConfig":{"defaults":{"color":{"mode":"thresholds"},"thresholds":{"mode":"absolute","steps":steps},
        "mappings":mappings or [],"noValue":noval},"overrides":[]},
      "options":{"reduceOptions":{"calcs":["lastNotNull"],"fields":"","values":False},
        "colorMode":"background","graphMode":"none","textMode":"name","justifyMode":"center",
        "orientation":"vertical","wideLayout":True,"showPercentChange":False}})
# Value 1 = as configured / running, 0 = differs / free, -1 = unknown (inspect failed).
STATUS_STEPS=[{"color":CRIT,"value":None},{"color":WARN,"value":0},{"color":GOOD,"value":1}]
CARD_STEPS=[{"color":CRIT,"value":None},{"color":GREY,"value":0},{"color":C[0],"value":1}]
cy=0
cluster.append({"type":"row","title":"Cluster: GPU layout and model servers","id":cnid(),"collapsed":False,
                "gridPos":{"h":1,"w":24,"x":0,"y":cy},"panels":[]}); cy+=1
name_stat("Configured layout","local_serve_layout_info","{{layout}}",0,cy,4,[{"color":C[0],"value":None}],
  desc="The GPU layout `make mode` picked (gateway/llama-swap/layouts/mode). "
       "gateway/llama-swap/layouts/layouts.conf lists what each layout runs on which card.")
name_stat("Running layout","local_serve_effective_layout","{{layout}}",4,cy,5,STATUS_STEPS,
  desc="What the running containers add up to. Green: the configured layout. Amber: something else, "
       "e.g. during a layout switch, while qwen-image holds card 1 (\"+qwen-image\"), or \"mixed\" "
       "when no layout fits (a container still starting or crashed). Red: the Docker API did not answer.")
name_stat("Card 0 (PCI 03:00.0)",'local_serve_card_container{card="0"}',"{{container}}  {{model}}",9,cy,6,CARD_STEPS,
  desc="Model container(s) running on card 0 and the model each serves. Grey = free. A container counts "
       "from the moment it starts, before its model has loaded.")
name_stat("Card 1 (PCI 08:00.0)",'local_serve_card_container{card="1"}',"{{container}}  {{model}}",15,cy,6,CARD_STEPS,
  desc="Model container(s) running on card 1 and the model each serves. Grey = free. A container counts "
       "from the moment it starts, before its model has loaded.")
name_stat("Layout exporter","local_serve_docker_api_up","Docker API",21,cy,3,
  [{"color":CRIT,"value":None},{"color":GOOD,"value":1}],
  desc="Whether layout-exporter could inspect every model container through the docker-api proxy in its "
       "last poll. Red with no data: the exporter itself is down.",
  mappings=[{"type":"value","options":{"0":{"text":"down"},"1":{"text":"ok"}}}],noval="exporter down")
cluster[-1]["options"]["textMode"]="value_and_name"
cy+=4
# Running model servers with their launch config, health joined from the state metric.
SERVERS=("(local_serve_container_running == 1) * on (container) group_left (state, health) "
         "local_serve_container_state")
cols=["container","cards","model","engine","tp","ctx","parallel","quant","kv","spec","weights","health"]
names={"container":"Container","cards":"Card(s)","model":"Model","engine":"Engine","tp":"TP","ctx":"Context",
       "parallel":"Slots / max seqs","quant":"Quant","kv":"KV cache dtype","spec":"Speculative","weights":"Weights",
       "health":"Health"}
cluster.append({"type":"table","title":"Model servers running","id":cnid(),"datasource":DS,
  "description":"Each running model container's serving config, read from its launch command (docker inspect): "
    "TP = --tensor-parallel-size; Context = --max-model-len (vLLM) or --ctx-size (llama.cpp, shared by the slots); "
    "Slots / max seqs = --max-num-seqs (vLLM) or --parallel (llama.cpp); Quant = --quantization, else read from "
    "the weights' name; KV cache dtype = --kv-cache-dtype (vLLM, auto = the model's dtype) or "
    "--cache-type-k/-v (llama.cpp). Empty = not set or not applicable. Health = the container's healthcheck "
    "(starting while the model loads).",
  "gridPos":{"h":6,"w":24,"x":0,"y":cy},
  "targets":[{"refId":"A","expr":SERVERS,"instant":True,"range":False,"format":"table","datasource":DS}],
  "fieldConfig":{"defaults":{"custom":{"align":"auto","cellOptions":{"type":"auto"}}},"overrides":[
     {"matcher":{"id":"byName","options":"Health"},"properties":[
       {"id":"custom.cellOptions","value":{"type":"color-text"}},
       {"id":"mappings","value":[{"type":"value","options":{"healthy":{"color":GOOD},"starting":{"color":WARN},
                                                            "unhealthy":{"color":CRIT}}}]}]}]},
  "options":{"showHeader":True,"cellHeight":"sm","footer":{"show":False}},
  "transformations":[{"id":"organize","options":{
     "excludeByName":{k:True for k in ("Time","Value","__name__","job","instance","state")},
     "indexByName":{c:i for i,c in enumerate(cols)},"renameByName":names}}]})
cy+=6
panels.extend(cluster)

def tok_s(): panels[-1]["fieldConfig"]["defaults"]["unit"]="suffix: tok/s"

y=cy; row("Both GPUs combined",y); y+=1
stat("Generated tokens/s (5 min)",GEN("5m"),"none",0,y,w=5,decimals=0,
     desc="Tokens generated per second across every model on both cards, averaged over 5 minutes.")
tok_s()
stat("Prompt tokens/s (5 min)",PROMPT("5m"),"none",5,y,w=5,decimals=0,
     desc="Prompt tokens read per second across every model on both cards (including tokens served from cache), averaged over 5 minutes.")
tok_s()
stat("Total power (5 min)",f"sum({POWER('5m')})","watt",10,y,w=5,decimals=0,desc="Both B70s together."+PWR_NOTE.format(w="5 minutes"))
stat("Combined memory bandwidth","sum(max by (device) (xpu_memory_read_bytes_per_second))","Bps",15,y,w=5,decimals=0,
     desc="Memory read bandwidth of both B70s together.")
stat("Tokens generated (24h)",total("sum(increase(vllm:generation_tokens_total[24h]))",
     "sum(increase(llamacpp:tokens_predicted_total[24h]))"),"short",20,y,w=4,decimals=1,
     desc="Tokens generated in the last 24 hours by every model.")
y+=4
ts("Generated tokens/s by model (stacked)",[("sum by (model) (model:generated_tokens:rate1m)","{{model}}")],"suffix: tok/s",0,y,w=8,
   stack=True,palette=True,
   desc="Each model's generation rate, stacked: the top edge is the total across both cards.")
ts("Power, both cards (stacked)",[(POWER("1m"),"card {{device}}")],"watt",8,y,w=8,series=CARDS,stack=True,
   desc="Each card's power, stacked: the top edge is the total draw of both B70s."+PWR_NOTE.format(w="1 minute"))
ts("Memory bandwidth, both cards (stacked)",[(per_card("xpu_memory_read_bytes_per_second"),"card {{device}}")],"Bps",16,y,w=8,series=CARDS,stack=True,
   desc="Each card's memory read bandwidth, stacked: the top edge is the combined bandwidth.")
y+=8

# --- One row per card ---------------------------------------------------------------
# Built from the model:* recording rules (rules.yml), whose `card` label is the card(s)
# the server runs on: "0", "1" or "0+1". A card's row takes every series whose card list
# names it, so a model on both cards shows in both rows. No panel names a model: whatever
# the GPU layout runs on the card shows up here.
def on_card(n): return rf'card=~"(.+\\+)?{n}(\\+.+)?"'
def M(metric,n): return f"{metric}{{{on_card(n)}}}"
ACROSS=" A model on both cards shows in both card rows with the same figures."
for n,pci in CARD_PCI.items():
    row(f"Card {n} (PCI {pci})",y); y+=1
    # What runs on the card: model, health and the card(s) it spans; "free" when nothing.
    running=(f'(local_serve_card_container{{card="{n}"}} == 1) * on (container) group_left (cards) '
             f'max by (container, cards) (local_serve_container_running) '
             f'* on (container) group_left (health) local_serve_container_state')
    panels.append({"type":"stat","title":"Running now","id":nid(),"datasource":DS,
      "description":f"The model container(s) running on card {n}: model, healthcheck (starting while the model "
        "loads) and the card(s) it spans. Grey: the card is free. Red: the Docker API did not answer. Flash-Next "
        "(Strata) and qwen-image serve no Prometheus metrics, so their speed panels stay empty.",
      "gridPos":{"h":4,"w":8,"x":0,"y":y},
      "targets":[{"refId":"A","expr":running,"legendFormat":"{{model}}  ·  {{health}}  ·  cards {{cards}}",
                  "instant":True,"range":False,"datasource":DS},
                 {"refId":"B","expr":f'local_serve_card_container{{card="{n}"}} < 1',"legendFormat":"{{container}}",
                  "instant":True,"range":False,"datasource":DS}],
      "fieldConfig":{"defaults":{"color":{"mode":"thresholds"},"thresholds":{"mode":"absolute","steps":CARD_STEPS},
                                 "noValue":"no data"},"overrides":[]},
      "options":{"reduceOptions":{"calcs":["lastNotNull"],"fields":"","values":False},
        "colorMode":"background","graphMode":"none","textMode":"name","justifyMode":"center",
        "orientation":"vertical","wideLayout":True,"showPercentChange":False}})
    stat("Decode speed (5 min)",M("model:decode_speed:5m",n),"none",8,y,w=4,
         desc="Per-request generation speed while generating, over the last 5 minutes. Empty while idle."+ACROSS)
    tok_s()
    stat("Prompt speed (5 min)",M("model:prompt_speed:5m",n),"none",12,y,w=4,decimals=0,
         desc="Prompt tokens computed per second of prompt processing (cached tokens not counted), over the last 5 minutes."+ACROSS)
    tok_s()
    stat("Requests running",M("model:requests_running",n),"none",16,y,w=4,decimals=0,
         desc="Requests the model server is processing now (its slots / max sequences are in the Cluster table)."+ACROSS)
    stat("Requests waiting",M("model:requests_waiting",n),"none",20,y,w=4,decimals=0,
         desc="Requests queued for a free slot.",thresholds=[{"color":GOOD,"value":None},{"color":WARN,"value":1}])
    y+=4
    stat("Busy (last hour)",BUSY(n),"percentunit",0,y,w=4,decimals=0,
         desc=f"Share of the last hour card {n} was reading more than 5 GB/s from memory, i.e. running prefill or decode.")
    stat("Power (5 min)",POWER("5m",n),"watt",4,y,w=4,decimals=0,desc=PWR_NOTE.format(w="5 minutes").strip())
    stat("VRAM used",per_card(f'xpu_memory_used_bytes{{device="{n}"}}'),"bytes",8,y,w=4,decimals=1,
         desc="Card memory in use, as xpu-smi reports it (32 GB per card).",
         thresholds=[{"color":C[0],"value":None},{"color":WARN,"value":30e9}])
    stat("Temperature",per_card(f'xpu_temperature_celsius{{device="{n}"}}'),"celsius",12,y,w=4,decimals=0,
         thresholds=[{"color":C[0],"value":None},{"color":WARN,"value":85},{"color":CRIT,"value":95}])
    stat("KV cache usage",M("model:kv_cache_usage",n),"percentunit",16,y,w=4,decimals=0,
         desc="Share of the KV cache holding active requests. vLLM only: this llama.cpp build exports no KV gauge.",
         thresholds=[{"color":GOOD,"value":None},{"color":WARN,"value":0.8},{"color":CRIT,"value":0.95}])
    panels[-1]["fieldConfig"]["defaults"]["noValue"]="n/a"
    stat("Speculative tokens per step (5 min)",M("model:tokens_per_step:5m",n),"none",20,y,w=4,decimals=2,
         desc="Mean tokens produced per decoding step with speculative decoding (vLLM MTP, Gemma's MTP head): "
              "1 = no gain. Empty for a server that does not draft, or while idle.")
    panels[-1]["fieldConfig"]["defaults"]["noValue"]="n/a"
    y+=4
    ts("Tokens/s",[(f"sum by (model) ({M('model:generated_tokens:rate1m',n)})","{{model}} generated"),
                   (f"sum by (model) ({M('model:prompt_tokens_computed:rate1m',n)})","{{model}} prompt (computed)"),
                   (f"sum by (model) ({M('model:prompt_tokens_cached:rate1m',n)})","{{model}} prompt (from cache)")],
       "suffix: tok/s",0,y,w=8,palette=True,
       desc="Tokens generated and prompt tokens read per second, all requests together. A layout switch shows as one model's lines ending and another's starting.")
    ts("Requests",[(f"sum by (model) ({M('model:requests_running',n)})","{{model}} running"),
                   (f"sum by (model) ({M('model:requests_waiting',n)})","{{model}} waiting")],
       "none",8,y,w=8,decimals=0,palette=True,desc="Requests being processed and requests waiting for a slot.")
    ts("Memory bandwidth (read)",[(per_card(f'xpu_memory_read_bytes_per_second{{device="{n}"}}'),"read")],"Bps",16,y,w=8,
       desc="Best proxy for GPU load: decode is limited by memory bandwidth and prefill reads the weights too. Near zero means the card is idle.")
    y+=8
    ts("Power",[(POWER("1m",n),"power")],"watt",0,y,w=8,desc=PWR_NOTE.format(w="1 minute").strip())
    ts("VRAM used",[(per_card(f'xpu_memory_used_bytes{{device="{n}"}}'),"VRAM")],"bytes",8,y,w=8)
    ts("Temperature",[(per_card(f'xpu_temperature_celsius{{device="{n}"}}'),"temperature")],"celsius",16,y,w=8,minv=None)
    y+=8

# --- Collapsed detail rows ------------------------------------------------------------
def collapsed(title,build):
    """A collapsed row holding the panels build() appends (from y+1)."""
    global y
    r={"type":"row","title":title,"id":nid(),"collapsed":True,"gridPos":{"h":1,"w":24,"x":0,"y":y},"panels":[]}
    panels.append(r); start=len(panels)
    build(y+1)
    r["panels"]=panels[start:]; del panels[start:]
    y+=1

def gpu_detail(y):
    ts("Memory bandwidth (read, write)",[(per_card("xpu_memory_read_bytes_per_second"),"read card {{device}}"),
       (per_card("xpu_memory_write_bytes_per_second"),"write card {{device}}")],"Bps",0,y,w=8,
       series=["read card 0","read card 1","write card 0","write card 1"])
    ts("Core clock",[(per_card("xpu_frequency_mhz"),"card {{device}}")],"none",8,y,w=8,series=CARDS)
    panels[-1]["fieldConfig"]["defaults"]["unit"]="suffix: MHz"
    ts("Memory temperature",[(per_card("xpu_memory_temperature_celsius"),"card {{device}}")],"celsius",16,y,w=8,minv=None,series=CARDS)
collapsed("GPU detail",gpu_detail)

def engine_detail(y):
    ts("Decode speed by model (5 min)",[("model:decode_speed:5m","{{model}} (card {{card}})")],"suffix: tok/s",0,y,palette=True,
       desc="Per-request generation speed of every model server, from the recording rules.")
    ts("Speculative tokens per step by model (5 min)",[("model:tokens_per_step:5m","{{model}} (card {{card}})")],"none",12,y,
       decimals=2,minv=1,palette=True,desc="Mean tokens per decoding step for servers that draft (1 = no gain).")
    y+=8
    ts("vLLM: time to first token",[(q(0.5,"time_to_first_token_seconds"),"p50"),(q(0.95,"time_to_first_token_seconds"),"p95")],"s",0,y,
       desc="All vLLM servers (Qwen3.8-27B). Dominated by prompt processing for long agent contexts.")
    ts("vLLM: request duration",[(q(0.5,"e2e_request_latency_seconds"),"p50"),(q(0.95,"e2e_request_latency_seconds"),"p95")],"s",12,y,decimals=1,
       desc="End-to-end request time, including thinking and the full answer.")
    y+=8
    ts("vLLM: prefill vs decode time per request (median)",[(q(0.5,"request_prefill_time_seconds"),"prefill"),(q(0.5,"request_decode_time_seconds"),"decode")],"s",0,y)
    ts("vLLM: prompt size per request",[(q(0.5,"request_prompt_tokens"),"p50"),(q(0.95,"request_prompt_tokens"),"p95")],"none",12,y,decimals=0,
       desc="Prompt length in tokens. Coding agents typically send 15-40k tokens.")
    y+=8
    ts("vLLM: MTP acceptance by draft position",[(f'sum(rate(vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{p}"}}[{RI}])) / '+V("spec_decode_num_drafts_total"),f"draft {p+1}") for p in range(3)],
       "percentunit",0,y,maxv=1,decimals=0,desc="How often each drafted token is accepted (qwen-vllm drafts 3 tokens per step, MTP_N in its compose file). Code is typically 80-95%; prose falls off quickly by draft 3-4.")
    ts("vLLM: cache",[(HIT(RI),"prefix cache hit rate"),("max(vllm:kv_cache_usage_perc)","KV cache usage")],"percentunit",12,y,maxv=1,decimals=0)
collapsed("Engine detail: all models, vLLM latency and speculative decoding",engine_detail)

dash={"title":"Local LLMs on 2x Arc Pro B70","uid":"qwen-vllm","editable":True,"graphTooltip":1,
      "refresh":"10s","time":{"from":"now-1h","to":"now"},"schemaVersion":41,"tags":["vllm","llama.cpp","gpu","layout"],"panels":panels,
      "timepicker":{"refresh_intervals":["5s","10s","30s","1m","5m"]}}
json.dump(dash,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"grafana/dashboards/vllm.json"),"w"),indent=2)
print(len(panels),"panels")
