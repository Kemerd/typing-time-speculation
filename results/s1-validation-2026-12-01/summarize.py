"""Print per-case numbers from the raw JSON files (ASCII)."""
import json, sys
def m(x): return x["metrics"]
B = json.load(open("raw-before.json")); D = json.load(open("raw-before-d.json")); A = json.load(open("raw-after.json"))
def rng(v): return f"{min(v)}-{max(v)}" if min(v) != max(v) else f"{v[0]}"
for tag, R in (("before", B), ("after", A)):
    for c in "ab":
        if c not in R["cases"]: continue
        rows = R["cases"][c]
        print(tag, c, "base", [m(r["baseline"])["prompt_tokens"] for r in rows], [m(r["baseline"])["prompt_ms"] for r in rows], [r["baseline"]["client_ttft_s"] for r in rows], [m(r["baseline"])["ttft_s"] for r in rows])
        print(tag, c, "ahead", [(r["ahead"]["reply"]["read_tokens"], r["ahead"]["reply"]["ms"]) for r in rows])
        print(tag, c, "real", [m(r["real"])["reused"] for r in rows], [m(r["real"])["prompt_ms"] for r in rows], [r["real"]["client_ttft_s"] for r in rows], [m(r["real"])["prompt_tokens"] for r in rows])
    if "h" in R["cases"]:
        for r in R["cases"]["h"]:
            a = r["ahead"]["reply"]
            print(tag, "h", r["kind"], r["gap_s"], a["status"], a["read_tokens"], a["ms"], m(r["real"])["prompt_tokens"], m(r["real"])["reused"], m(r["real"])["prompt_ms"], r["real"]["client_ttft_s"], m(r["real"])["ttft_s"])
for r in B["cases"]["c"]:
    print("c", r["ahead"]["reply"]["read_tokens"], m(r["real"])["prompt_tokens"], m(r["real"])["reused"], m(r["real"])["prompt_ms"], r["real"]["client_ttft_s"], "ctl", r["control_ahead"]["reply"]["read_tokens"], m(r["control"])["prompt_tokens"], m(r["control"])["reused"], m(r["control"])["prompt_ms"], r["control"]["client_ttft_s"])
for r in D["cases"]["d"]:
    print("d", r["all_extend"], [(c["reply"]["prompt_tokens"], c["reply"]["reused_tokens"], c["reply"]["read_tokens"], c["reply"]["ms"], c["reply"]["status"]) for c in r["calls"]], m(r["real"])["prompt_tokens"], m(r["real"])["reused"], m(r["real"])["prompt_ms"], r["real"]["client_ttft_s"])
for r in B["cases"]["e"]:
    print("e", r["first"]["reply"], r["second"]["reply"], r["second"]["client_s"])
for r in B["cases"]["f"]:
    print("f", r["empty"]["reply"], m(r["real"])["prompt_tokens"], m(r["real"])["reused"], m(r["real"])["prompt_ms"], r["real"]["client_ttft_s"])
for r in B["cases"]["g"]:
    print("g", r["draft"]["reply"]["prompt_tokens"], r["draft"]["reply"]["read_tokens"], "side", m(r["side"])["prompt_tokens"], m(r["side"])["reused"], m(r["side"])["prompt_ms"], (r["side"]["usage"] or {}).get("completion_tokens"), "D2", r["draft2"]["reply"], "real", m(r["real"])["prompt_tokens"], m(r["real"])["reused"], m(r["real"])["prompt_ms"], r["real"]["client_ttft_s"])
print(B["commit"], A["commit"], D["commit"], B["gpus"])
