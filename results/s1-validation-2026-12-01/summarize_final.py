"""Print per-case numbers from raw-final.json (ASCII), with raw-after.json's h rows beside them."""
import json
import sys

FINAL = sys.argv[1] if len(sys.argv) > 1 else "raw-final.json"
R = json.load(open(FINAL, encoding="utf-8"))


def m(x):
    return x["metrics"]


print("commit", R["commit"], "gpus", R["gpus"], "texts", R.get("texts"))
for c in "a":
    for r in R["cases"].get(c, []):
        print(c, "base", m(r["baseline"])["prompt_tokens"], m(r["baseline"])["reused"], m(r["baseline"])["prompt_ms"],
              r["baseline"]["client_ttft_s"], "| ahead", r["ahead"]["reply"], "| real", m(r["real"])["prompt_tokens"],
              m(r["real"])["reused"], m(r["real"])["prompt_ms"], r["real"]["client_ttft_s"])
for r in R["cases"].get("c", []):
    print("c", r["ahead"]["reply"]["read_tokens"], m(r["real"])["prompt_tokens"], m(r["real"])["reused"],
          m(r["real"])["prompt_ms"], r["real"]["client_ttft_s"], "ctl", r["control_ahead"]["reply"]["read_tokens"],
          m(r["control"])["prompt_tokens"], m(r["control"])["reused"], m(r["control"])["prompt_ms"],
          r["control"]["client_ttft_s"])
for r in R["cases"].get("d", []):
    print("d", r["all_extend"], [(c["reply"]["prompt_tokens"], c["reply"]["reused_tokens"], c["reply"]["read_tokens"],
                                  c["reply"]["ms"], c["reply"]["status"]) for c in r["calls"]],
          m(r["real"])["prompt_tokens"], m(r["real"])["reused"], m(r["real"])["prompt_ms"], r["real"]["client_ttft_s"])
for r in R["cases"].get("e", []):
    print("e", r["first"]["reply"], r["second"]["reply"], r["second"]["client_s"])
for r in R["cases"].get("f", []):
    print("f", r["empty"]["reply"], m(r["real"])["prompt_tokens"], m(r["real"])["reused"], m(r["real"])["prompt_ms"],
          r["real"]["client_ttft_s"])
for r in R["cases"].get("g", []):
    print("g", r["draft"]["reply"]["prompt_tokens"], r["draft"]["reply"]["read_tokens"], "side",
          m(r["side"])["prompt_tokens"], m(r["side"])["reused"], m(r["side"])["prompt_ms"],
          (r["side"]["usage"] or {}).get("completion_tokens"), "D2", r["draft2"]["reply"], "real",
          m(r["real"])["prompt_tokens"], m(r["real"])["reused"], m(r["real"])["prompt_ms"], r["real"]["client_ttft_s"])
for r in R["cases"].get("h", []):
    a = r["ahead"]["reply"] or {}
    print("h", r["kind"], r["gap_s"], r.get("closed_after_real_s"), a.get("status"), a.get("read_tokens"), a.get("ms"),
          m(r["real"])["prompt_tokens"], m(r["real"])["reused"], m(r["real"])["prompt_ms"], r["real"]["client_ttft_s"],
          m(r["real"])["ttft_s"])
