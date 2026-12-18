"""Delegate a simple task to the local LLM (OpenAI-compatible, default :8001, falls back to :8003).

usage: python tools/ask_llm.py "prompt"   (or prompt on stdin)  [-f file ...] [-o out]
Files given with -f are appended to the prompt. Never use it for Mongolian prose.
"""
import argparse, json, os, re, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("prompt", nargs="?")
ap.add_argument("-f", "--file", action="append", default=[])
ap.add_argument("-o", "--out")
ap.add_argument("--max", type=int, default=16000)
ap.add_argument("--base", default=os.environ.get("OPENAI_API_BASE", "http://127.0.0.1:8001/v1"))
a = ap.parse_args()
prompt = a.prompt or sys.stdin.read()
for f in a.file:
    prompt += f"\n\n--- {f} ---\n" + open(f).read()
key = os.environ.get("OPENAI_API_KEY", "")
def _models(base):
    return json.load(urllib.request.urlopen(urllib.request.Request(
        base + "/models", headers={"Authorization": f"Bearer {key}"}), timeout=5))
try:
    models = _models(a.base)
except OSError:  # :8001 may be stopped to free a GPU; the long-context model runs on :8003
    a.base = "http://127.0.0.1:8003/v1"
    models = _models(a.base)
model = models["data"][0]["id"]
body = json.dumps({"model": model, "max_tokens": a.max, "temperature": 0.2,
                   "messages": [{"role": "user", "content": prompt}]}).encode()
t0 = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(
    a.base + "/chat/completions", body, {"Content-Type": "application/json",
                                         "Authorization": f"Bearer {key}"}), timeout=3600))
text = r["choices"][0]["message"]["content"]
text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S)
n = r.get("usage", {}).get("completion_tokens", 0)
print(f"[{model}: {n} tok in {time.time()-t0:.1f}s]", file=sys.stderr)
if a.out:
    m = re.search(r"```(?:\w+)?\n(.*?)```", text, re.S)  # keep only the code block if there is one
    open(a.out, "w").write(m.group(1) if m else text)
else:
    print(text)
