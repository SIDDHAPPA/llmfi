#!/usr/bin/env python3
"""Show how far next-token log-probabilities differ between llmfi and llama.cpp backends.

Quantizing activations adds rounding noise that differs per implementation. The "float" rows keep
activations in floating point on both sides, so they must agree closely if the model code is right.

usage: cargo build --release && cargo build --release --features exact --target-dir target/exact
       spread.py small-model.gguf
"""
import json, subprocess, sys, time, urllib.request

src = open("scripts/compare.py").read()
exec(src[src.index("PROMPTS"):src.index("PORT")])
model = sys.argv[1]


def ours(binary):
    out = subprocess.run([binary, "inspect", "-m", model, "--ram-gb", "5", *PROMPTS],
                         check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
    return [dict(map(tuple, json.loads(l)["top"])) for l in out.splitlines()]


def llama(port, *flags):
    p = subprocess.Popen(["llama-server", "-m", model, "--port", str(port), "-c", "4096", "-np", "1", *flags],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def post(path, body):
        r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                   {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(r, timeout=60))

    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health")
                break
            except OSError:
                time.sleep(0.3)
        res = []
        for q in PROMPTS:
            ids = post("/tokenize", {"content": q, "parse_special": True})["tokens"]
            r = post("/completion", {"prompt": ids, "n_predict": 1, "temperature": 0, "n_probs": 10})
            res.append({t["id"]: t["logprob"] for t in r["completion_probabilities"][0]["top_logprobs"]})
        return res
    finally:
        p.terminate()


R = {
    "llmfi": ours("target/release/llmfi"),
    "llmfi float": ours("target/exact/release/llmfi"),
    "llama gpu float": llama(18201, "-ngl", "99"),
    "llama cpu plain": llama(18202, "--device", "none", "--no-repack"),
    "llama cpu repack": llama(18203, "--device", "none"),
}
names = list(R)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        d = [max(abs(x[t] - y[t]) for t in x if t in y and x[t] > -5) for x, y in zip(R[a], R[b])]
        print(f"{a:16} vs {b:16}", " ".join(f"{v:.3f}" for v in d))
