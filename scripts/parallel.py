#!/usr/bin/env python3
"""Measure writing speed with 1, 2 and 4 requests at a time.

usage: parallel.py model.gguf [--ram-gb 5] [--tokens 100] [--rounds 2]
"""
import argparse, json, subprocess, threading, time, urllib.request

ASKS = ["Explain how a refrigerator works.", "Write a short story about a lighthouse keeper.",
        "Write a Python function that parses a CSV line, with comments.", "What were the causes of the First World War?"]
PORT = 18183
a = argparse.ArgumentParser()
a.add_argument("model")
a.add_argument("--ram-gb", default="5")
a.add_argument("--tokens", type=int, default=100)
a.add_argument("--rounds", type=int, default=2)
a = a.parse_args()


def get(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", body and json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


srv = subprocess.Popen(["target/release/llmfi", "serve", "-m", a.model, "--ram-gb", a.ram_gb, "--addr", f"127.0.0.1:{PORT}"],
                       stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            get("/health")
            break
        except OSError:
            assert srv.poll() is None, "server exited"
            time.sleep(0.5)
    for r in range(a.rounds):
        for n in (1, 2, 4):
            out = []

            def ask(i):
                out.append(get("/v1/chat/completions", {"messages": [{"role": "user", "content": ASKS[i]}], "temperature": 0,
                                                        "max_tokens": a.tokens}))
            # Another question each time, so that a single request does not always get the same one.
            ts = [threading.Thread(target=ask, args=((r + i) % 4,)) for i in range(n)]
            start = time.time()
            [t.start() for t in ts], [t.join() for t in ts]
            took = time.time() - start
            total = sum(o["usage"]["completion_tokens"] for o in out)
            each = sum(o["timing"]["tokens_per_second"] for o in out) / n
            print(f"{n} at a time: {total / took:5.1f} tokens/s together, {each:5.1f} each, {took:.0f} s", flush=True)
            time.sleep(8)
    print(f"peak memory {get('/stats')['process_memory_peak_bytes'] / 1e9:.2f} GB")
finally:
    srv.terminate()
