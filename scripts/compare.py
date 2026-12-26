#!/usr/bin/env python3
"""Check llmfi against llama.cpp: identical token ids, near-identical next-token probabilities.

usage: compare.py model.gguf [--ram-gb 5]      (needs llama-server on PATH)
"""
import argparse, json, subprocess, time, urllib.request

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n <",
    "I'm sure they'll say it's 12345.67 €!  \n\n\t Next   line\r\n",
    "नमस्ते, आप कैसे हैं? ಕನ್ನಡ 你好，世界 🙂 naïve Ünïcode",
    "<|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n",
    "HTTPServer's getURLFor(x1234567) camelCase ÉCOLE  don't WE'LL <b>a</b> \r\n\r\n   - item//path///",
    "Once upon a time, " + "the quick brown fox jumps over the lazy dog, and " * 70 + "then the",
    # Long and varied: exercises the GPU path and most experts.
    open("src/cache.rs").read()[:7000] + "\n// In short, this file",
]
TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city, e.g. \"Zürich\"",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1}},
                   "required": ["city"]}}}
OTHER = {"type": "function", "function": {"name": "now", "description": "Time", "parameters": {"type": "object", "properties": {}}}}


def call(name, arguments):
    return {"id": "x", "type": "function", "function": {"name": name, "arguments": arguments}}


# Chat requests; the prompt must match what the template in the file produces.
CHATS = [
    {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                  {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye\n"}]},
    {"messages": [{"role": "user", "content": "Weather in Pune?"}], "tools": [TOOL]},
    {"messages": [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Pune and Goa?"},
        {"role": "assistant", "content": "Let me check.", "tool_calls": [
            call("get_weather", '{"city": "Pune"}'), call("get_weather", '{"city": "Goa", "days": 2}')]},
        {"role": "tool", "tool_call_id": "x", "content": "31 °C"}, {"role": "tool", "tool_call_id": "x", "content": "29 °C"},
        {"role": "assistant", "content": "31 and 29."}, {"role": "user", "content": "And the time?"},
        {"role": "assistant", "content": "", "tool_calls": [call("now", "{}")]},
        {"role": "tool", "tool_call_id": "x", "content": "12:00"}, {"role": "user", "content": "Thanks"}],
     "tools": [TOOL, OTHER]},
]
PORT = 18181


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))


def tokenize(text):
    ids = post("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
    # Some templates write the first token themselves.
    return ids[1:] if ids[0] == ids[1] else ids


a = argparse.ArgumentParser()
a.add_argument("model")
a.add_argument("--ram-gb", default="5")
a = a.parse_args()

ours = subprocess.run(["target/release/llmfi", "inspect", "-m", a.model, "--ram-gb", a.ram_gb, *PROMPTS],
                      check=True, stdout=subprocess.PIPE, text=True).stdout.splitlines()
ours = [json.loads(l) for l in ours]
chats = subprocess.run(["target/release/llmfi", "inspect", "--chat", "-m", a.model, "--ram-gb", a.ram_gb, *map(json.dumps, CHATS)],
                       check=True, stdout=subprocess.PIPE, text=True).stdout.splitlines()
srv = subprocess.Popen(["llama-server", "-m", a.model, "--port", str(PORT), "-c", "4096", "-np", "1",
                        # Plain CPU kernels, so both engines round activations the same way.
                        "--device", "none", "--no-repack"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health")
            break
        except OSError:
            assert srv.poll() is None, "llama-server exited"
            time.sleep(0.5)
    ok = True
    for prompt, o in zip(PROMPTS, ours):
        ids = tokenize(prompt)
        r = post("/completion", {"prompt": ids, "n_predict": 1, "temperature": 0, "n_probs": 10, "return_tokens": True})
        mine = dict(map(tuple, o["top"]))
        if "completion_probabilities" in r:
            ref = {t["id"]: t["logprob"] for t in r["completion_probabilities"][0]["top_logprobs"]}
        else:
            # Not told for the end of the text or a part of a character; then only the choice is compared.
            ref = {r["tokens"][0]: max(mine.values())}
        diff = max(abs(mine[i] - ref[i]) for i in ref if i in mine and ref[i] > -5) if mine.keys() & ref.keys() else 99
        same_ids = ids == o["tokens"]
        # How much less likely llama.cpp finds our top token than its own; small gaps are ties.
        gap = max(ref.values()) - ref.get(o["top"][0][0], -99)
        same_top = gap < 0.3
        # Rounding of 8-bit activations alone moves small models by about 0.5 (see spread.py).
        ok &= same_ids and same_top and diff < 1.0
        print(f"tokens {len(ids):4} ids {'same' if same_ids else 'DIFFER'} | top-1 {'DIFFER' if not same_top else 'tie ' if gap else 'same'} "
              f"| max logprob difference {diff:.3f} | {prompt[:32]!r}")
    for chat, line in zip(CHATS, chats):
        line = json.loads(line)
        if "error" in line:
            print(f"chat with {len(chat.get('tools', []))} tools refused: {line['error']}")
            ok &= "tools" in chat
            continue
        text = post("/apply-template", chat)["prompt"]
        ids = tokenize(text)
        same = ids == line["tokens"]
        ok &= same
        print(f"tokens {len(ids):4} ids {'same' if same else 'DIFFER'} | chat with {len(chat.get('tools', []))} tools")
        if not same:
            print(text, ids, line["tokens"], sep="\n")
    print("PASS" if ok else "FAIL")
finally:
    srv.terminate()
raise SystemExit(not ok)
