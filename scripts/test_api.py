#!/usr/bin/env python3
"""End-to-end API test: starts the server on a spare port, checks behaviour and memory, stops it.

usage: test_api.py model.gguf [--ram-gb 5] [--fast]
"""
import argparse, json, subprocess, threading, time, urllib.error, urllib.request

a = argparse.ArgumentParser()
a.add_argument("model")
a.add_argument("--ram-gb", default="5")
a.add_argument("--fast", action="store_true", help="test fast mode, where repeated answers may differ")
a = a.parse_args()
BASE, KEY = "http://127.0.0.1:18182", "test-key"


def call(path, body=None, key=KEY, raw=False):
    data = body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            t = r.read().decode()
            return r.status, t if raw else json.loads(t)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def user(text, **kw):
    return {"messages": [{"role": "user", "content": text}], "temperature": 0, **kw}


def check(name, ok, detail=""):
    print("ok  " if ok else "FAIL", name, detail)
    results.append(ok)


def said(part):
    """Thoughts and answer of a message or a streamed part."""
    return (part.get("reasoning_content") or "") + (part.get("content") or "")


results = []
srv = subprocess.Popen(["target/release/llmfi", "serve", "-m", a.model, "--ram-gb", a.ram_gb,
                        "--addr", BASE[7:], "--api-key", KEY] + ["--fast"] * a.fast)
try:
    for _ in range(300):
        try:
            urllib.request.urlopen(BASE + "/health")
            break
        except OSError:
            assert srv.poll() is None, "server exited"
            time.sleep(0.1)
    C = "/v1/chat/completions"
    check("models", call("/v1/models")[1]["data"][0]["object"] == "model")
    with urllib.request.urlopen(BASE + "/") as p:
        check("chat page needs no key and has no secrets", p.headers.get_content_type() == "text/html"
              and "connect-src 'self'" in p.headers["Content-Security-Policy"] and KEY not in p.read().decode())
    check("wrong key is 401", call("/v1/models", key="nope")[0] == 401)
    s, r = call(C, user("Reply with the word hello.", max_tokens=24))
    text = said(r["choices"][0]["message"])
    check("chat", s == 200 and text and r["usage"]["completion_tokens"] <= 24, repr(text[:60]))
    s, again = call(C, user("Reply with the word hello.", max_tokens=24))
    check("repeat is identical and reuses the prompt", (a.fast or again["choices"] == r["choices"])
          and again["usage"]["prompt_tokens_details"]["cached_tokens"] > 0)
    s, sse = call(C, user("Reply with the word hello.", max_tokens=24, stream=True,
                          stream_options={"include_usage": True}), raw=True)
    ev = [l[6:] for l in sse.splitlines() if l.startswith("data: ")]
    ch = [json.loads(e) for e in ev[:-1]]
    joined = "".join(said(c["choices"][0]["delta"]) for c in ch if c["choices"])
    check("stream matches", ev[-1] == "[DONE]" and (joined == text or a.fast and joined) and (a.fast or ch[-1]["usage"] == again["usage"]))
    s, r = call("/v1/completions", {"prompt": "1, 2, 3, 4, 5,", "max_tokens": 12, "temperature": 0, "stop": ["8"]})
    check("completion with stop", r["choices"][0]["text"].strip() == "6, 7,", repr(r["choices"][0]["text"]))
    for name, path, body in [
        ("bad JSON", C, b"{"), ("no messages", C, {"messages": []}), ("bad role", C, {"messages": [{"role": "x", "content": "a"}]}),
        ("bad temperature", C, user("a", temperature=9)), ("tools", C, user("a", tools=[{"type": "function"}])),
        ("image", C, {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}),
        ("too long", C, user("word " * 6000)), ("empty stop", C, user("a", stop=[""])),
    ]:
        s, r = call(path, body)
        check(f"{name} is rejected", 400 <= s < 500 and "error" in r, f"{s} {r.get('error', {}).get('message', '')[:60]}")
    tool = {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    ask = user("What is the weather in Pune right now? /no_think", tools=[tool], max_tokens=400)
    s, r = call(C, ask)
    if s == 400 and "call format" in r["error"]["message"]:
        print("skip tool calls:", r["error"]["message"])
    else:
        c = r["choices"][0]
        f = (c["message"].get("tool_calls") or [{"function": {"name": None, "arguments": "{}"}}])[0]["function"]
        check("tool is called", c["finish_reason"] == "tool_calls" and f["name"] == "get_weather"
              and "pune" in json.loads(f["arguments"]).get("city", "").lower(), str(c)[:150])
        ev = [json.loads(l[6:]) for l in call(C, {**ask, "stream": True}, raw=True)[1].splitlines() if l.startswith("data: {")]
        got = [t for e in ev for t in e["choices"][0]["delta"].get("tool_calls", [])]
        text = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev)
        check("tool call is streamed", [t["index"] for t in got] == [0] and got[0]["function"]["name"] == "get_weather"
              and "<tool_call>" not in text and ev[-1]["choices"][0]["finish_reason"] == "tool_calls")
        back = [*ask["messages"], c["message"], {"role": "tool", "tool_call_id": "x", "content": "31 degrees, sunny"}]
        s, r = call(C, {**ask, "messages": back})
        check("tool result is used", "31" in (r["choices"][0]["message"]["content"] or ""), str(r["choices"][0])[:150])
        pick = {"type": "function", "function": {"name": "get_weather"}}
        s, r = call(C, user("Hello, I am in Goa.", tools=[tool], tool_choice=pick, max_tokens=100))
        m = r["choices"][0]["message"]
        check("a tool can be forced", [t["function"]["name"] for t in m.get("tool_calls", [])] == ["get_weather"], str(m)[:150])
        s, r = call(C, {**ask, "tool_choice": "none", "max_tokens": 5})
        check("tools can be turned off", s == 200 and "tool_calls" not in r["choices"][0]["message"])

    # Several at a time: all must be under way together, and each must get the answer it gets alone.
    asks = [user(t, max_tokens=40) for t in ("Count from 1 to 30.", "Name ten animals.", "Write a poem about rain.")]
    alone = [call(C, q)[1]["choices"][0]["message"] for q in asks]
    alone = [said(m) for m in alone]
    spans = [None] * len(asks)

    def timed(i):
        req = urllib.request.Request(BASE + C, json.dumps({**asks[i], "stream": True}).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
        text, first = "", None
        for line in urllib.request.urlopen(req):
            if line.startswith(b"data: {"):
                new = said(json.loads(line[6:])["choices"][0]["delta"])
                if new:
                    first, text = first or time.time(), text + new
        spans[i] = (first, time.time(), text)

    ts = [threading.Thread(target=timed, args=(i,)) for i in range(len(asks))]
    [t.start() for t in ts], [t.join() for t in ts]
    check("requests are answered at the same time", max(s[0] for s in spans) < min(s[1] for s in spans))
    same = [s[2] == t for s, t in zip(spans, alone)]
    check("answers do not depend on other requests", a.fast or all(same), str(same))
    cached = [call(C, {**q, "max_tokens": 1})[1]["usage"]["prompt_tokens_details"]["cached_tokens"] for q in asks]
    # Too few sessions fit under a small limit.
    n = call("/stats")[1]["engine"]["sessions"]
    check("conversations stay in memory", n < 3 or a.ram_gb == "5" and min(cached) > 8 or a.ram_gb != "5" and max(cached) > 8, str(cached))
    out = []
    ts = [threading.Thread(target=lambda i=i: out.append(call(C, user(f"Say {i}", max_tokens=4))[0])) for i in range(12)]
    [t.start() for t in ts], [t.join() for t in ts]
    check("many requests are queued", out == [200] * 12)
    # Hang up mid-stream; the server must abandon that request and stay available.
    req = urllib.request.Request(BASE + C, json.dumps(user("Write a very long story.", stream=True)).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    r = urllib.request.urlopen(req)
    [r.readline() for _ in range(6)]
    r.close()
    t = time.time()
    s, _ = call(C, user("Hi", max_tokens=2))
    check("disconnect cancels generation", s == 200 and time.time() - t < 15, f"{time.time() - t:.1f}s")
    st = call("/stats")[1]
    peak, limit = st["process_memory_peak_bytes"], float(a.ram_gb) * 1e9
    check("peak memory is under the limit", 0 < peak <= limit, f"{peak / 1e9:.2f} of {limit / 1e9:.2f} GB")
    print("speed:", st["last_request"]["timing"]["tokens_per_second"], "tok/s in the last request")
finally:
    srv.terminate()
    srv.wait()
print("PASS" if all(results) else "FAIL")
raise SystemExit(not all(results))
