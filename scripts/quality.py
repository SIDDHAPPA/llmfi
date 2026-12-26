#!/usr/bin/env python3
"""Measure what --fast costs: reads texts token by token, exactly and with skipping.

usage: quality.py model.gguf text.txt... [--fast 0.05 0.1] [--ram-gb 5]
"""
import argparse, math, subprocess, time

a = argparse.ArgumentParser()
a.add_argument("model")
a.add_argument("texts", nargs="+")
a.add_argument("--fast", nargs="+", default=["0.05", "0.1"])
a.add_argument("--ram-gb", default="5")
a = a.parse_args()


def score(text, *fast):
    t = time.time()
    r = subprocess.run(["target/release/llmfi", "score", "-m", a.model, "--ram-gb", a.ram_gb, *fast, text],
                       check=True, capture_output=True, text=True)
    rows = [l.split() for l in r.stdout.splitlines()]
    return [float(x) for x, _ in rows], [y for _, y in rows], r.stderr.splitlines()[-1], len(rows) / (time.time() - t)


for text in a.texts:
    nll, top, _, speed = score(text)
    mean = sum(nll) / len(nll)
    print(f"{text}: {len(nll)} tokens | exact: perplexity {math.exp(mean):.2f}, {speed:.1f} tok/s")
    for f in a.fast:
        n, t, note, speed = score(text, f"--fast={f}")
        same = sum(x == y for x, y in zip(top, t)) / len(top)
        print(f"  --fast={f}: perplexity {math.exp(sum(n) / len(n)):.2f} ({math.expm1(sum(n) / len(n) - mean):+.1%}), "
              f"same top token {same:.1%}, {speed:.1f} tok/s, {note}", flush=True)
