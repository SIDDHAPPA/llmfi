# llmfi

Run a **30-billion-parameter LLM in under 5 GB of RAM** and call it through an OpenAI-compatible API.
Written in Rust, CPU only, no Python or GPU needed at run time.

Measured on a MacBook with an Apple M5 and 24 GB of RAM, using Qwen3-30B-A3B-Instruct-2507 (Q4_K_M, 18.6 GB file):

| `--ram-gb` | Peak memory | Generation speed |
|---|---|---|
| 5 (default), short chat | 4.3–4.4 GB | 11–13 tokens/s |
| 5, context full (4,000 tokens) | 4.87 GB | 5–6 tokens/s |
| 3 | 2.39 GB | 7 tokens/s |
| 2 | 1.40 GB | 7 tokens/s (12-token reply) |

Long prompts are the slow part: 1,500 tokens take about 20 s and 3,900 tokens about 85 s before the first
word. Follow-up messages in a chat only process the new text.

## How it fits

A 4-bit 30B model is 18.6 GB, so it cannot all be in 5 GB of RAM. But this is a *Mixture-of-Experts* model:
each layer has 128 "experts" and a token uses only 8 of them.

- **In RAM:** attention, routers, output layer (0.8 GB) and the KV cache (0.4 GB).
- **On SSD:** the 6,144 experts (17.6 GB), read straight from the GGUF file when a token needs them.
- **Expert cache:** the rest of the budget (3.4 GB) keeps frequently used experts. In short chats about 70% of
  lookups are served from it.

The limit covers the whole process and is planned before anything loads; if it cannot be met, llmfi refuses to
start. Reads bypass the operating system's file cache, so RAM is not used up behind the scenes.

Ordinary (dense) models use every weight for every token and do not benefit. Pick a MoE model.

## Set up

You need [Rust](https://rustup.rs), about 20 GB of free disk and a fast SSD (speed depends directly on it).

```bash
git clone https://github.com/SIDDHAPPA/llmfi.git && cd llmfi
cargo build --release
mkdir -p models
curl -L -C - -o models/qwen3-30b.gguf https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
```

## Use

```bash
# start the server on http://127.0.0.1:8080
./target/release/llmfi serve -m models/qwen3-30b.gguf --ram-gb 5

# or ask one question in the terminal
./target/release/llmfi run -m models/qwen3-30b.gguf "Why is the sky blue?"
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Write a haiku about rain"}], "max_tokens": 100}'
```

It works with the OpenAI client libraries:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
for chunk in client.chat.completions.create(model="local", stream=True,
        messages=[{"role": "user", "content": "Hello!"}]):
    print(chunk.choices[0].delta.content or "", end="")
```

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | Chat, with or without `stream` |
| `POST /v1/completions` | Raw text completion |
| `GET /v1/models` | Model name |
| `GET /stats` | Actual memory use, cache hit rate, speed |
| `GET /health` | Liveness; never needs a key |

Supported parameters: `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `presence_penalty`,
`frequency_penalty`, `stream`. Not supported: tool calls, images, `n` above 1.

### Options

| Flag | Default | |
|---|---|---|
| `--ram-gb` | 5 | Limit for the whole process, in 10^9 bytes |
| `--ctx` | 4096 | Context length. Every 1,000 tokens cost about 0.1 GB |
| `--addr` | 127.0.0.1:8080 | Use `0.0.0.0:8080` to accept other machines |
| `--api-key` | none | Require `Authorization: Bearer <key>`; also read from `LLMFI_API_KEY` |
| `--threads` | all cores | |

Set an API key before listening on anything but 127.0.0.1. The server speaks plain HTTP, so put a TLS proxy in
front of it on an untrusted network. Requests are answered one at a time; up to 32 wait in a queue.

## Supported models

GGUF files with architecture `qwen3moe` (Qwen3-30B-A3B, including Instruct-2507 and Coder) or `qwen3` (dense, must
fit in RAM), quantized as Q4_K_M, Q4_K_S, Q6_K or Q8_0. Only the two files used below have actually been run.

The dot-product kernels are hand-optimized for ARM. x86 uses portable code: correct, but slower and not benchmarked.

## Checks

```bash
cargo test --release                          # needs no model
python3 scripts/test_api.py  models/x.gguf    # API behaviour and peak memory
python3 scripts/compare.py   models/x.gguf    # against llama.cpp (needs llama-server)
```

Token ids match llama.cpp on all six test prompts. So does the most likely next token, except for one prompt on
the 30B model where two candidates are practically tied and rounding decides. With activations kept in floating point on both sides, log-probabilities agree within 0.07
(`scripts/spread.py`, 0.6B model). In normal use, 8-bit rounding shifts them by up to about 0.9, similar to the spread between
llama.cpp's own backends.
