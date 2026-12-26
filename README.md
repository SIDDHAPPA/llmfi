# llmfi

Run a **30-billion-parameter LLM in under 5 GB of RAM** and call it through an OpenAI-compatible API.
Written in Rust, no Python needed at run time. On Apple silicon the GPU reads long prompts; everything else runs on
the CPU, and so does all of it on other machines.

Measured on a MacBook with an Apple M5 and 24 GB of RAM, using Qwen3-30B-A3B-Instruct-2507 (Q4_K_M, 18.6 GB file):

| `--ram-gb` | Peak memory | Generation speed |
|---|---|---|
| 5 (default), short chat | 4.85 GB | 14 tokens/s |
| 5, 400-token answer | 4.80 GB | 13–17 tokens/s |
| 5, after a 3,700-token prompt | 4.87 GB | 9 tokens/s |
| 3, short chat | 2.80 GB | 9–11 tokens/s |

Expect less on a hot or busy machine: a 500-token answer right after several heavy runs averaged 9 tokens/s.

Time to read a prompt before the first word, on the same Mac with `--ram-gb 5`:

| Prompt | CPU (`--no-gpu`) | GPU (default) |
|---|---|---|
| 1,761 tokens | 28.5 s | 5–7 s |
| 3,676 tokens | 79 s | 11–15 s |

The GPU slows down when the laptop is hot, hence the ranges. With `--ram-gb 3` the times are about the same. Follow-up
messages in a chat only process the new text.

### 3-bit files for less RAM

A Q3_K_M file is 14.7 GB instead of 18.6 GB, so less has to come from the SSD. Same prompt, 80 tokens, two runs
each, with pauses in between so that the laptop stays cool:

| `--ram-gb` | 4-bit (Q4_K_M) | 3-bit (Q3_K_M) |
|---|---|---|
| 3 | 8.8–11.2 tokens/s | 15.4–16.0 tokens/s |
| 5 | not run with this prompt | 13.8–17.2 tokens/s |

Answers get slightly worse with 3 bits, so prefer 4-bit unless RAM is very tight. To use it, replace `Q4_K_M` with
`Q3_K_M` in the download link below. These numbers come from a Q3_K_M file converted locally from the 4-bit one with
`llama-quantize`; the published file has the same size but was not run.

### Fast mode

`--fast` writes about 1.3–1.6 times faster, but no longer exactly what the model would say. While writing, it skips
experts that are not in RAM and that the router gives a weight below 0.1. It is off by default. 4-bit file, two runs each:

| `--ram-gb` | Answer | Exact | `--fast` |
|---|---|---|---|
| 5 | 80 tokens | 12–14 tokens/s | 16–22 tokens/s |
| 5 | 250 tokens | 13–16 tokens/s | 17–21 tokens/s |
| 3 | 80 tokens | 10 tokens/s | 16 tokens/s |
| 3 | 250 tokens | 11 tokens/s | 14–15 tokens/s |

The cost, measured by reading two short texts (731 tokens of English, 427 of Python) and comparing with the exact
4-bit model. Perplexity says how surprised the model is by the real text, so lower is better:

| | Perplexity | Same most likely token |
|---|---|---|
| `--fast`, 5 GB | +2 to +5% | 94–96% |
| `--fast`, 3 GB | +5 to +6% | 92–95% |
| 3-bit file, exact | +2 to +11% | 90–93% |

That is a small sample; measure your own texts with `scripts/quality.py`. `--fast=0.05` skips less and `--fast=0.125`
more. What is skipped depends on what is cached, so the same question can get a different answer after other requests,
even at temperature 0. Prompts are read exactly, except when only one token of the prompt is new.

## How it fits

A 4-bit 30B model is 18.6 GB, so it cannot all be in 5 GB of RAM. But this is a *Mixture-of-Experts* model:
each layer has 128 "experts" and a token uses only 8 of them.

- **In RAM:** attention, routers and output layer (0.8 GB), and the KV cache, which grows with the conversation up to
  0.4 GB, or more with [several chats](#several-chats-at-once).
- **On SSD:** the 6,144 experts (17.6 GB), read straight from the GGUF file when a token needs them.
- **Expert cache:** the rest of the budget (up to 3.8 GB) keeps recently and frequently used experts. In short chats
  about 60–70% of lookups are served from it.
- **Loading ahead:** while a layer computes, the experts that the next layer will probably need are already being read.
  A wrong guess only costs time; the output is the same.

Prompts of 32 tokens or more go to the GPU on Apple silicon, except with Q8_0 files. It should work
from the M1 on, but only an M5 was tested. CPU and GPU share
memory, so experts are used where the SSD read put them. Up to 4,096 tokens are processed in one pass, which reads each
expert once, and the next layer's experts load while the current layer is computed. The working memory for this
(up to 0.4 GB) is borrowed from the expert cache and returned afterwards.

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

### Chat in the browser

While the server runs, open <http://127.0.0.1:8080>. The page is built in, so there is nothing else to install. Enter
sends, Shift+Enter starts a new line. The chat is kept until you close the tab. When it gets too long for the model,
the oldest messages are forgotten. If the server has an API key, the page asks for it.

### Call it from a program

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

### Tool calling

Give the model functions that it may call, in the usual OpenAI format. It answers with `tool_calls`; your program
runs them and sends the results back as messages with the role `tool`.

```python
import json
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
messages = [{"role": "user", "content": "What is the weather in Pune?"}]
reply = client.chat.completions.create(model="local", messages=messages, tools=tools).choices[0].message
messages.append(reply)
for call in reply.tool_calls or []:
    print(call.function.name, json.loads(call.function.arguments))       # get_weather {'city': 'Pune'}
    messages.append({"role": "tool", "tool_call_id": call.id, "content": "31 degrees, sunny"})
print(client.chat.completions.create(model="local", messages=messages, tools=tools).choices[0].message.content)
```

`tool_choice` (`auto`, `none`, `required` or one function), several calls in one answer and streaming work too. A
streamed call arrives in one piece. Arguments are not checked against your schema, so check them before
use. Coding assistants send long instructions: start the server with a larger `--ctx`, for example 16384, which needs
more RAM for the conversation (see `--ctx` below).

### Several chats at once

The server keeps up to four conversations (`--sessions`) and answers up to four requests at the same time. Each
conversation keeps its place, so switching between them does not read the old text again, and a beginning they share,
such as the same instructions, is read only once.

All of this stays within `--ram-gb`. One conversation can always use the full `--ctx`; together they get up to half
of the RAM that experts otherwise use. When that is full, the conversation that was unused the longest is dropped from
memory (it is read again if you return to it), and new requests wait until there is room. Set `max_tokens` to
let more requests run together, because room for the longest possible answer is set aside.

Requests share the speed; they do not add to it much, because different texts need different experts from the SSD.
4-bit 30B file, `--ram-gb 5`, 60-token answers including reading the short prompts, two runs each:

| Requests at once | All together | Each while writing |
|---|---|---|
| 1 | 14–18 tokens/s | 19–21 tokens/s |
| 2 | 16–18 tokens/s | 9–12 tokens/s |
| 4 | about 14 tokens/s | about 4 tokens/s |

Without `--fast`, three requests at once got exactly the answers they get alone (short prompts, temperature 0). Long
prompts are read in smaller parts while others write, so rounding may differ slightly there.

| Endpoint | |
|---|---|
| `GET /` | Chat page; needs no key itself |
| `POST /v1/chat/completions` | Chat, with or without `stream` |
| `POST /v1/completions` | Raw text completion |
| `GET /v1/models` | Model name |
| `GET /stats` | Actual memory use, cache hit rate, speed |
| `GET /health` | Liveness; never needs a key |

Supported parameters: `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `presence_penalty`,
`frequency_penalty`, `stream`, `tools`, `tool_choice`, `parallel_tool_calls`. Not supported: images, `n` above 1,
`response_format`.

### Options

| Flag | Default | |
|---|---|---|
| `--ram-gb` | 5 | Limit for the whole process, in 10^9 bytes |
| `--ctx` | 4096 | Context length. Every 1,000 tokens cost about 0.1 GB |
| `--sessions` | 4 | Conversations kept in RAM and requests answered at once, 1 to 16 |
| `--addr` | 127.0.0.1:8080 | Use `0.0.0.0:8080` to accept other machines |
| `--api-key` | none | Require `Authorization: Bearer <key>`; also read from `LLMFI_API_KEY` |
| `--fast` | off | Write faster but less exactly, see [fast mode](#fast-mode) |
| `--threads` | all cores | |
| `--no-gpu` | off | Read prompts on the CPU too |

Set an API key before listening on anything but 127.0.0.1. The server speaks plain HTTP, so put a TLS proxy in
front of it on an untrusted network. Up to 32 more requests
wait in a queue.

## Supported models

GGUF files with architecture `qwen3moe` (Qwen3-30B-A3B, including Instruct-2507 and Coder) or `qwen3` (dense, must
fit in RAM), quantized with Q3_K, Q4_K, Q5_K, Q6_K or Q8_0 tensors. Only Q4_K_M and Q3_K_M files of
Qwen3-30B-A3B-Instruct-2507 and Qwen3-0.6B have actually been run.

The dot-product kernels are hand-optimized for ARM, except Q5_K and Q8_0. x86 uses portable code: correct, but slower and not benchmarked.

## Checks

```bash
cargo test --release                          # needs no model
python3 scripts/test_api.py  models/x.gguf    # API behaviour and peak memory
python3 scripts/compare.py   models/x.gguf    # against llama.cpp (needs llama-server)
python3 scripts/parallel.py  models/x.gguf    # speed with several requests at once
```

For both formats, token ids match llama.cpp on all seven test prompts and, for chats with and without tools, on three more. So does the most likely next token, except for one prompt on
the 4-bit 30B model where two candidates are practically tied and rounding decides. With activations kept in floating point on both sides, log-probabilities agree within 0.07
(`scripts/spread.py`, 0.6B model). In normal use, 8-bit rounding shifts them by up to about 0.9, similar to the spread between
llama.cpp's own backends.

## License

[MIT](LICENSE)
