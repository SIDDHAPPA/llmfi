#!/bin/bash
# Compare settings on one fixed greedy prompt. usage: sweep.sh model.gguf
for args in "--half-life 8" "--half-life 32" "--half-life 128" "--half-life 512" "--threads 4" "--io-threads 16"; do
  printf '%-18s ' "$args"
  target/release/llmfi run -m "$1" $args -n 80 --temperature 0 \
    "Write a Python function that merges two sorted lists, then explain it." 2>&1 >/dev/null | grep '^prompt'
done
