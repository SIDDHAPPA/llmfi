//! Text generation: prompt-prefix reuse, sampling, stop handling and UTF-8 safe streaming.

use crate::model::Model;
use crate::tokenizer::Tokenizer;
use anyhow::{ensure, Result};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Params {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
    pub stop: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct Timing {
    pub prompt_tokens: usize,
    /// Prompt tokens skipped because they were still in the KV cache.
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub prompt_seconds: f64,
    pub generation_seconds: f64,
    pub tokens_per_second: f64,
    pub expert_hit_rate: f64,
    /// Share of expert uses left out by `--fast`.
    pub experts_skipped: f64,
    pub gb_read: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Finish {
    Stop,
    Length,
    Cancelled,
}

pub struct Engine {
    pub model: Model,
    pub tok: Arc<Tokenizer>,
    /// Tokens whose keys and values are currently stored.
    cached: Vec<u32>,
}

impl Engine {
    pub fn new(model: Model, tok: Arc<Tokenizer>) -> Self {
        Self { model, tok, cached: vec![] }
    }

    fn feed(&mut self, tokens: &[u32], logits: bool) -> Result<Vec<f32>> {
        let out = self.model.forward(tokens, self.cached.len(), logits)?;
        self.cached.extend(tokens);
        Ok(out)
    }

    /// Process a prompt and return the logits after its last token. `None` if cancelled.
    pub fn prompt(&mut self, prompt: &[u32], alive: &dyn Fn() -> bool) -> Result<Option<(Vec<f32>, usize)>> {
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(prompt.len() < self.model.ctx(), "prompt does not fit the context");
        // The last token always has to run, since its logits are needed.
        let same = self.cached.iter().zip(&prompt[..prompt.len() - 1]).take_while(|(a, b)| a == b).count();
        self.cached.truncate(same);
        let mut logits = vec![];
        let chunks = prompt[same..].chunks(self.model.max_batch());
        let last = chunks.len() - 1;
        for (i, c) in chunks.enumerate() {
            if !alive() {
                return Ok(None);
            }
            logits = self.feed(c, i == last)?;
        }
        Ok(Some((logits, same)))
    }

    /// Generate, passing text to `emit`. Generation ends early when `emit` returns false.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        p: &Params,
        alive: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<(Finish, Timing)> {
        let (before, skipped) = (self.model.cache.stats, self.model.skipped);
        let start = Instant::now();
        let mut t = Timing { prompt_tokens: prompt.len(), ..Default::default() };
        let Some((mut logits, same)) = self.prompt(prompt, alive)? else { return Ok((Finish::Cancelled, t)) };
        t.cached_tokens = same;
        t.prompt_seconds = start.elapsed().as_secs_f64();

        let gen = Instant::now();
        let max = p.max_tokens.min(self.model.ctx() - prompt.len());
        let mut sampler = Sampler { rng: p.seed, counts: HashMap::new() };
        let mut text = Streamer { buf: vec![], stop: &p.stop };
        let tok = self.tok.clone();
        let mut finish = Finish::Length;
        while t.completion_tokens < max {
            let id = sampler.pick(&mut logits, p);
            t.completion_tokens += 1;
            if tok.stop_ids.contains(&id) {
                finish = Finish::Stop;
                break;
            }
            let (out, stopped) = text.push(tok.bytes(id));
            if !out.is_empty() && !emit(&out) || !alive() {
                finish = Finish::Cancelled;
                break;
            }
            if stopped {
                finish = Finish::Stop;
                text.buf.clear();
                break;
            }
            if t.completion_tokens < max {
                logits = self.feed(&[id], true)?;
            }
        }
        let rest = text.finish();
        if finish != Finish::Cancelled && !rest.is_empty() {
            emit(&rest);
        }
        t.generation_seconds = gen.elapsed().as_secs_f64();
        t.tokens_per_second = t.completion_tokens as f64 / t.generation_seconds.max(1e-9);
        let s = self.model.cache.stats;
        let (h, m) = (s.hits - before.hits, s.misses - before.misses);
        t.expert_hit_rate = h as f64 / (h + m).max(1) as f64;
        let left_out = self.model.skipped - skipped;
        t.experts_skipped = left_out as f64 / (h + m + left_out).max(1) as f64;
        t.gb_read = (s.bytes_read - before.bytes_read) as f64 / 1e9;
        Ok((finish, t))
    }
}

struct Sampler {
    rng: u64,
    counts: HashMap<u32, u32>,
}

impl Sampler {
    /// SplitMix64, uniform in [0, 1).
    fn uniform(&mut self) -> f32 {
        self.rng = self.rng.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    fn pick(&mut self, logits: &mut [f32], p: &Params) -> u32 {
        for (&id, &n) in &self.counts {
            logits[id as usize] -= p.presence_penalty + p.frequency_penalty * n as f32;
        }
        let id = self.choose(logits, p);
        *self.counts.entry(id).or_default() += 1;
        id
    }

    fn choose(&mut self, logits: &[f32], p: &Params) -> u32 {
        let desc = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
        if p.temperature <= 0.0 || p.top_k == 1 {
            return (0..logits.len() as u32).min_by(desc).unwrap();
        }
        let mut ids: Vec<u32> = (0..logits.len() as u32).collect();
        if p.top_k > 0 && p.top_k < ids.len() {
            ids.select_nth_unstable_by(p.top_k - 1, desc);
            ids.truncate(p.top_k);
        }
        ids.sort_unstable_by(desc);
        let max = logits[ids[0] as usize];
        let mut probs: Vec<f32> = ids.iter().map(|&i| ((logits[i as usize] - max) / p.temperature).exp()).collect();
        let total: f32 = probs.iter().sum();
        let mut mass = 0.0;
        let keep = probs.iter().position(|q| {
            mass += q / total;
            mass >= p.top_p
        });
        probs.truncate(keep.map_or(probs.len(), |k| k + 1));
        let mut r = self.uniform() * probs.iter().sum::<f32>();
        for (i, q) in probs.iter().enumerate() {
            r -= q;
            if r < 0.0 {
                return ids[i];
            }
        }
        ids[probs.len() - 1]
    }
}

/// Holds back incomplete UTF-8 and text that may turn out to be the start of a stop string.
struct Streamer<'a> {
    buf: Vec<u8>,
    stop: &'a [String],
}

impl Streamer<'_> {
    fn push(&mut self, bytes: &[u8]) -> (String, bool) {
        self.buf.extend(bytes);
        let find = |s: &String| self.buf.windows(s.len()).position(|w| w == s.as_bytes());
        if let Some(at) = self.stop.iter().filter_map(find).min() {
            return (String::from_utf8_lossy(&self.buf[..at]).into_owned(), true);
        }
        let partial = |s: &String| {
            (1..s.len().min(self.buf.len() + 1)).rev().find(|&n| self.buf.ends_with(&s.as_bytes()[..n])).unwrap_or(0)
        };
        let hold = self.stop.iter().map(partial).max().unwrap_or(0);
        let ready = self.buf.len() - hold;
        let cut = match std::str::from_utf8(&self.buf[..ready]) {
            Ok(_) => ready,
            // `error_len` is None when the text merely ends in the middle of a character.
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => ready,
        };
        let out = String::from_utf8_lossy(&self.buf[..cut]).into_owned();
        self.buf.drain(..cut);
        (out, false)
    }
    fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.buf)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_respects_stops_and_utf8() {
        let stop = vec!["END".to_string()];
        let mut s = Streamer { buf: vec![], stop: &stop };
        assert_eq!(s.push(b"hi E"), ("hi ".into(), false));
        assert_eq!(s.push(b"N"), ("".into(), false));
        assert_eq!(s.push(b"x"), ("ENx".into(), false));
        assert_eq!(s.push(&[0xE0, 0xA4]), ("".into(), false));
        assert_eq!(s.push(&[0xB9]), ("ह".into(), false));
        assert_eq!(s.push(b"ok END more"), ("ok ".into(), true));
    }

    #[test]
    fn sampling_follows_parameters() {
        let mut p = Params {
            max_tokens: 1, temperature: 0.0, top_p: 1.0, top_k: 0,
            presence_penalty: 0.0, frequency_penalty: 0.0, seed: 1, stop: vec![],
        };
        let mut s = Sampler { rng: 1, counts: HashMap::new() };
        let logits = [0.0, 3.0, 2.9, -5.0];
        assert_eq!(s.choose(&logits, &p), 1);
        p.temperature = 1.0;
        p.top_k = 2;
        let mut n = [0; 4];
        (0..4000).for_each(|_| n[s.choose(&logits, &p) as usize] += 1);
        assert!(n[0] == 0 && n[3] == 0 && n[1] > n[2] && n[2] > 1700, "{n:?}");
        p.top_p = 0.1;
        assert!((0..100).all(|_| s.choose(&logits, &p) == 1));
        p.temperature = 0.0;
        p.presence_penalty = 1.0;
        s.counts.insert(1, 1);
        assert_eq!(s.pick(&mut logits.clone(), &p), 2);
    }
}
