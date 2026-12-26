//! Text generation: several requests at a time, prompt-prefix reuse, sampling, stop handling and UTF-8 safe streaming.

use crate::cache::Stats;
use crate::model::Model;
use crate::tokenizer::Tokenizer;
use anyhow::{ensure, Result};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc::UnboundedSender;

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

/// What a request's owner hears about it.
#[derive(Debug)]
pub enum Update {
    Text(String),
    Done(Finish, Timing),
    Failed(String),
}

/// A request. Dropping the receiver of `tx` cancels it.
pub struct Job {
    pub prompt: Vec<u32>,
    pub params: Params,
    pub tx: UnboundedSender<Update>,
}

/// A conversation whose keys and values are kept for the next message.
#[derive(Default)]
struct Session {
    /// Tokens whose keys and values are currently stored.
    tokens: Vec<u32>,
    /// Tokens that the running request may still grow to. Zero when idle.
    reserved: usize,
    last_used: u64,
}

struct Running {
    job: Job,
    session: usize,
    /// Token to feed next; `None` while the prompt is being read.
    next: Option<u32>,
    max: usize,
    sampler: Sampler,
    text: Streamer,
    t: Timing,
    start: Instant,
    before: (Stats, u64),
}

/// Prompt tokens read at once while others are writing, and tokens they write before the next part.
const PART: usize = 1024;
const TURNS: usize = 8;

pub struct Engine {
    pub model: Model,
    pub tok: Arc<Tokenizer>,
    sessions: Vec<Session>,
    waiting: VecDeque<Job>,
    running: Vec<Running>,
    turns: usize,
    clock: u64,
    /// The request that finished last.
    pub last: Option<Timing>,
}

impl Engine {
    pub fn new(model: Model, tok: Arc<Tokenizer>) -> Self {
        let sessions = (0..model.sessions()).map(|_| Session::default()).collect();
        Self { model, tok, sessions, waiting: VecDeque::new(), running: vec![], turns: 0, clock: 0, last: None }
    }

    pub fn submit(&mut self, job: Job) {
        self.waiting.push_back(job);
    }
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }
    pub fn running(&self) -> usize {
        self.running.len()
    }

    /// Do a small piece of work for the submitted requests. Errors go to the requests concerned.
    pub fn step(&mut self) {
        for i in (0..self.running.len()).rev() {
            if self.running[i].job.tx.is_closed() {
                self.end(i, Finish::Cancelled);
            }
        }
        self.waiting.retain(|j| !j.tx.is_closed());
        while self.running.len() < self.sessions.len() {
            let Some(job) = self.waiting.pop_front() else { break };
            if job.prompt.is_empty() || job.prompt.len() >= self.model.ctx() {
                let _ = job.tx.send(Update::Failed("the prompt is empty or does not fit the context".into()));
                continue;
            }
            match self.place(&job.prompt, job.params.max_tokens) {
                Ok(Some((session, same, max))) => self.begin(job, session, same, max),
                Ok(None) => {
                    self.waiting.push_front(job);
                    break;
                }
                Err(e) => _ = job.tx.send(Update::Failed(format!("{e:#}"))),
            }
        }
        let reading = self.running.iter().position(|r| r.next.is_none());
        let writing = self.running.iter().any(|r| r.next.is_some());
        match reading {
            Some(i) if !writing || self.turns == 0 => {
                self.turns = TURNS;
                self.read(i, if writing { PART } else { usize::MAX });
            }
            _ if writing => {
                self.turns = self.turns.saturating_sub(1);
                self.write();
            }
            _ => {}
        }
    }

    /// Find a session and RAM for a prompt: (session, tokens it already holds, most tokens to write).
    /// `None` means that a running request has to finish first.
    fn place(&mut self, prompt: &[u32], max: usize) -> Result<Option<(usize, usize, usize)>> {
        let max = max.min(self.model.ctx() - prompt.len());
        // The last token always has to run, since its logits are needed.
        let useful = &prompt[..prompt.len() - 1];
        let same: Vec<usize> =
            self.sessions.iter().map(|s| s.tokens.iter().zip(useful).take_while(|(a, b)| a == b).count()).collect();
        let idle: Vec<usize> = (0..same.len()).filter(|&i| self.sessions[i].reserved == 0).collect();
        // Go on in a session if this continues it, or asks for its last answer again.
        let own = |&i: &usize| same[i] > 0 && (same[i] == useful.len() || 2 * same[i] >= self.sessions[i].tokens.len());
        let own = idle.iter().copied().filter(own).max_by_key(|&i| same[i]);
        // Otherwise take the one that is empty or was used the longest ago, and copy a beginning that it
        // shares with another, such as a system prompt.
        let oldest = idle.iter().copied().min_by_key(|&i| (!self.sessions[i].tokens.is_empty(), self.sessions[i].last_used));
        let Some(mut to) = own.or(oldest) else { return Ok(None) };
        let from = (0..same.len()).max_by_key(|&i| (same[i], i == to)).unwrap();

        let limit = self.model.kv_limit();
        let used = |i: usize| self.model.kv_used(i).max(self.model.kv_bytes(self.sessions[i].reserved));
        let busy: usize = (0..same.len()).filter(|i| !idle.contains(i)).map(used).sum();
        // Conversations to forget, the oldest first, until there is room.
        let plan = |to: usize| {
            let own = used(to).max(self.model.kv_bytes(prompt.len() + max));
            let mut others: Vec<usize> = idle.iter().copied().filter(|&i| i != to).collect();
            others.sort_by_key(|&i| (i == from, self.sessions[i].last_used));
            let mut total = busy + own + others.iter().map(|&i| used(i)).sum::<usize>();
            others.retain(|&i| {
                let forget = total > limit;
                total -= if forget { used(i) } else { 0 };
                forget
            });
            (total <= limit).then_some(others)
        };
        let Some(mut forget) = plan(to) else { return Ok(None) };
        if forget.contains(&from) {
            to = from;
            let Some(f) = plan(to) else { return Ok(None) };
            forget = f;
        }
        for i in forget {
            self.sessions[i].tokens.clear();
            self.model.forget(i)?;
        }
        if from != to && same[from] > same[to] {
            self.model.copy(from, to, same[from]);
            self.sessions[to].tokens = prompt[..same[from]].to_vec();
        }
        Ok(Some((to, same[from], max)))
    }

    fn begin(&mut self, job: Job, session: usize, same: usize, max: usize) {
        let s = &mut self.sessions[session];
        s.tokens.truncate(same);
        s.reserved = job.prompt.len() + max;
        self.running.push(Running {
            session,
            next: None,
            max,
            sampler: Sampler { rng: job.params.seed, counts: HashMap::new() },
            text: Streamer { buf: vec![], stop: job.params.stop.clone() },
            t: Timing { prompt_tokens: job.prompt.len(), cached_tokens: same, ..Default::default() },
            start: Instant::now(),
            before: (self.model.cache.stats, self.model.skipped),
            job,
        });
    }

    /// Read the next part of a prompt, and pick the first token after its end.
    fn read(&mut self, i: usize, most: usize) {
        let r = &self.running[i];
        let done = self.sessions[r.session].tokens.len();
        let to = r.job.prompt.len().min(done + most.min(self.model.good_batch()));
        let last = to == r.job.prompt.len();
        match self.model.forward(r.session, &r.job.prompt[done..to], done, last) {
            Err(e) => self.fail(i, &e),
            Ok(mut logits) => {
                self.sessions[r.session].tokens.extend(&r.job.prompt[done..to]);
                if last {
                    let r = &mut self.running[i];
                    r.t.prompt_seconds = r.start.elapsed().as_secs_f64();
                    r.start = Instant::now();
                    let end = if r.max == 0 { Some(Finish::Length) } else { self.pick(i, &mut logits) };
                    if let Some(f) = end {
                        self.end(i, f);
                    }
                }
            }
        }
    }

    /// One token for everyone who is writing.
    fn write(&mut self) {
        let who: Vec<usize> = (0..self.running.len()).filter(|&i| self.running[i].next.is_some()).collect();
        let row = |&i: &usize| {
            let r = &self.running[i];
            (r.session, r.next.unwrap(), self.sessions[r.session].tokens.len())
        };
        let rows: Vec<_> = who.iter().map(row).collect();
        let result = self.model.forward_each(&rows);
        // Backwards, since requests that end are removed.
        for (k, &i) in who.iter().enumerate().rev() {
            match &result {
                Err(e) => self.fail(i, e),
                Ok(logits) => {
                    self.sessions[rows[k].0].tokens.push(rows[k].1);
                    let vocab = logits.len() / rows.len();
                    if let Some(f) = self.pick(i, &mut logits[k * vocab..][..vocab].to_vec()) {
                        self.end(i, f);
                    }
                }
            }
        }
    }

    /// Choose a request's next token and pass on its text. Returns why it ended, if it did.
    fn pick(&mut self, i: usize, logits: &mut [f32]) -> Option<Finish> {
        let r = &mut self.running[i];
        let id = r.sampler.pick(logits, &r.job.params);
        r.t.completion_tokens += 1;
        if self.tok.stop_ids.contains(&id) {
            return Some(Finish::Stop);
        }
        let (out, stopped) = r.text.push(self.tok.bytes(id));
        if !out.is_empty() && r.job.tx.send(Update::Text(out)).is_err() {
            return Some(Finish::Cancelled);
        }
        if stopped {
            r.text.buf.clear();
            return Some(Finish::Stop);
        }
        r.next = Some(id);
        (r.t.completion_tokens >= r.max).then_some(Finish::Length)
    }

    fn end(&mut self, i: usize, finish: Finish) {
        let mut r = self.running.remove(i);
        self.release(r.session);
        let rest = r.text.finish();
        if !rest.is_empty() {
            let _ = r.job.tx.send(Update::Text(rest));
        }
        let t = &mut r.t;
        if t.completion_tokens > 0 {
            t.generation_seconds = r.start.elapsed().as_secs_f64();
            t.tokens_per_second = t.completion_tokens as f64 / t.generation_seconds.max(1e-9);
        }
        // Counted over the request's lifetime, so these include what ran at the same time.
        let (s, before) = (self.model.cache.stats, r.before.0);
        let (h, m, left_out) = (s.hits - before.hits, s.misses - before.misses, self.model.skipped - r.before.1);
        t.expert_hit_rate = h as f64 / (h + m).max(1) as f64;
        t.experts_skipped = left_out as f64 / (h + m + left_out).max(1) as f64;
        t.gb_read = (s.bytes_read - before.bytes_read) as f64 / 1e9;
        self.last = Some(r.t);
        let _ = r.job.tx.send(Update::Done(finish, r.t));
    }

    fn fail(&mut self, i: usize, e: &anyhow::Error) {
        eprintln!("generation failed: {e:#}");
        let r = self.running.remove(i);
        self.release(r.session);
        let _ = r.job.tx.send(Update::Failed("generation failed; see the server log".into()));
    }

    fn release(&mut self, session: usize) {
        self.clock += 1;
        self.sessions[session].reserved = 0;
        self.sessions[session].last_used = self.clock;
    }

    /// Logits after the last token of a prompt. For checks; not to be mixed with requests.
    pub fn logits(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        ensure!(!prompt.is_empty() && prompt.len() < self.model.ctx(), "the prompt is empty or does not fit the context");
        self.sessions[0].tokens.clear();
        let (mut out, mut pos) = (vec![], 0);
        for c in prompt.chunks(self.model.max_batch()) {
            pos += c.len();
            out = self.model.forward(0, c, pos - c.len(), pos == prompt.len())?;
        }
        Ok(out)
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
struct Streamer {
    buf: Vec<u8>,
    stop: Vec<String>,
}

impl Streamer {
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
        let mut s = Streamer { buf: vec![], stop };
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
