//! Bounded cache of MoE experts, backed by the model file on SSD.
//!
//! `cap` is a hard limit: space is always freed before a load starts. Eviction picks the expert
//! with the lowest exponentially decayed use count. Plain LRU does poorly here because layers are
//! visited in a fixed cycle, so the least recent entry is often the one needed next.

use crate::buf::{AlignedBuf, PAGE};
use crate::gguf::{aligned_span, read_span};
use anyhow::{anyhow, ensure, Result};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

/// One contiguous piece of the model file.
#[derive(Clone, Copy)]
pub struct Part {
    pub offset: u64,
    pub bytes: usize,
}

struct Slot {
    buf: AlignedBuf,
    /// Where each of the three parts starts inside `buf`.
    at: [usize; 3],
}

struct Read {
    id: usize,
    fd: i32,
    start: u64,
    len: usize,
    need: usize,
    dst: *mut u8,
}
unsafe impl Send for Read {}

#[derive(Default, Clone, Copy, Debug, serde::Serialize)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: u64,
}

pub struct ExpertCache {
    parts: Vec<[Part; 3]>,
    slots: Vec<Option<Slot>>,
    resident: Vec<usize>,
    score: Vec<f32>,
    touched: Vec<u64>,
    /// See [`order`](Self::order).
    rank: Vec<f64>,
    pinned: Vec<bool>,
    used: usize,
    cap: usize,
    /// Part of `cap` currently used for something else.
    lent: usize,
    clock: u64,
    half_life: f32,
    fd: i32,
    jobs: Sender<Read>,
    done: Receiver<(usize, Result<()>)>,
    /// Reads still outstanding per expert.
    pending: Vec<u8>,
    /// A read failed, so slot contents cannot be trusted.
    failed: bool,
    pub stats: Stats,
}

/// Room for an expert wherever its parts start in the file. Equal for experts of equal format, so
/// that an evicted buffer usually fits the next expert.
fn room(p: &[Part; 3]) -> usize {
    p.iter().map(|p| p.bytes.next_multiple_of(PAGE) + PAGE).sum()
}

impl ExpertCache {
    /// `fd` must stay open for as long as the cache lives.
    pub fn new(fd: i32, parts: Vec<[Part; 3]>, cap: usize, io_threads: usize, half_life: f32) -> Self {
        let (jobs, rx) = channel::<Read>();
        let (tx, done) = channel();
        let rx = Arc::new(Mutex::new(rx));
        for i in 0..io_threads.max(1) {
            let (rx, tx) = (rx.clone(), tx.clone());
            std::thread::Builder::new()
                .name(format!("io-{i}"))
                .spawn(move || loop {
                    let job = rx.lock().unwrap().recv();
                    let Ok(j) = job else { return };
                    let r = unsafe { read_span(j.fd, j.start, j.len, j.need, j.dst) };
                    if tx.send((j.id, r)).is_err() {
                        return;
                    }
                })
                .expect("spawn I/O thread");
        }
        let n = parts.len();
        // No point in reserving more than all experts need.
        let cap = cap.min(parts.iter().map(room).sum());
        Self {
            parts,
            slots: (0..n).map(|_| None).collect(),
            resident: vec![],
            score: vec![0.0; n],
            touched: vec![0; n],
            rank: vec![f64::NEG_INFINITY; n],
            pinned: vec![false; n],
            used: 0,
            cap,
            lent: 0,
            clock: 0,
            half_life,
            fd,
            jobs,
            done,
            pending: vec![0; n],
            failed: false,
            stats: Stats::default(),
        }
    }

    pub fn largest(&self) -> usize {
        self.parts.iter().map(room).max().unwrap_or(0)
    }
    /// How many experts can safely be pinned at the same time.
    pub fn window(&self) -> usize {
        (self.cap - self.lent) / self.largest().max(1)
    }
    pub fn used(&self) -> usize {
        self.used
    }
    pub fn cap(&self) -> usize {
        self.cap
    }
    #[cfg(test)]
    pub fn pinned(&self) -> usize {
        self.pinned.iter().filter(|p| **p).count()
    }
    #[cfg(test)]
    pub fn set_cap(&mut self, cap: usize) {
        self.cap = cap;
    }
    pub fn resident(&self) -> usize {
        self.resident.len()
    }

    /// Advance time by `tokens`; recency is measured in tokens.
    pub fn tick(&mut self, tokens: usize) {
        self.clock += tokens as u64;
    }

    fn value(&self, id: usize) -> f32 {
        self.score[id] * (-((self.clock - self.touched[id]) as f32) / self.half_life).exp2()
    }

    /// Orders experts by value. As all values decay alike, it only changes when an expert is used.
    fn order(&self, id: usize) -> f64 {
        self.score[id].log2() as f64 + self.touched[id] as f64 / self.half_life as f64
    }

    /// Count uses, which decide what stays cached.
    pub fn touch(&mut self, ids: &[(usize, usize)]) {
        for &(id, uses) in ids {
            self.score[id] = self.value(id) + uses as f32;
            self.touched[id] = self.clock;
            self.rank[id] = self.order(id);
        }
    }

    /// Pin the given experts and start loading the absent ones. Returns those ready right now.
    /// The caller then takes the others from [`wait`](Self::wait) and finally calls [`release`](Self::release).
    pub fn request(&mut self, ids: &[(usize, usize)]) -> Result<Vec<usize>> {
        self.touch(ids);
        self.load(ids.iter().map(|i| i.0))?;
        Ok(ids.iter().map(|i| i.0).filter(|&id| self.is_ready(id)).collect())
    }

    /// Pin experts and start loading the absent ones, without counting this as a use.
    pub fn load(&mut self, ids: impl Iterator<Item = usize> + Clone) -> Result<()> {
        ensure!(ids.clone().count() <= self.window(), "expert cache too small for this request");
        if std::mem::take(&mut self.failed) {
            self.clear();
        }
        for id in ids.clone() {
            self.pinned[id] = true;
            if self.is_ready(id) {
                self.stats.hits += 1;
            } else {
                self.stats.misses += 1;
            }
        }
        self.start(ids)
    }

    /// Start loading experts that will probably be needed next. They stay pinned until released.
    pub fn prefetch(&mut self, ids: &[usize]) -> Result<()> {
        ids.iter().for_each(|&id| self.pinned[id] = true);
        self.start(ids.iter().copied())
    }

    fn start(&mut self, ids: impl Iterator<Item = usize>) -> Result<()> {
        for id in ids {
            if self.slots[id].is_some() {
                continue;
            }
            let size = room(&self.parts[id]);
            let mut spare = None;
            while self.used + size > self.cap - self.lent {
                let old = self.evict()?;
                spare = Some(old).filter(|b| b.len() == size);
            }
            let buf = match spare {
                Some(b) => b,
                None => AlignedBuf::new(size)?,
            };
            self.used += buf.len();
            let mut base = 0;
            let mut at = [0; 3];
            self.pending[id] = 3;
            for (k, p) in self.parts[id].iter().enumerate() {
                let (start, len, skip) = aligned_span(p.offset, p.bytes);
                at[k] = base + skip;
                self.stats.bytes_read += len as u64;
                let dst = unsafe { buf.as_ptr().add(base) };
                self.jobs
                    .send(Read { id, fd: self.fd, start, len, need: skip + p.bytes, dst })
                    .map_err(|_| anyhow!("I/O threads stopped"))?;
                base += len;
            }
            self.slots[id] = Some(Slot { buf, at });
            self.resident.push(id);
        }
        Ok(())
    }

    /// Give up `bytes` of the cache for other uses, instead of what was given up before.
    /// Nothing may be pinned.
    pub fn lend(&mut self, bytes: usize) -> Result<()> {
        self.lent = bytes.min(self.cap);
        while self.used > self.cap - self.lent {
            self.evict()?;
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    /// Block until all of these experts have arrived.
    pub fn wait_for(&mut self, ids: impl Iterator<Item = usize> + Clone) -> Result<()> {
        while ids.clone().any(|id| self.pending[id] != 0) {
            self.wait(usize::MAX)?;
        }
        Ok(())
    }

    /// After an error elsewhere: let outstanding reads end, then unpin everything.
    pub fn settle(&mut self) {
        while self.pending.iter().any(|&p| p != 0) {
            let Ok((id, r)) = self.done.recv() else { break };
            self.pending[id] -= 1;
            self.failed |= r.is_err();
        }
        self.pinned.fill(false);
    }

    fn evict(&mut self) -> Result<AlignedBuf> {
        let (i, _) = self
            .resident
            .iter()
            .enumerate()
            .filter(|(_, &id)| !self.pinned[id] && self.pending[id] == 0)
            .map(|(i, &id)| (i, self.rank[id]))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or_else(|| anyhow!("expert cache too small"))?;
        let id = self.resident.swap_remove(i);
        let buf = self.slots[id].take().unwrap().buf;
        self.used -= buf.len();
        Ok(buf)
    }

    /// Block until at least one of `left` outstanding experts has arrived.
    pub fn wait(&mut self, left: usize) -> Result<Vec<usize>> {
        let mut out = vec![];
        let mut failed = None;
        while out.is_empty() && failed.is_none() {
            let (id, r) = self.done.recv()?;
            self.finish(id, r, &mut out, &mut failed);
        }
        while out.len() < left && failed.is_none() {
            let Ok((id, r)) = self.done.try_recv() else { break };
            self.finish(id, r, &mut out, &mut failed);
        }
        let Some(e) = failed else { return Ok(out) };
        // Wait for outstanding reads. The buffers stay until the next request, since the GPU may
        // still be working on experts that did arrive.
        while self.pending.iter().any(|&p| p != 0) {
            let (id, _) = self.done.recv()?;
            self.pending[id] -= 1;
        }
        self.failed = true;
        Err(e)
    }

    fn finish(&mut self, id: usize, r: Result<()>, out: &mut Vec<usize>, failed: &mut Option<anyhow::Error>) {
        self.pending[id] -= 1;
        if let Err(e) = r {
            failed.get_or_insert(e);
        } else if self.pending[id] == 0 {
            out.push(id);
        }
    }

    /// Drop everything.
    fn clear(&mut self) {
        self.slots.iter_mut().for_each(|s| *s = None);
        self.resident.clear();
        self.pinned.fill(false);
        self.used = 0;
    }

    pub fn release(&mut self, ids: impl Iterator<Item = usize>) {
        ids.for_each(|id| self.pinned[id] = false);
    }

    /// In memory or being loaded.
    pub fn has(&self, id: usize) -> bool {
        self.slots[id].is_some()
    }

    pub fn is_ready(&self, id: usize) -> bool {
        self.slots[id].is_some() && self.pending[id] == 0
    }

    /// Bytes of part `k` of an expert that `request` or `wait` reported as ready.
    pub fn part(&self, id: usize, k: usize) -> &[u8] {
        assert_eq!(self.pending[id], 0);
        let s = self.slots[id].as_ref().expect("expert not resident");
        &s.buf.bytes()[s.at[k]..s.at[k] + self.parts[id][k].bytes]
    }

    /// The memory of a ready expert and where its three parts start.
    #[cfg(target_os = "macos")]
    pub fn buffer(&self, id: usize) -> (&AlignedBuf, [usize; 3]) {
        assert_eq!(self.pending[id], 0);
        let s = self.slots[id].as_ref().expect("expert not resident");
        (&s.buf, s.at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    #[test]
    fn stays_under_cap_and_returns_the_right_bytes() {
        let n = 40;
        let bytes = 5000;
        let path = std::env::temp_dir().join(format!("llmfi-cache-{}", std::process::id()));
        let data: Vec<u8> = (0..n * 3 * bytes).map(|i| (i / bytes) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let part = |i: usize| Part { offset: (i * bytes) as u64, bytes };
        let parts = (0..n).map(|e| [part(e * 3), part(e * 3 + 1), part(e * 3 + 2)]).collect();
        let cap = 6 * 3 * 2 * PAGE;
        let mut c = ExpertCache::new(f.as_raw_fd(), parts, cap, 4, 8.0);
        for round in 0..300usize {
            c.tick(1);
            let ids: Vec<_> = (0..4).map(|k| ((round * 7 + k * 11) % n, 1)).collect();
            let mut seen = c.request(&ids).unwrap();
            assert!(c.used() <= cap);
            while seen.len() < ids.len() {
                let more = c.wait(ids.len() - seen.len()).unwrap();
                seen.extend(more);
            }
            for &(id, _) in &ids {
                for k in 0..3 {
                    assert!(c.part(id, k).iter().all(|&b| b as usize == id * 3 + k));
                }
            }
            c.release(ids.iter().map(|i| i.0));
        }
        assert!(c.stats.misses > 0 && c.stats.hits > 0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn read_errors_are_reported_and_recoverable() {
        let path = std::env::temp_dir().join(format!("llmfi-err-{}", std::process::id()));
        std::fs::write(&path, vec![7u8; 100]).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let ok = Part { offset: 0, bytes: 100 };
        let bad = Part { offset: 1 << 30, bytes: 100 };
        let mut c = ExpertCache::new(f.as_raw_fd(), vec![[ok; 3], [ok, bad, ok]], 1 << 20, 2, 8.0);
        assert!(c.request(&[(1, 1)]).unwrap().is_empty());
        assert!(c.wait(1).is_err());
        c.request(&[(0, 1)]).unwrap();
        assert_eq!(c.resident(), 1, "the failed expert should be gone");
        assert_eq!(c.wait(1).unwrap(), vec![0]);
        assert_eq!(c.part(0, 2)[99], 7);
        std::fs::remove_file(path).unwrap();
    }
}
