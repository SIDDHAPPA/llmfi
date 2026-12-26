//! A small fork-join thread pool with dynamic scheduling.
//!
//! One token takes several hundred short parallel sections, so workers spin briefly between
//! them before sleeping. Tasks are claimed one at a time, which balances fast and slow cores.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    epoch: AtomicU64,
    job: Mutex<Option<SendJob>>,
    wake: Condvar,
    next: AtomicUsize,
    total: AtomicUsize,
    busy: AtomicUsize,
}

#[derive(Clone, Copy)]
struct SendJob(Job);
unsafe impl Send for SendJob {}

pub struct Pool {
    shared: Arc<Shared>,
    workers: usize,
}

const SPINS: u32 = 20_000;

impl Pool {
    pub fn new(threads: usize) -> Self {
        let workers = threads.max(1) - 1;
        let shared = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            job: Mutex::new(None),
            wake: Condvar::new(),
            next: AtomicUsize::new(0),
            total: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
        });
        for i in 0..workers {
            let s = shared.clone();
            std::thread::Builder::new()
                .name(format!("compute-{i}"))
                .spawn(move || worker(&s))
                .expect("spawn compute thread");
        }
        Self { shared, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers + 1
    }

    /// Call `f(0..n)` across the pool and return when all calls are done.
    /// `&mut self` rules out nested or concurrent sections.
    pub fn run<'a>(&mut self, n: usize, f: impl Fn(usize) + Sync + 'a) {
        if n <= 1 || self.workers == 0 {
            (0..n).for_each(f);
            return;
        }
        let s = &*self.shared;
        let job: *const (dyn Fn(usize) + Sync + 'a) = &f;
        // Lifetime erasure is sound: `busy` reaches zero before `f` goes out of scope.
        let job: Job = unsafe { std::mem::transmute(job) };
        {
            let mut slot = s.job.lock().unwrap();
            *slot = Some(SendJob(job));
            s.next.store(0, Relaxed);
            s.total.store(n, Relaxed);
            s.busy.store(self.workers, Relaxed);
            s.epoch.fetch_add(1, Release);
            s.wake.notify_all();
        }
        drain(s, &f);
        let mut spins = 0u32;
        while s.busy.load(Acquire) != 0 {
            spins += 1;
            if spins < SPINS { std::hint::spin_loop() } else { std::thread::yield_now() }
        }
    }
}

fn drain(s: &Shared, f: &(dyn Fn(usize) + Sync)) {
    let n = s.total.load(Relaxed);
    loop {
        let i = s.next.fetch_add(1, Relaxed);
        if i >= n {
            return;
        }
        f(i);
    }
}

fn worker(s: &Shared) {
    let mut seen = 0;
    loop {
        let mut spins = 0;
        while s.epoch.load(Acquire) == seen && spins < SPINS {
            std::hint::spin_loop();
            spins += 1;
        }
        let job = {
            let mut slot = s.job.lock().unwrap();
            while s.epoch.load(Acquire) == seen {
                slot = s.wake.wait(slot).unwrap();
            }
            // `run` waits for every worker, so an epoch can never be skipped.
            seen = s.epoch.load(Acquire);
            slot.unwrap()
        };
        drain(s, unsafe { &*job.0 });
        s.busy.fetch_sub(1, Release);
    }
}

/// Shared mutable slice for tasks that write disjoint ranges.
#[derive(Clone, Copy)]
pub struct Out<T>(*mut T, usize);
unsafe impl<T: Send> Sync for Out<T> {}
unsafe impl<T: Send> Send for Out<T> {}

impl<T> Out<T> {
    pub fn new(s: &mut [T]) -> Self {
        Self(s.as_mut_ptr(), s.len())
    }
    /// # Safety
    /// Ranges handed to concurrently running tasks must not overlap.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    pub unsafe fn range(&self, at: usize, len: usize) -> &mut [T] {
        assert!(at + len <= self.1);
        std::slice::from_raw_parts_mut(self.0.add(at), len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_index_runs_once() {
        let mut p = Pool::new(4);
        for n in [0usize, 1, 3, 1000] {
            for _ in 0..200 {
                let mut v = vec![0u8; n];
                let o = Out::new(&mut v);
                p.run(n, |i| unsafe { o.range(i, 1)[0] += 1 });
                assert!(v.iter().all(|&x| x == 1));
            }
        }
    }
}
