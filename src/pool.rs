//! A small fork-join thread pool with dynamic scheduling.
//!
//! One token takes several hundred short parallel sections, so workers spin briefly between
//! them before sleeping. Tasks are claimed one at a time, which balances fast and slow cores.
//! A section ends when its tasks are done, whether or not every worker noticed it.

use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

type Task<'a> = &'a (dyn Fn(usize) + Sync);

/// Section number (24 bits), number of tasks (20) and next task (20) in one word, so that a late
/// worker can never claim a task of a section other than the one it looked at.
const BITS: u32 = 20;
const MASK: u64 = (1 << BITS) - 1;

struct Shared {
    state: AtomicU64,
    /// Points to a `Task` that lives until all tasks of its section are done.
    job: AtomicPtr<()>,
    done: AtomicUsize,
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    wake: Condvar,
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: usize,
}

/// Around 0.1 ms. Spinning longer mostly heats the machine while the SSD is busy.
const SPINS: u32 = 3_000;

impl Pool {
    pub fn new(threads: usize) -> Self {
        let workers = threads.max(1) - 1;
        let shared = Arc::new(Shared {
            state: AtomicU64::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            done: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(()),
            wake: Condvar::new(),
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
    pub fn run(&mut self, n: usize, f: impl Fn(usize) + Sync) {
        if n <= 1 || self.workers == 0 {
            (0..n).for_each(f);
            return;
        }
        assert!(n as u64 <= MASK);
        let s = &*self.shared;
        let task: Task = &f;
        s.job.store(&task as *const Task as *mut (), Relaxed);
        s.done.store(0, Relaxed);
        let section = (s.state.load(Relaxed) >> (2 * BITS)) + 1;
        // Ordered against `sleepers`: either a worker sees the new section or we see it sleeping.
        s.state.store(section << (2 * BITS) | (n as u64) << BITS, SeqCst);
        if s.sleepers.load(SeqCst) > 0 {
            drop(s.lock.lock().unwrap());
            s.wake.notify_all();
        }
        drain(s);
        let mut spins = 0u32;
        while s.done.load(Acquire) != n {
            spins += 1;
            if spins < SPINS { std::hint::spin_loop() } else { std::thread::yield_now() }
        }
    }
}

/// Work on the current section until no task is left to claim.
fn drain(s: &Shared) {
    let mut seen = s.state.load(Acquire);
    while seen & MASK < (seen >> BITS) & MASK {
        let job = s.job.load(Relaxed);
        match s.state.compare_exchange_weak(seen, seen + 1, AcqRel, Acquire) {
            Ok(_) => {
                // Holding an unfinished task keeps `run` from returning, so the job is alive. It is
                // the right one, since a new one is only stored when no task is left to claim.
                let f = unsafe { *(job as *const Task) };
                f((seen & MASK) as usize);
                s.done.fetch_add(1, Release);
                seen = s.state.load(Acquire);
            }
            Err(now) => seen = now,
        }
    }
}

fn worker(s: &Shared) {
    let section = |order| s.state.load(order) >> (2 * BITS);
    let mut seen = 0;
    loop {
        let mut spins = 0;
        while section(Acquire) == seen && spins < SPINS {
            std::hint::spin_loop();
            spins += 1;
        }
        if section(Acquire) == seen {
            let mut guard = s.lock.lock().unwrap();
            s.sleepers.fetch_add(1, SeqCst);
            while section(SeqCst) == seen {
                guard = s.wake.wait(guard).unwrap();
            }
            s.sleepers.fetch_sub(1, SeqCst);
        }
        seen = section(Acquire);
        drain(s);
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
        for n in [0usize, 1, 2, 3, 7, 1000] {
            for _ in 0..20_000 / (n + 1) {
                let mut v = vec![0u8; n];
                let o = Out::new(&mut v);
                p.run(n, |i| unsafe { o.range(i, 1)[0] += 1 });
                assert!(v.iter().all(|&x| x == 1));
            }
        }
    }
}
