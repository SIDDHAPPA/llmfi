//! What the OS charges this process for, as opposed to what we planned to use.

/// (current, peak) memory in bytes.
#[cfg(target_os = "macos")]
pub fn usage() -> (u64, u64) {
    // `phys_footprint` is the number Activity Monitor shows and the one memory limits act on.
    unsafe {
        let mut i: libc::rusage_info_v4 = std::mem::zeroed();
        let p = &mut i as *mut _ as *mut libc::rusage_info_t;
        if libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, p) == 0 {
            (i.ri_phys_footprint, i.ri_lifetime_max_phys_footprint)
        } else {
            (0, 0)
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub fn usage() -> (u64, u64) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let get = |k: &str| {
        let line = s.lines().find(|l| l.starts_with(k))?;
        line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb * 1024)
    };
    (get("VmRSS:").unwrap_or(0), get("VmHWM:").unwrap_or(0))
}
