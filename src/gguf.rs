//! Minimal GGUF v2/v3 reader. Only the header is read into memory; tensor data stays on disk.

use crate::buf::{AlignedBuf, PAGE};
use crate::quant::Kind;
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::os::fd::AsRawFd;
use std::path::Path;

#[derive(Debug, Clone)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(Vec<u8>),
    Arr(Vec<Value>),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dims: Vec<usize>,
    pub kind: Kind,
    /// Absolute offset in the file.
    pub offset: u64,
    pub bytes: usize,
}

pub struct Gguf {
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    pub file: File,
}

struct Rd<R> {
    r: R,
    pos: u64,
    size: u64,
}

impl<R: Read> Rd<R> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b).context("truncated GGUF header")?;
        self.pos += N as u64;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    /// A length can never exceed the file, so a corrupt header cannot trigger a huge allocation.
    fn len(&mut self) -> Result<usize> {
        let n = self.u64()?;
        ensure!(n <= self.size, "corrupt GGUF: length {n} exceeds file size");
        Ok(n as usize)
    }
    fn string(&mut self) -> Result<Vec<u8>> {
        let n = self.len()?;
        let mut b = vec![0; n];
        self.r.read_exact(&mut b).context("truncated GGUF string")?;
        self.pos += n as u64;
        Ok(b)
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U(self.take::<1>()?[0] as u64),
            1 => Value::I(self.take::<1>()?[0] as i8 as i64),
            2 => Value::U(u16::from_le_bytes(self.take()?) as u64),
            3 => Value::I(i16::from_le_bytes(self.take()?) as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(self.u32()? as i32 as i64),
            6 => Value::F(f32::from_le_bytes(self.take()?) as f64),
            7 => Value::Bool(self.take::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                ensure!(depth < 4, "corrupt GGUF: arrays nested too deeply");
                let et = self.u32()?;
                let n = self.len()?;
                let mut v = Vec::new();
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Arr(v)
            }
            10 => Value::U(self.u64()?),
            11 => Value::I(self.u64()? as i64),
            12 => Value::F(f64::from_le_bytes(self.take()?)),
            t => bail!("unknown GGUF value type {t}"),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let size = file.metadata()?.len();
        let mut r = Rd { r: BufReader::with_capacity(1 << 20, file), pos: 0, size };
        ensure!(&r.take::<4>()? == b"GGUF", "{} is not a GGUF file", path.display());
        let version = r.u32()?;
        ensure!(version == 2 || version == 3, "unsupported GGUF version {version}");
        let (n_tensors, n_kv) = (r.len()?, r.len()?);
        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let k = String::from_utf8_lossy(&r.string()?).into_owned();
            let ty = r.u32()?;
            meta.insert(k, r.value(ty, 0)?);
        }
        let mut raw = Vec::new();
        for _ in 0..n_tensors {
            let name = String::from_utf8_lossy(&r.string()?).into_owned();
            let nd = r.u32()?;
            ensure!((1..=4).contains(&nd), "corrupt GGUF: tensor {name} has {nd} dims");
            let mut dims = (0..nd).map(|_| r.len()).collect::<Result<Vec<_>>>()?;
            // Some writers pad shapes to four dimensions.
            while dims.len() > 1 && dims.last() == Some(&1) {
                dims.pop();
            }
            raw.push((name, dims, r.u32()?, r.u64()?));
        }
        let align = match meta.get("general.alignment") {
            Some(Value::U(a)) if a.is_power_of_two() => *a,
            None => 32,
            _ => bail!("corrupt GGUF: bad alignment"),
        };
        let base = r.pos.next_multiple_of(align);
        let mut tensors = HashMap::new();
        for (name, dims, ty, off) in raw {
            let kind = Kind::from_ggml(ty).with_context(|| format!("tensor {name}"))?;
            ensure!(
                dims[0] > 0 && dims[0] % kind.block() == 0,
                "tensor {name}: row length {} is not a multiple of {}",
                dims[0],
                kind.block()
            );
            let bytes = dims[1..]
                .iter()
                .try_fold(kind.row_bytes(dims[0]), |a, &d| a.checked_mul(d))
                .ok_or_else(|| anyhow!("corrupt GGUF: tensor {name} too large"))?;
            let offset = base.checked_add(off).ok_or_else(|| anyhow!("corrupt GGUF offset"))?;
            ensure!(
                offset.checked_add(bytes as u64).is_some_and(|e| e <= size),
                "tensor {name} runs past the end of the file; is the download complete?"
            );
            tensors.insert(name, TensorInfo { dims, kind, offset, bytes });
        }
        let file = open_uncached(path)?;
        Ok(Self { meta, tensors, file })
    }

    #[cfg(all(test, target_os = "macos"))]
    pub fn empty() -> Self {
        Self { meta: HashMap::new(), tensors: HashMap::new(), file: File::open("/dev/null").unwrap() }
    }
    pub fn int(&self, key: &str) -> Result<usize> {
        match self.meta.get(key) {
            Some(Value::U(v)) => Ok(*v as usize),
            Some(Value::I(v)) if *v >= 0 => Ok(*v as usize),
            _ => bail!("missing integer metadata {key}"),
        }
    }
    pub fn float(&self, key: &str) -> Result<f32> {
        match self.meta.get(key) {
            Some(Value::F(v)) => Ok(*v as f32),
            _ => bail!("missing float metadata {key}"),
        }
    }
    pub fn str(&self, key: &str) -> Result<String> {
        match self.meta.get(key) {
            Some(Value::Str(v)) => Ok(String::from_utf8_lossy(v).into_owned()),
            _ => bail!("missing string metadata {key}"),
        }
    }
    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).ok_or_else(|| anyhow!("model has no tensor {name}"))
    }
}

/// Open for reads that bypass the OS page cache, so RAM use is only what this process allocates.
fn open_uncached(path: &Path) -> Result<File> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Some filesystems (tmpfs, overlay) refuse O_DIRECT; fall back to normal reads there.
        if let Ok(f) = File::options().read(true).custom_flags(libc::O_DIRECT).open(path) {
            return Ok(f);
        }
        eprintln!("warning: direct I/O unavailable here; the OS may also cache model pages");
    }
    let f = File::open(path)?;
    #[cfg(target_os = "macos")]
    unsafe {
        libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1);
        libc::fcntl(f.as_raw_fd(), libc::F_RDAHEAD, 0);
    }
    Ok(f)
}

/// Page-aligned span covering `[offset, offset + bytes)`: (start, length, skip).
pub fn aligned_span(offset: u64, bytes: usize) -> (u64, usize, usize) {
    let start = offset / PAGE as u64 * PAGE as u64;
    let skip = (offset - start) as usize;
    (start, (skip + bytes).next_multiple_of(PAGE), skip)
}

/// Read until at least `need` bytes have arrived (the span may extend past end of file).
///
/// # Safety
/// `dst` must be valid for `len` bytes of writes and not be accessed concurrently.
pub unsafe fn read_span(fd: i32, start: u64, len: usize, need: usize, dst: *mut u8) -> Result<()> {
    let mut got = 0;
    while got < need {
        let n = libc::pread(fd, dst.add(got) as *mut libc::c_void, len - got, (start + got as u64) as libc::off_t);
        if n < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e).context("reading model file");
        }
        ensure!(n > 0, "model file ended unexpectedly");
        got += n as usize;
    }
    Ok(())
}

/// A tensor (or slice of one) loaded into its own aligned buffer.
pub struct Loaded {
    buf: AlignedBuf,
    skip: usize,
    bytes: usize,
}

impl Loaded {
    pub fn read(file: &File, offset: u64, bytes: usize) -> Result<Self> {
        let (start, len, skip) = aligned_span(offset, bytes);
        let buf = AlignedBuf::new(len)?;
        unsafe { read_span(file.as_raw_fd(), start, len, skip + bytes, buf.as_ptr())? };
        Ok(Self { buf, skip, bytes })
    }
    pub fn data(&self) -> &[u8] {
        &self.buf.bytes()[self.skip..self.skip + self.bytes]
    }
    #[cfg(target_os = "macos")]
    pub fn buffer(&self) -> &AlignedBuf {
        &self.buf
    }
    /// Where the tensor starts inside its buffer.
    #[cfg(target_os = "macos")]
    pub fn skip(&self) -> usize {
        self.skip
    }
}
