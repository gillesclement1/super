//! The hashes of the declarations known to parse, so that pruning (see
//! [`super::prune`]) needn't parse a declaration it drops more than once:
//! kept in memory for the process (a server parses many queries), and in
//! a file of the user's cache directory for the command line.  (Not in
//! Go.)
//!
//! The file is `$SUPER_CACHE_DIR` (default `~/.cache/superdb`) /
//! `parsed-decls-VERSION`, one hexadecimal hash per line, appended to;
//! a file that can't be read or written only makes the cache smaller.

use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

/// A declaration's hash (FNV-1a: the same in every process and build).
pub fn hash(text: &str) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    text.hash(&mut h);
    h.0
}

struct Fnv(u64);

impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// The hashes known in this process.
fn known() -> &'static Mutex<Option<HashSet<u64>>> {
    static KNOWN: OnceLock<Mutex<Option<HashSet<u64>>>> = OnceLock::new();
    KNOWN.get_or_init(|| Mutex::new(None))
}

fn path() -> Option<PathBuf> {
    if cfg!(target_family = "wasm") {
        return None;
    }
    let dir = match std::env::var_os("SUPER_CACHE_DIR") {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(std::env::var_os("HOME")?).join(".cache/superdb"),
    };
    Some(dir.join(concat!("parsed-decls-", env!("CARGO_PKG_VERSION"))))
}

/// The cache, loaded from the file the first time in the process.
pub struct Cache {
    guard: std::sync::MutexGuard<'static, Option<HashSet<u64>>>,
}

impl Cache {
    pub fn open() -> Cache {
        let mut guard = known().lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let mut set = HashSet::new();
            if let Some(text) = path().and_then(|p| std::fs::read_to_string(p).ok()) {
                set.extend(text.lines().filter_map(|l| u64::from_str_radix(l, 16).ok()));
            }
            *guard = Some(set);
        }
        Cache { guard }
    }

    pub fn contains(&self, h: u64) -> bool {
        self.guard.as_ref().is_some_and(|s| s.contains(&h))
    }

    /// Adds hashes, in memory and to the file.
    pub fn add(&mut self, hs: impl Iterator<Item = u64>) {
        let set = self.guard.get_or_insert_with(HashSet::new);
        let mut lines = String::new();
        for h in hs {
            if set.insert(h) {
                lines.push_str(&format!("{h:016x}\n"));
            }
        }
        if lines.is_empty() {
            return;
        }
        if let Some(p) = path() {
            let _ = p.parent().map(std::fs::create_dir_all);
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&p)
            {
                let _ = f.write_all(lines.as_bytes());
            }
        }
    }
}
