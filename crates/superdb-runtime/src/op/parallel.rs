//! Evaluating the expressions of `values` and `where` on several threads,
//! in input order.  (Not in Go: an extension of this engine.)
//!
//! An operator whose expressions have no state gives the same output for
//! a vector whether it's evaluated whole or in pieces put back together.
//! [`Parallel`] evaluates the first [`MAX_PIECE`] rows of a stream on its
//! own thread (from one vector or several) and times them.  If that took
//! long enough to be worth spreading, it cuts the vectors that follow into
//! pieces of at most [`MAX_PIECE`] rows, evaluates the pieces on all the
//! threads, and returns the results in input order.  Each thread has its
//! own copy of the operator's work (its own compiled expressions, since an
//! evaluator isn't shared between threads), made when there is a piece for
//! it.  Small pieces also bound the memory of the intermediate values of
//! costly expressions.
//!
//! The output is one vector per input vector, as the operator gives on one
//! thread, so the operators downstream see the same vectors whatever the
//! number of threads:
//!
//! - a filter's pieces give the slots they keep, and the input vector is
//!   picked once at those slots, exactly as on one thread;
//! - the pieces of a `values` are put back together without copying what
//!   they share: records field by field, and views of one vector as one
//!   view (a field passed through, such as an array that `unnest ... with`
//!   repeats on each row, stays a view instead of being copied for each
//!   row), pieces of one dictionary as one dictionary, so the vectors (and
//!   the BSUP written from them) are the same as on one thread.  Other
//!   vectors are concatenated.
//!
//! Rungen uses it only for expressions it knows have no state (see
//! `Builder::parallel_work`).  It is off unless `SUPER_THREADS` sets the
//! number of threads (0 for the CPUs).

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use superdb_vector::{Any, Const, Dict, Named, Record, View, pick};

use crate::error::Result;
use crate::expr::chunked::concat;
use crate::vio::{BoxPuller, Puller};

/// The work of an operator on one vector: its output, or `None` if it
/// outputs nothing for it.
pub trait BatchFn: Send {
    fn apply(&mut self, vec: &Any) -> Option<Any>;
    /// For a filter: the slots of `vec` it keeps, in order (`apply` is
    /// then `vec` picked at those slots).  `None` for other work.
    fn keep(&mut self, _vec: &Any) -> Option<Vec<u32>> {
        None
    }
    /// Whether the work is a filter's, whose [`BatchFn::keep`] is used.
    fn is_filter(&self) -> bool {
        false
    }
}

/// Makes a copy of an operator's work, for another thread.
pub type MakeWork = Box<dyn FnMut() -> Result<Box<dyn BatchFn>> + Send>;

/// The first piece of a stream is spread over the threads if it takes at
/// least this long.
const MIN_COST: Duration = Duration::from_millis(2);

/// The most rows in a piece given to a thread.
pub const MAX_PIECE: u32 = 2048;

/// The number of threads to use: `SUPER_THREADS` (`0` for the CPUs, up
/// to 16), or 1 when it isn't set: while experimental, it is opt-in.
pub fn threads() -> usize {
    if cfg!(feature = "single-thread") {
        return 1;
    }
    match std::env::var("SUPER_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        Some(0) => std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16),
        Some(n) => n,
        None => 1,
    }
}

thread_local! {
    /// Whether this thread evaluates pieces for a [`Parallel`] or for a
    /// function spread over the threads (see [`in_worker`]).
    static WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread is one of the threads work is spread on: work it
/// starts isn't spread again (the threads are busy).
pub fn in_worker() -> bool {
    WORKER.with(|w| w.get())
}

/// Marks this thread as one work is spread on, for [`in_worker`].
pub fn mark_worker() {
    WORKER.with(|w| w.set(true));
}

/// What a piece of a vector gave: the output of a `values`, or the slots
/// a filter keeps (relative to the piece).
enum Part {
    Out(Option<Any>),
    Keep(Vec<u32>),
}

/// The first rows of a vector cut by the probe: the vector, and what they
/// gave.
struct Carry {
    orig: Any,
    head: Part,
}

/// See the module comment.
pub struct Parallel {
    parent: BoxPuller,
    nthreads: usize,
    /// The copies of the work: one, then one per thread once spread.
    workers: Vec<Box<dyn BatchFn>>,
    make: MakeWork,
    /// Whether the work is a filter's ([`BatchFn::keep`]).
    filter: bool,
    /// Vectors pulled but not evaluated yet, in order, each with whether
    /// it is the rest of the vector in `carry`.
    pending: VecDeque<(Any, bool)>,
    carry: Option<Carry>,
    /// Results ready to return, in order.
    ready: VecDeque<Any>,
    /// The parent has ended the current stream, after the vectors in
    /// `pending` and `ready`.
    eos: bool,
    /// Whether this stream's vectors go to the threads, once known.
    spread: Option<bool>,
    /// The rows evaluated on this thread to decide, and the time taken.
    probed: (u32, Duration),
}

impl Parallel {
    pub fn new(
        parent: BoxPuller,
        first: Box<dyn BatchFn>,
        make: MakeWork,
        nthreads: usize,
    ) -> Parallel {
        let filter = first.is_filter();
        Parallel {
            parent,
            nthreads: nthreads.max(1),
            workers: vec![first],
            make,
            filter,
            pending: VecDeque::new(),
            carry: None,
            ready: VecDeque::new(),
            eos: false,
            spread: None,
            probed: (0, Duration::ZERO),
        }
    }

    /// The next vector of the stream, or `None` at its end.
    fn next(&mut self) -> Result<Option<(Any, bool)>> {
        if let Some(v) = self.pending.pop_front() {
            return Ok(Some(v));
        }
        if self.eos {
            return Ok(None);
        }
        loop {
            match self.parent.pull(false)? {
                Some(v) if v.is_empty() => continue,
                Some(v) => return Ok(Some((v, false))),
                None => {
                    self.eos = true;
                    return Ok(None);
                }
            }
        }
    }

    /// Evaluates the first rows of a stream on this thread, up to
    /// [`MAX_PIECE`], and then decides whether to spread the rest.
    fn probe(&mut self, vec: Any) -> Result<()> {
        let n = vec.len();
        let want = MAX_PIECE - self.probed.0;
        let start = Instant::now();
        if n > want {
            let rest: Vec<u32> = (want..n).collect();
            self.pending.push_front((cut(&vec, &rest), true));
            let index: Vec<u32> = (0..want).collect();
            let head = run(&mut self.workers[0], &cut(&vec, &index), self.filter);
            self.carry = Some(Carry { orig: vec, head });
            self.probed.0 += want;
        } else {
            if let Some(out) = self.workers[0].apply(&vec) {
                self.ready.push_back(out);
            }
            self.probed.0 += n;
        }
        self.probed.1 += start.elapsed();
        if self.probed.0 >= MAX_PIECE {
            self.spread = Some(self.nthreads > 1 && self.probed.1 >= MIN_COST);
        }
        Ok(())
    }

    /// The output of a vector from what its pieces gave, each with its
    /// first slot in the vector: `vec` itself, or the vector the probe cut
    /// when `cont` (its rest is `vec`, the carry's part comes first).
    fn finish(&mut self, vec: Any, cont: bool, parts: Vec<(u32, Part)>) -> Option<Any> {
        let (orig, parts) = match (cont, self.carry.take()) {
            (true, Some(c)) => {
                let off = c.orig.len() - vec.len();
                let mut all = vec![(0, c.head)];
                all.extend(parts.into_iter().map(|(s, p)| (s + off, p)));
                (c.orig, all)
            }
            _ => (vec, parts),
        };
        if self.filter {
            let mut index = Vec::new();
            for (s, p) in parts {
                if let Part::Keep(k) = p {
                    index.extend(k.into_iter().map(|i| i + s));
                }
            }
            if index.is_empty() {
                None
            } else if index.len() == orig.len() as usize {
                Some(orig)
            } else {
                Some(pick(&orig, &index))
            }
        } else {
            let outs: Vec<Any> = parts
                .into_iter()
                .filter_map(|(_, p)| match p {
                    Part::Out(o) => o,
                    Part::Keep(_) => None,
                })
                .collect();
            (!outs.is_empty()).then(|| join(outs))
        }
    }

    /// Evaluates up to one vector per thread on the threads.  Returns
    /// false at the end of the stream.
    fn fill(&mut self) -> Result<bool> {
        let nthreads = self.nthreads;
        let mut batches = Vec::with_capacity(nthreads);
        while batches.len() < nthreads {
            match self.next()? {
                Some(v) => batches.push(v),
                None => break,
            }
        }
        if batches.is_empty() {
            return Ok(false);
        }
        // Pieces of about the same size, so every thread gets work.
        let total: u32 = batches.iter().map(|(b, _)| b.len()).sum();
        let size = total.div_ceil(nthreads as u32).clamp(1, MAX_PIECE);
        // For each piece, the vector it's from and its first slot there;
        // thread w evaluates pieces w, w + nthreads, ...
        let mut owner: Vec<(usize, u32)> = Vec::new();
        let mut assigned: Vec<Vec<(usize, Any)>> = vec![Vec::new(); nthreads];
        for (k, (b, _)) in batches.iter().enumerate() {
            let n = b.len();
            let mut start = 0;
            while start < n {
                let end = (start + size).min(n);
                let piece = if start == 0 && end == n {
                    b.clone()
                } else {
                    let index: Vec<u32> = (start..end).collect();
                    cut(b, &index)
                };
                let i = owner.len();
                assigned[i % nthreads].push((i, piece));
                owner.push((k, start));
                start = end;
            }
        }
        // The copies of the work are made as there are pieces for them:
        // compiling one isn't free.
        while self.workers.len() < owner.len().min(nthreads) {
            let w = (self.make)()?;
            self.workers.push(w);
        }
        let filter = self.filter;
        let outs: Vec<Vec<(usize, Part)>> = std::thread::scope(|s| {
            let handles: Vec<_> = self
                .workers
                .iter_mut()
                .zip(assigned)
                .filter(|(_, a)| !a.is_empty())
                .map(|(w, a)| {
                    s.spawn(move || {
                        mark_worker();
                        a.into_iter()
                            .map(|(i, p)| (i, run(w, &p, filter)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
                .collect()
        });
        let mut results: Vec<Option<Part>> = (0..owner.len()).map(|_| None).collect();
        for (i, r) in outs.into_iter().flatten() {
            results[i] = Some(r);
        }
        // Each vector's pieces, in order, then its output.
        let mut per: Vec<Vec<(u32, Part)>> = (0..batches.len()).map(|_| Vec::new()).collect();
        for (i, r) in results.into_iter().enumerate() {
            let (k, start) = owner[i];
            per[k].push((start, r.expect("a piece's result")));
        }
        for ((b, cont), parts) in batches.into_iter().zip(per) {
            if let Some(out) = self.finish(b, cont, parts) {
                self.ready.push_back(out);
            }
        }
        Ok(true)
    }

    /// Ends the stream: the next pull starts a new one.
    fn end(&mut self) -> Result<Option<Any>> {
        self.eos = false;
        self.carry = None;
        self.spread = None;
        self.probed = (0, Duration::ZERO);
        Ok(None)
    }
}

/// The slots `index` of `vec`, as a piece to evaluate.  A record (or a
/// named record) is cut field by field rather than viewed whole: an
/// expression evaluated on a view of a record pushes the view into all
/// its fields, which copies the elements of an array field for every row
/// (an array that `unnest ... with` repeats on each row, say), while a
/// field cut on its own stays a view.
pub fn cut(vec: &Any, index: &[u32]) -> Any {
    match vec {
        Any::Record(r) => Record::new(
            r.typ.clone(),
            r.fields.iter().map(|f| cut(f, index)).collect(),
            index.len() as u32,
        )
        .into(),
        Any::Named(m) => Named::new(m.typ.clone(), cut(&m.any, index)).into(),
        _ => pick(vec, index),
    }
}

/// What `w` gives for `piece`.
fn run(w: &mut Box<dyn BatchFn>, piece: &Any, filter: bool) -> Part {
    if filter {
        Part::Keep(w.keep(piece).unwrap_or_default())
    } else {
        Part::Out(w.apply(piece))
    }
}

/// The outputs of the pieces of a vector as one vector, without copying
/// what they share (see the module comment); otherwise concatenated.
fn join(mut parts: Vec<Any>) -> Any {
    if parts.len() == 1 {
        return parts.pop().expect("one part");
    }
    let n: u32 = parts.iter().map(|p| p.len()).sum();
    match &parts[0] {
        Any::Record(r0)
            if parts
                .iter()
                .all(|p| matches!(p, Any::Record(r) if r.typ == r0.typ)) =>
        {
            let typ = r0.typ.clone();
            let nf = r0.fields.len();
            let fields = (0..nf)
                .map(|f| {
                    join(
                        parts
                            .iter()
                            .map(|p| match p {
                                Any::Record(r) => r.fields[f].clone(),
                                _ => unreachable!(),
                            })
                            .collect(),
                    )
                })
                .collect();
            return Record::new(typ, fields, n).into();
        }
        Any::Named(m0)
            if parts
                .iter()
                .all(|p| matches!(p, Any::Named(m) if m.typ == m0.typ)) =>
        {
            let typ = m0.typ.clone();
            let inner = parts
                .iter()
                .map(|p| match p {
                    Any::Named(m) => m.any.clone(),
                    _ => unreachable!(),
                })
                .collect();
            return Named::new(typ, join(inner)).into();
        }
        Any::View(v0)
            if parts
                .iter()
                .all(|p| matches!(p, Any::View(v) if same(&v.any, &v0.any))) =>
        {
            let base = v0.any.clone();
            let mut index = Vec::with_capacity(n as usize);
            for p in &parts {
                if let Any::View(v) = p {
                    index.extend_from_slice(&v.index);
                }
            }
            return View::new(base, index).into();
        }
        Any::Dict(d0)
            if parts
                .iter()
                .all(|p| matches!(p, Any::Dict(d) if same(&d.any, &d0.any))) =>
        {
            let mut index = Vec::with_capacity(n as usize);
            let mut counts = vec![0u32; d0.counts.len()];
            for p in &parts {
                if let Any::Dict(d) = p {
                    index.extend_from_slice(&d.index);
                    for (c, k) in counts.iter_mut().zip(&d.counts) {
                        *c += k;
                    }
                }
            }
            return Dict::new(d0.any.clone(), index, counts).into();
        }
        Any::Const(c0)
            if parts
                .iter()
                .all(|p| matches!(p, Any::Const(c) if same(&c.any, &c0.any))) =>
        {
            return Const::new(c0.any.clone(), n).into();
        }
        _ => {}
    }
    concat(parts)
}

/// Whether `a` and `b` are the same vector (not only equal values).
fn same(a: &Any, b: &Any) -> bool {
    macro_rules! eq {
        ($($v:ident),*) => {
            match (a, b) {
                $((Any::$v(x), Any::$v(y)) => Arc::ptr_eq(x, y),)*
                _ => false,
            }
        };
    }
    eq!(
        Int, Uint, Float, Bool, Bytes, String, Ip, Net, Uuid, TypeValue, Enum, Empty, TypeOnly,
        Record, Array, Set, Map, Union, Dynamic, Error, Named, Super, Option, Const, Dict, View,
        NoRip, Labeled, Control
    )
}

impl Puller for Parallel {
    fn pull(&mut self, done: bool) -> Result<Option<Any>> {
        if done {
            self.pending.clear();
            self.carry = None;
            self.ready.clear();
            self.eos = false;
            self.spread = None;
            self.probed = (0, Duration::ZERO);
            return self.parent.pull(true);
        }
        loop {
            if let Some(v) = self.ready.pop_front() {
                return Ok(Some(v));
            }
            match self.spread {
                Some(true) => {
                    if !self.fill()? {
                        return self.end();
                    }
                }
                Some(false) => {
                    let Some((vec, cont)) = self.next()? else {
                        return self.end();
                    };
                    let out = if cont {
                        let part = run(&mut self.workers[0], &vec, self.filter);
                        self.finish(vec, true, vec![(0, part)])
                    } else {
                        self.workers[0].apply(&vec)
                    };
                    if let Some(out) = out {
                        return Ok(Some(out));
                    }
                }
                None => {
                    let Some((vec, _)) = self.next()? else {
                        return self.end();
                    };
                    self.probe(vec)?;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use superdb_vector::{Int, int_value, types::Type};

    use super::*;
    use crate::vio::VecPuller;

    /// Keeps the even values, after sleeping long enough for the work to
    /// be spread.
    struct Evens;

    impl BatchFn for Evens {
        fn apply(&mut self, vec: &Any) -> Option<Any> {
            std::thread::sleep(MIN_COST);
            let keep: Vec<u32> = (0..vec.len())
                .filter(|&i| int_value(vec, i) % 2 == 0)
                .collect();
            (!keep.is_empty()).then(|| pick(vec, &keep))
        }
    }

    fn ints(start: i64, n: i64) -> Any {
        Int::new(Type::INT64, (start..start + n).collect()).into()
    }

    /// The values a Parallel over `vecs` outputs, in order.
    fn run(vecs: Vec<Any>, nthreads: usize) -> Vec<i64> {
        let make: MakeWork = Box::new(|| Ok(Box::new(Evens) as Box<dyn BatchFn>));
        let mut p = Parallel::new(
            Box::new(VecPuller::new(vecs)),
            Box::new(Evens),
            make,
            nthreads,
        );
        let mut out = Vec::new();
        while let Some(v) = p.pull(false).unwrap() {
            out.extend((0..v.len()).map(|i| int_value(&v, i)));
        }
        out
    }

    /// Keeps every value, after sleeping long enough for the work to be
    /// spread.
    struct All;

    impl BatchFn for All {
        fn apply(&mut self, vec: &Any) -> Option<Any> {
            std::thread::sleep(MIN_COST);
            Some(vec.clone())
        }
    }

    /// Gives, for each value, 1 if it was evaluated on a thread the work
    /// was spread on (see [`in_worker`]), else 0.
    struct Where;

    impl BatchFn for Where {
        fn apply(&mut self, vec: &Any) -> Option<Any> {
            std::thread::sleep(MIN_COST);
            let w = i64::from(in_worker());
            Some(Int::new(Type::INT64, vec![w; vec.len() as usize]).into())
        }
    }

    #[test]
    fn marks_the_threads_it_spreads_on() {
        // The probe's rows on the calling thread, the rest on the threads.
        let make: MakeWork = Box::new(|| Ok(Box::new(Where) as Box<dyn BatchFn>));
        let mut p = Parallel::new(
            Box::new(VecPuller::new(vec![ints(0, 3 * MAX_PIECE as i64)])),
            Box::new(Where),
            make,
            2,
        );
        let mut out = Vec::new();
        while let Some(v) = p.pull(false).unwrap() {
            out.extend((0..v.len()).map(|i| int_value(&v, i)));
        }
        let mut want = vec![0; MAX_PIECE as usize];
        want.extend(vec![1; 2 * MAX_PIECE as usize]);
        assert_eq!(out, want);
        assert!(!in_worker());
    }

    #[test]
    fn keeps_vector_boundaries() {
        // One output vector per input vector, of the same length, whatever
        // the number of threads: the first one longer than the probe's
        // piece, others longer than a thread's.
        let sizes = [5000u32, 1, 3, 7000, 2048, 2049, 1, 10000];
        let mut vecs = Vec::new();
        let mut start = 0i64;
        for n in sizes {
            vecs.push(ints(start, n as i64));
            start += n as i64;
        }
        for nthreads in [1, 2, 3, 8] {
            let make: MakeWork = Box::new(|| Ok(Box::new(All) as Box<dyn BatchFn>));
            let mut p = Parallel::new(
                Box::new(VecPuller::new(vecs.clone())),
                Box::new(All),
                make,
                nthreads,
            );
            let mut lens = Vec::new();
            let mut vals = Vec::new();
            while let Some(v) = p.pull(false).unwrap() {
                lens.push(v.len());
                vals.extend((0..v.len()).map(|i| int_value(&v, i)));
            }
            assert_eq!(lens, sizes, "{nthreads} threads");
            assert_eq!(vals, (0..start).collect::<Vec<_>>(), "{nthreads} threads");
        }
    }

    #[test]
    fn keeps_input_order() {
        // Vectors of several sizes, some longer than a piece, one with
        // nothing to output.
        let sizes = [5000, 1, 3, 7000, 2048, 1, 10000];
        let mut vecs = Vec::new();
        let mut start = 0;
        for n in sizes {
            vecs.push(ints(start, n));
            start += n;
        }
        vecs.insert(2, ints(1, 1));
        let want: Vec<i64> = (0..start).filter(|v| v % 2 == 0).collect();
        for nthreads in [1, 2, 3, 8] {
            assert_eq!(run(vecs.clone(), nthreads), want, "{nthreads} threads");
        }
    }

    /// A filter's work: keeps the even values, by slot.
    struct EvensFilter;

    impl BatchFn for EvensFilter {
        fn apply(&mut self, vec: &Any) -> Option<Any> {
            let keep = self.keep(vec).unwrap_or_default();
            (!keep.is_empty()).then(|| pick(vec, &keep))
        }
        fn keep(&mut self, vec: &Any) -> Option<Vec<u32>> {
            std::thread::sleep(MIN_COST);
            Some(
                (0..vec.len())
                    .filter(|&i| int_value(vec, i) % 2 == 0)
                    .collect(),
            )
        }
        fn is_filter(&self) -> bool {
            true
        }
    }

    #[test]
    fn filter_picks_each_input_vector_once() {
        // A filter's output is its input vector picked at the slots kept,
        // as on one thread: same lengths, same values.
        let sizes = [5000u32, 3, 7000, 2049, 1, 10000];
        for nthreads in [1, 2, 3, 8] {
            let mut vecs = Vec::new();
            let mut start = 0i64;
            for &n in &sizes {
                vecs.push(ints(start, n as i64));
                start += n as i64;
            }
            let make: MakeWork = Box::new(|| Ok(Box::new(EvensFilter) as Box<dyn BatchFn>));
            let mut p = Parallel::new(
                Box::new(VecPuller::new(vecs)),
                Box::new(EvensFilter),
                make,
                nthreads,
            );
            let mut lens = Vec::new();
            let mut vals = Vec::new();
            while let Some(v) = p.pull(false).unwrap() {
                lens.push(v.len());
                vals.extend((0..v.len()).map(|i| int_value(&v, i)));
            }
            let mut want_lens = Vec::new();
            let mut s = 0i64;
            for &n in &sizes {
                let k = (s..s + n as i64).filter(|x| x % 2 == 0).count() as u32;
                if k > 0 {
                    want_lens.push(k);
                }
                s += n as i64;
            }
            assert_eq!(lens, want_lens, "{nthreads} threads");
            assert_eq!(vals, (0..s).filter(|x| x % 2 == 0).collect::<Vec<_>>());
        }
    }
}
