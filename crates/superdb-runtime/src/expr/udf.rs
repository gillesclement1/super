//! User-defined functions (Go's `runtime/expr/udf.go`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use superdb::Field;
use superdb_vector::{Any, Error as ErrorVec, Null, Record};

use super::BoxEval;
use super::function::Function;
use crate::context::Context;
use crate::error::Result;

/// The deepest a user-defined function may recurse (Go's
/// `MaxStackDepth`).  A call nested deeper returns an error value.
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub const MAX_STACK_DEPTH: usize = 10_000;
/// In a browser, about half the depth at which a recursion overflows the
/// JavaScript engine's stack (see `superdb::MAX_DEPTH`).
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub const MAX_STACK_DEPTH: usize = 500;

/// Compiles a copy of a function's body, for a [`Udf`] that compiles
/// its body when it's called (see [`Udf::pooled`]).
pub type CompileBody = Box<dyn FnMut() -> Result<BoxEval> + Send>;

/// The compiled bodies of a query's recursive calls that aren't running,
/// by key (see [`Udf::pooled`]).  The query owns it; the functions hold
/// it weakly, since the bodies in it hold functions.
#[derive(Default)]
pub struct BodyPool {
    /// The index of each key in `idle`.
    keys: Mutex<HashMap<String, usize>>,
    /// The idle bodies of each key.
    idle: Mutex<Vec<Vec<BoxEval>>>,
}

impl BodyPool {
    /// The index of `key`, which names copies of a body that are the
    /// same, for [`Udf::pooled`].
    pub fn key(&self, key: String) -> usize {
        let mut keys = lock(&self.keys);
        let n = keys.len();
        *keys.entry(key).or_insert(n)
    }

    /// Takes an idle body for the key `k`, if there is one.
    fn checkout(&self, k: usize) -> Option<BoxEval> {
        lock(&self.idle).get_mut(k).and_then(Vec::pop)
    }

    /// Returns `body`, a body for the key `k`, to the pool.
    fn checkin(&self, k: usize, body: BoxEval) {
        let mut idle = lock(&self.idle);
        if idle.len() <= k {
            idle.resize_with(k + 1, Vec::new);
        }
        idle[k].push(body);
    }
}

/// Locks `m`.  A panic while the lock is held is a bug that has already
/// ended the query, so a poisoned lock is taken as is.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A user-defined function, as the [`Function`] of a
/// [`Call`](super::call::Call) (Go's `UDF`).  A call evaluates the body on
/// a record of the arguments, whose fields are named for the parameters.
///
/// Go compiles a function's body once per call site and lets a recursive
/// call re-enter the body it's in, counting how deeply it's nested.  An
/// evaluator here takes `&mut self` and so can't be re-entered: instead a
/// recursive call runs a copy of the body for its depth, taken from the
/// query's [`BodyPool`] and returned when the call is done.  Each copy
/// knows its depth, which is the number of calls of the function Go would
/// have open when it runs, so the depth limit holds as Go's does.  The
/// calls at one depth run one after another, so they share a copy: the
/// copies grow with the depth of the recursion, not with its number of
/// calls.
pub struct Udf {
    rctx: Arc<Context>,
    name: String,
    params: Vec<String>,
    depth: usize,
    body: Body,
    /// The record type of the last call's arguments, by their types: a
    /// call with arguments of the same types reuses it rather than looking
    /// it up in the type context (a hash of the field names and types).
    arg_type: Option<(
        Vec<superdb_vector::types::Type>,
        superdb_vector::types::Type,
    )>,
    /// The function's tag, which names it in the query, for the query's
    /// memo of functions of one argument (see [`Udf::call_memo`]).
    tag: Option<String>,
    /// Compiles another copy of the body, for evaluating it on the values
    /// of a vector on several threads (see [`Udf::set_spread`]).
    spread: Option<CompileBody>,
    /// The copies `spread` compiled.
    copies: Vec<BoxEval>,
    /// Whether the body makes a recursive call, itself or in a function
    /// it calls (see [`Udf::set_recursive`]).
    recursive: bool,
}

/// The values of a vector [`Udf::call_base`] evaluates on its own thread
/// first, timing them.
const SPREAD_HEAD: u32 = 16;

thread_local! {
    /// The calls of recursive bodies made on this thread (see
    /// [`Udf::call_base`]).
    static RECURSIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The least time the values of a vector would take on one thread, from
/// the time of its first ones, for [`Udf::call_base`] to spread them.
const SPREAD_COST: std::time::Duration = std::time::Duration::from_millis(4);

/// A function's body: compiled, or a copy from a pool.
enum Body {
    Compiled(BoxEval),
    Pooled {
        pool: Weak<BodyPool>,
        key: usize,
        compile: CompileBody,
    },
}

impl Udf {
    /// A function with a compiled body (Go's `NewUDF` and setting its
    /// `Body`).  `depth` is 1 plus the number of calls of the function
    /// that are open whenever this one runs.
    pub fn new(
        rctx: &Arc<Context>,
        name: &str,
        params: &[String],
        depth: usize,
        body: BoxEval,
    ) -> Udf {
        Udf::with_body(rctx, name, params, depth, Body::Compiled(body))
    }

    /// A recursive call, whose body is a copy from `pool` under `key` (see
    /// [`BodyPool::key`]), or a new copy from `compile` if no copy is idle.
    /// A call deeper than [`MAX_STACK_DEPTH`] never compiles one.
    pub fn pooled(
        rctx: &Arc<Context>,
        name: &str,
        params: &[String],
        depth: usize,
        pool: Weak<BodyPool>,
        key: usize,
        compile: CompileBody,
    ) -> Udf {
        let body = Body::Pooled { pool, key, compile };
        Udf::with_body(rctx, name, params, depth, body)
    }

    fn with_body(
        rctx: &Arc<Context>,
        name: &str,
        params: &[String],
        depth: usize,
        body: Body,
    ) -> Udf {
        Udf {
            rctx: rctx.clone(),
            name: name.to_string(),
            params: params.to_vec(),
            depth,
            body,
            arg_type: None,
            tag: None,
            spread: None,
            copies: Vec::new(),
            recursive: false,
        }
    }

    /// Evaluates the body on `this`.
    fn eval_body(&mut self, this: &Any) -> Any {
        match &mut self.body {
            Body::Compiled(e) => e.eval(this),
            Body::Pooled { pool, key, compile } => {
                if !this.is_empty() {
                    RECURSIONS.with(|r| r.set(r.get() + 1));
                }
                let pool = pool.upgrade();
                let mut body = match pool.as_ref().and_then(|p| p.checkout(*key)) {
                    Some(body) => body,
                    None => match compile() {
                        Ok(body) => {
                            self.rctx.count_udf_body();
                            body
                        }
                        // It compiled once already, so it can't fail, but
                        // if it did, the call returns its error.
                        Err(err) => {
                            return ErrorVec::new_string(
                                &self.rctx.sctx,
                                err.message(),
                                this.len(),
                            )
                            .into();
                        }
                    },
                };
                let out = body.eval(this);
                if let Some(pool) = pool {
                    pool.checkin(*key, body);
                }
                out
            }
        }
    }
}

impl Function for Udf {
    fn call(&mut self, args: &[Any]) -> Any {
        if self.params.len() == 1
            && self.depth <= MAX_STACK_DEPTH
            && let Some(out) = self.call_memo(&args[0])
        {
            return out;
        }
        if self.params.len() == 1
            && self.depth <= MAX_STACK_DEPTH
            && let Some((distinct, index)) =
                distinct_slots(&args[0]).or_else(|| self.distinct_numbers(&args[0]))
        {
            // Once per distinct value: the body is a function of its
            // argument, so equal arguments give equal results.
            let out = self.call_each(&[distinct]);
            return superdb_vector::pick(&out, &index);
        }
        self.call_each(args)
    }
}

/// The distinct values of a vector whose values repeat, as a view of
/// another vector (after a join, say), a dictionary or a constant shows,
/// under any names: a vector of each value once, picked from `arg` where
/// it first occurs, and for each slot the slot of its value in it.
/// `None` when there's little to gain (fewer than half the slots saved).
fn distinct_slots(arg: &Any) -> Option<(Any, Vec<u32>)> {
    let n = arg.len() as usize;
    if n < 2 {
        return None;
    }
    // The key of each slot: the slot of its value in the vector under.
    let (keys, nkeys): (std::borrow::Cow<'_, [u32]>, usize) = match superdb_vector::under(arg) {
        Any::Const(_) => return Some((superdb_vector::pick(arg, &[0]), vec![0; n])),
        Any::Dict(d) if (d.any.len() as usize) * 2 <= n => (
            d.index
                .iter()
                .map(|&i| u32::from(i))
                .collect::<Vec<_>>()
                .into(),
            d.any.len() as usize,
        ),
        Any::View(v) => (v.index.as_slice().into(), v.any.len() as usize),
        _ => return None,
    };
    // A view of a vector much longer than itself (a row of a subquery,
    // say) is left alone: finding its repeats would cost more than they
    // save.
    if nkeys > 4 * n {
        return None;
    }
    let mut first: Vec<u32> = Vec::new();
    let mut index = Vec::with_capacity(n);
    let mut pos = vec![u32::MAX; nkeys];
    for (i, &k) in keys.iter().enumerate() {
        let p = &mut pos[k as usize];
        if *p == u32::MAX {
            *p = first.len() as u32;
            first.push(i as u32);
        }
        index.push(*p);
    }
    if first.len() * 2 > n {
        return None;
    }
    Some((superdb_vector::pick(arg, &first), index))
}

/// The address of the vector `v` holds, to tell whether two views see
/// the same vector.
pub(crate) fn vec_addr(v: &Any) -> Option<usize> {
    fn a<T>(x: &std::sync::Arc<T>) -> Option<usize> {
        Some(std::sync::Arc::as_ptr(x) as usize)
    }
    match v {
        Any::Int(x) => a(x),
        Any::Uint(x) => a(x),
        Any::Float(x) => a(x),
        Any::Bool(x) => a(x),
        Any::Bytes(x) => a(x),
        Any::String(x) => a(x),
        Any::Record(x) => a(x),
        Any::Array(x) => a(x),
        Any::Set(x) => a(x),
        Any::Map(x) => a(x),
        Any::Union(x) => a(x),
        Any::Dynamic(x) => a(x),
        Any::Named(x) => a(x),
        Any::Option(x) => a(x),
        Any::Dict(x) => a(x),
        Any::Error(x) => a(x),
        _ => None,
    }
}

/// `arg` with the vector under its names replaced by `inner`.
fn rewrap(arg: &Any, inner: Any) -> Any {
    match arg {
        Any::Named(n) => superdb_vector::Named::new(n.typ.clone(), rewrap(&n.any, inner)).into(),
        _ => inner,
    }
}

impl Udf {
    /// Sets the function's tag, which names it in the query (see
    /// [`Udf::call_memo`]).
    pub fn set_tag(&mut self, tag: &str) {
        self.tag = Some(tag.to_string());
    }

    /// The function on a view of a vector (the rows of a join's other
    /// side, batch after batch, say): evaluated once on each value of
    /// that vector, the first time, and the results picked for this view
    /// and the next views of the same vector, on every thread.  The
    /// query keeps the last vector of each function (and so its address
    /// can't be reused).  `None` for another argument, or a new vector
    /// not shorter than the view.
    fn call_memo(&mut self, arg: &Any) -> Option<Any> {
        let tag = self.tag.as_ref()?;
        let Any::View(v) = superdb_vector::under(arg) else {
            return None;
        };
        let addr = vec_addr(&v.any)?;
        let last = lock(&self.rctx.udf_memo).get(tag).cloned();
        let relaxed = std::sync::atomic::Ordering::Relaxed;
        if let Some(m) = &last
            && vec_addr(&m.base) == Some(addr)
        {
            m.saved.fetch_add(u64::from(arg.len()), relaxed);
            return Some(superdb_vector::pick(&m.out, &v.index));
        }
        // A vector shorter than the view (whose values then repeat) is
        // evaluated whole.  One as long or longer (a branch of a
        // conditional, the row of a subquery) only while that has paid:
        // while the calls that found the function's vectors saved at
        // least the values they were evaluated at beyond their views.
        let (n, len) = (arg.len(), v.any.len());
        let (saved, extra) = match &last {
            Some(m) => (m.saved.load(relaxed), m.extra),
            None => (0, 0),
        };
        if len >= n && (len > n.max(2048) || saved < extra) {
            return None;
        }
        let tag = tag.clone();
        let out = self.call_base(rewrap(arg, v.any.clone()));
        let picked = superdb_vector::pick(&out, &v.index);
        let more = if len >= n { u64::from(len - n) + 1 } else { 0 };
        let entry = crate::context::MemoEntry {
            base: v.any.clone(),
            out,
            saved: std::sync::atomic::AtomicU64::new(saved),
            extra: extra + more,
        };
        lock(&self.rctx.udf_memo).insert(tag, Arc::new(entry));
        Some(picked)
    }

    /// Marks the function as one whose body makes a recursive call, itself
    /// or in a function it calls: a call on a vector of integers is then
    /// evaluated once per distinct integer (see [`Udf::distinct_numbers`]).
    pub fn set_recursive(&mut self) {
        self.recursive = true;
    }

    /// For a function that recurses, the distinct values of a vector of
    /// integers, as [`distinct_slots`] gives them, found by hashing (a
    /// recursion costs far more per value than a hash).  `None` for any
    /// other function or vector, or when fewer than half the slots are
    /// saved.
    fn distinct_numbers(&self, arg: &Any) -> Option<(Any, Vec<u32>)> {
        if !self.recursive || arg.len() < 2 {
            return None;
        }
        let Any::Int(v) = arg else {
            return None;
        };
        let n = v.values.len();
        let mut seen: HashMap<i64, u32> = HashMap::with_capacity(n.min(1024));
        let mut first: Vec<u32> = Vec::new();
        let mut index = Vec::with_capacity(n);
        for (i, &x) in v.values.iter().enumerate() {
            let p = *seen.entry(x).or_insert_with(|| {
                first.push(i as u32);
                (first.len() - 1) as u32
            });
            index.push(p);
            if first.len() * 2 > n {
                return None;
            }
        }
        Some((superdb_vector::pick(arg, &first), index))
    }

    /// Lets the function evaluate its body on the values of a vector on
    /// several threads (see [`Udf::call_base`]), with copies of the body
    /// that `compile` makes.
    pub fn set_spread(&mut self, compile: CompileBody) {
        self.spread = Some(compile);
    }

    /// Evaluates the body on each value of `base`, the vector under the
    /// views of a memoized call (see [`Udf::call_memo`]).  Its first
    /// [`SPREAD_HEAD`] values are evaluated on this thread and timed;
    /// when the rest would take at least [`SPREAD_COST`] on one thread,
    /// it is cut into pieces that copies of the body evaluate on the
    /// query's threads, put back in order: small pieces, or one per
    /// thread when the first values made a recursive call.  Not when the query runs on
    /// one thread, nor on a thread that already evaluates pieces of a
    /// spread operator or function: those threads are busy.  The results
    /// are those of the body on the whole vector, value for value.
    fn call_base(&mut self, base: Any) -> Any {
        let n = base.len();
        let nthreads = crate::op::parallel::threads();
        if self.spread.is_none()
            || nthreads <= 1
            || n < 4 * SPREAD_HEAD
            || self.depth > MAX_STACK_DEPTH
            || crate::op::parallel::in_worker()
            || !matches!(self.body, Body::Compiled(_))
        {
            return self.call_each(&[base]);
        }
        let this = self.this_of(&[base]);
        let cut = crate::op::parallel::cut;
        let head: Vec<u32> = (0..SPREAD_HEAD).collect();
        let start = std::time::Instant::now();
        let calls = RECURSIONS.with(|r| r.get());
        let first = self.eval_body(&cut(&this, &head));
        let rest = n - SPREAD_HEAD;
        // A recursion on the first values: one piece per thread.  A
        // recursion evaluates the values of a vector together, each of its
        // calls shared by the values still recursing, and every piece makes
        // those calls again.
        let recursed = RECURSIONS.with(|r| r.get()) != calls;
        if start.elapsed() * (rest / SPREAD_HEAD) < SPREAD_COST {
            return self.eval_body(&this);
        }
        while self.copies.len() + 1 < nthreads {
            let Some(compile) = self.spread.as_mut() else {
                break;
            };
            match compile() {
                Ok(body) => self.copies.push(body),
                Err(_) => break,
            }
        }
        let Body::Compiled(main) = &mut self.body else {
            return self.eval_body(&this);
        };
        let mut bodies: Vec<&mut BoxEval> = vec![main];
        bodies.extend(self.copies.iter_mut());
        // Pieces of a few values each, taken in turn, so that the threads
        // finish together when values cost unevenly; after a recursion, one
        // piece per thread.
        let per = if recursed { 1 } else { 32 };
        let piece = rest.div_ceil(bodies.len() as u32 * per).max(1);
        let npieces = rest.div_ceil(piece);
        let next = std::sync::atomic::AtomicU32::new(0);
        let this = &this;
        let next = &next;
        let mut outs: Vec<(u32, Any)> = std::thread::scope(|s| {
            let handles: Vec<_> = bodies
                .into_iter()
                .map(|body| {
                    s.spawn(move || {
                        crate::op::parallel::mark_worker();
                        let mut got = Vec::new();
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= npieces {
                                break;
                            }
                            let lo = SPREAD_HEAD + i * piece;
                            let index: Vec<u32> = (lo..(lo + piece).min(n)).collect();
                            got.push((i, body.eval(&cut(this, &index))));
                        }
                        got
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
                .collect()
        });
        self.rctx.count_udf_pieces(outs.len());
        outs.sort_by_key(|(i, _)| *i);
        let mut parts = vec![first];
        parts.extend(outs.into_iter().map(|(_, o)| o));
        crate::expr::chunked::concat(parts)
    }

    /// Evaluates the body on the record of `args`, slot by slot.
    fn call_each(&mut self, args: &[Any]) -> Any {
        let n = args[0].len();
        if self.depth > MAX_STACK_DEPTH {
            let msg = format!("stack overflow in function {:?}", self.name);
            return ErrorVec::new_string(&self.rctx.sctx, &msg, n).into();
        }
        let this = self.this_of(args);
        self.eval_body(&this)
    }

    /// The value of `this` for the body: the record of `args`, whose
    /// fields are named for the parameters.
    fn this_of(&mut self, args: &[Any]) -> Any {
        let n = args[0].len();
        let sctx = &self.rctx.sctx;
        // With no parameters, the call's only argument is `this`, which
        // gives the length.
        if self.params.is_empty() {
            return Null::new(n).into();
        }
        let types: Vec<_> = args
            .iter()
            .take(self.params.len())
            .map(|a| a.typ())
            .collect();
        let typ = match &self.arg_type {
            Some((t, typ)) if *t == types => typ.clone(),
            _ => {
                let fields = self
                    .params
                    .iter()
                    .zip(&types)
                    .map(|(p, t)| Field::new(p.clone(), t.clone()))
                    .collect();
                let typ = sctx.must_lookup_type_record(fields);
                self.arg_type = Some((types, typ.clone()));
                typ
            }
        };
        Record::new(typ, args.to_vec(), n).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use superdb_vector::{Int, View};

    fn ints(v: &Any) -> Vec<i64> {
        (0..v.len())
            .map(|s| superdb_vector::int_value(v, s))
            .collect()
    }

    #[test]
    fn distinct_slots_of_a_view() {
        let base: Any = Int::new(superdb::Type::INT64, vec![10, 20, 30]).into();
        let view: Any = View::new(base.clone(), vec![2, 0, 2, 2, 0, 2]).into();
        let (distinct, index) = distinct_slots(&view).unwrap();
        assert_eq!(ints(&distinct), [30, 10]);
        assert_eq!(index, [0, 1, 0, 0, 1, 0]);
        // Nothing to gain: every slot distinct.
        let view: Any = View::new(base, vec![2, 0, 1]).into();
        assert!(distinct_slots(&view).is_none());
    }
}
