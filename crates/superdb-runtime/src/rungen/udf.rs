//! rungen for user-defined functions, `map` and materialized queries
//! (Go's `compileVamUDFCall`, `compileVamMapCallExpr` and
//! `compileMaterializedScan`, with the parts of `init` that set them up).
//!
//! The semantic pass specializes each function for the functions passed
//! to it as arguments, so the DAG's functions are first order: a call
//! names its function by tag, and a lambda is just another function.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use superdb_dag as dag;

use super::Builder;
use crate::error::{Error, Result};
use crate::expr::BoxEval;
use crate::expr::mapcall::MapCall;
use crate::expr::udf::{BodyPool, Udf};
use crate::op::materialized::Materialized;
use crate::vio::BoxPuller;

/// The materialized queries built so far, indexed by
/// [`dag::MaterializedScan::tag`] (Go's `materialized`).
type MaterializedTable = Mutex<Vec<Option<Arc<Materialized>>>>;

/// What a query's functions and materialized queries build, which the
/// query owns (see [`Builder::take_state`]).  Everything else refers to
/// it weakly: the bodies of recursive calls are compiled by builders
/// that the functions in the pool and in the materialized queries hold,
/// so a strong reference would make a cycle and leak the query.
pub struct QueryState {
    pool: Arc<BodyPool>,
    materialized: Arc<MaterializedTable>,
}

/// What a query's functions and materialized queries need at build time,
/// shared by the [`Builder`] and the builders that compile the bodies of
/// recursive calls when they run.
#[derive(Clone, Default)]
pub(super) struct Defs {
    /// The functions by tag (Go's `funcs`).
    funcs: Arc<HashMap<String, dag::FuncDef>>,
    /// The materialized queries' bodies, indexed by
    /// [`dag::MaterializedScan::tag`] (Go's `materializedDefs`).
    materialized_defs: Arc<Vec<dag::MaterializedDef>>,
    /// The query's [`QueryState`]'s materialized queries.
    materialized: Weak<MaterializedTable>,
    /// The query's [`QueryState`]'s pool of the bodies of recursive calls
    /// not running (see [`Udf`]).
    pool: Weak<BodyPool>,
    /// Whether a function of the query has state or effects (see
    /// [`super::has_state`]), once known.
    stateful: Arc<std::sync::OnceLock<bool>>,
}

impl Defs {
    /// Go's `init`, for the functions and materialized queries, with the
    /// state the query will own.
    pub(super) fn new(
        funcs: &[dag::FuncDef],
        materialized_defs: &[dag::MaterializedDef],
    ) -> (Defs, QueryState) {
        let state = QueryState {
            pool: Arc::new(BodyPool::default()),
            materialized: Arc::new(Mutex::new(vec![None; materialized_defs.len()])),
        };
        let defs = Defs {
            funcs: Arc::new(funcs.iter().map(|f| (f.tag.clone(), f.clone())).collect()),
            materialized_defs: Arc::new(materialized_defs.to_vec()),
            materialized: Arc::downgrade(&state.materialized),
            pool: Arc::downgrade(&state.pool),
            stateful: Arc::default(),
        };
        (defs, state)
    }

    /// The function `tag` names, if it's a user-defined function.
    pub(super) fn func(&self, tag: &str) -> Option<&dag::FuncDef> {
        self.funcs.get(tag)
    }

    /// Whether `tag` names a user-defined function.
    pub(super) fn is_func(&self, tag: &str) -> bool {
        self.funcs.contains_key(tag)
    }

    /// The functions' definitions, as text, for
    /// [`Builder::parallel_work`] to search.
    pub(super) fn funcs_debug(&self) -> String {
        let mut tags: Vec<_> = self.funcs.keys().collect();
        tags.sort();
        tags.iter()
            .map(|t| format!("{:?}", self.funcs[*t]))
            .collect()
    }

    /// Whether a function of the query has state or effects (see
    /// [`super::has_state`]): the text of every function is searched once.
    pub(super) fn funcs_have_state(&self) -> bool {
        *self
            .stateful
            .get_or_init(|| super::has_state(&self.funcs_debug()))
    }

    /// Whether the body of the function `tag` is a correlated subquery,
    /// which runs once per row.
    pub(super) fn body_is_subquery(&self, tag: &str) -> bool {
        matches!(
            self.funcs.get(tag).and_then(|f| f.expr.as_ref()),
            Some(dag::Expr::SubqueryExpr(s)) if !s.materialized
        )
    }
}

/// The error for building part of a query that has ended.
fn ended() -> Error {
    Error::new("internal error: query ended")
}

impl Builder {
    /// Go's `compileVamUDFCall`: the function `tag` names, with its body
    /// compiled.
    ///
    /// Go compiles a function's body once per call site, and a recursive
    /// call inside the body calls the function being compiled, re-entering
    /// its body.  Here `udf_depths` holds, for each function whose body is
    /// being compiled, the depth of that copy, and a call to one of them
    /// gets a copy of the body, one deeper, that is compiled when it's
    /// first called and kept in the query's pool for later calls at that
    /// depth (see [`Udf`] and its `MAX_STACK_DEPTH`).
    pub(super) fn compile_udf(&mut self, tag: &str) -> Result<Udf> {
        let Some(f) = self.defs.funcs.get(tag).cloned() else {
            return Err(Error::new(format!(
                "internal error: no function with tag {tag}"
            )));
        };
        let open = self.udf_depths.get(tag).copied();
        let depth = open.unwrap_or(0) + 1;
        if open.is_some() {
            let mut b = self.fork();
            b.udf_depths.insert(tag.to_string(), depth);
            // Copies of the body compiled with the same open calls are
            // the same, so they share a key.
            let mut open: Vec<_> = b.udf_depths.iter().collect();
            open.sort();
            let pool = self.defs.pool.upgrade().ok_or_else(ended)?;
            let key = pool.key(format!("{tag}:{open:?}"));
            // A call past MAX_STACK_DEPTH returns an error without
            // compiling the body.
            let compile = Box::new(move || b.compile_expr_opt(&f.expr));
            let pool = Arc::downgrade(&pool);
            self.recurses = true;
            return Ok(Udf::pooled(
                &self.rctx, &f.name, &f.params, depth, pool, key, compile,
            ));
        }
        self.udf_depths.insert(tag.to_string(), depth);
        let binds = std::mem::take(&mut self.binds_names);
        let recurses = std::mem::take(&mut self.recurses);
        let body = self.compile_expr_opt(&f.expr);
        let body_binds = self.binds_names;
        let body_recurses = self.recurses;
        self.binds_names |= binds;
        self.recurses |= recurses;
        self.udf_depths.remove(tag);
        let mut udf = Udf::new(&self.rctx, &f.name, &f.params, depth, body?);
        udf.set_tag(tag);
        // More copies of the body, compiled as this one, for evaluating it
        // on the values of a vector on several threads (see
        // `Udf::set_spread`), when nothing in the query has state.  Not
        // when the body makes a recursive call: a recursion evaluates the
        // values of a vector together, its calls shared by all of them,
        // and pieces of the vector would each make them again (a pairwise
        // sum over 58,060 arrays took twice as long on two threads).
        if f.params.len() == 1
            && crate::op::parallel::threads() > 1
            && !body_binds
            && !body_recurses
            && !self.defs.funcs_have_state()
        {
            let mut b = self.fork();
            b.udf_depths.insert(tag.to_string(), depth);
            udf.set_spread(Box::new(move || b.compile_expr_opt(&f.expr)));
        }
        Ok(udf)
    }

    /// A builder for compiling the body of a recursive call when it runs:
    /// it shares this one's query and definitions.
    pub(super) fn fork(&self) -> Builder {
        let mapper = self
            .typedefs
            .as_ref()
            .map(|defs| superdb::TypeDefsMapper::new(self.sctx(), defs.clone()));
        Builder {
            rctx: self.rctx.clone(),
            env: self.env.clone(),
            outputs: self.outputs.clone(),
            typedefs: self.typedefs.clone(),
            mapper,
            defs: self.defs.clone(),
            udf_depths: self.udf_depths.clone(),
            state: None,
            deletes: self.deletes.clone(),
            db: self.db.clone(),
            progress: self.progress.clone(),
            nested: self.nested,
            binds_names: false,
            recurses: false,
        }
    }

    /// Go's `compileVamMapCallExpr`.
    pub(super) fn compile_map_call(&mut self, m: &dag::MapCallExpr) -> Result<BoxEval> {
        let e = self.compile_expr_opt(&m.expr)?;
        let Some(lambda) = &m.lambda else {
            return Err(Error::new("null expression not allowed"));
        };
        let fused = self.fuse_lambda(lambda);
        let lambda = self.compile_call(lambda)?;
        let mut call = MapCall::new(&self.rctx, e, lambda);
        if let Some(f) = fused {
            call.set_fused(f);
        }
        Ok(Box::new(match m.depth {
            Some(d) => call.at_depth(d.max(1) as usize),
            None => call,
        }))
    }

    /// Go's `compileMaterializedScan`: a scan of the materialized query
    /// `tag`, whose body is built for its first scan.
    pub(super) fn compile_materialized_scan(&mut self, tag: i64) -> Result<BoxPuller> {
        let i = usize::try_from(tag)
            .ok()
            .filter(|&i| i < self.defs.materialized_defs.len())
            .ok_or_else(|| {
                Error::new(format!(
                    "internal error: no materialized query with tag {tag}"
                ))
            })?;
        let table = self.defs.materialized.upgrade().ok_or_else(ended)?;
        if let Some(m) = &lock(&table)[i] {
            return Ok(Box::new(m.new_puller()));
        }
        // The lock isn't held while the body compiles, since the body may
        // scan another materialized query.
        let defs = self.defs.materialized_defs.clone();
        let exits = self.compile_seq(&defs[i].body, Vec::new())?;
        let body = super::need(self.combine(exits))?;
        let m = lock(&table)[i]
            .get_or_insert_with(|| Materialized::new(body))
            .clone();
        Ok(Box::new(m.new_puller()))
    }

    /// The state the query owns (see [`QueryState`]), which the builder
    /// holds until the query takes it.
    pub fn take_state(&mut self) -> Option<QueryState> {
        self.state.take()
    }
}

/// Locks `m`.  Building panics only on a bug, which has already ended
/// the query, so a poisoned lock is taken as is.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
