//! The `map` function (Go's `runtime/expr/mapcall.go`).

use std::sync::Arc;

use superdb_vector::{
    APPLY_RIP_SUPERS, APPLY_RIP_UNIONS, Any, Array, Error as ErrorVec, Map, pick, under,
    unwrap_view_or_const,
};

use super::listexpr::merge_into_one;
use super::{BoxEval, CATCH_ALL, CATCH_WRAP_ERROR, Evaluator, apply_all, catch_first};
use crate::context::Context;

/// `map(e, f)`, which applies the function `f` to each element of the
/// array or set `e` (Go's `mapCall`).  `lambda` is a call of `f` on
/// `this`, which is evaluated on the elements of all the values of `e` at
/// once.  Elements whose results differ in type make a union element
/// type.
///
/// With a depth `n` above 1 (`map_at(e, n, f)`, not in Go), `f` is
/// called on the elements at depth `n`: the arrays, sets and maps above
/// them are taken apart level by level, `f` is evaluated once on all the
/// elements of the last level, and the levels are put back together.  A
/// map's keys are kept and `f` is called on its values.
pub struct MapCall {
    rctx: Arc<Context>,
    expr: BoxEval,
    lambda: BoxEval,
    depth: usize,
    /// Whether it's `map_at`, which also goes through maps.
    at: bool,
    /// The lambda fused, if it can be (see [`super::fused`]).
    fused: Option<super::fused::Fused>,
}

impl MapCall {
    /// Go's `NewMapCall`.
    pub fn new(rctx: &Arc<Context>, expr: BoxEval, lambda: BoxEval) -> MapCall {
        MapCall {
            rctx: rctx.clone(),
            expr,
            lambda,
            depth: 1,
            at: false,
            fused: None,
        }
    }

    /// Sets the fused form of the lambda, tried first on each chunk of
    /// elements.
    pub fn set_fused(&mut self, f: super::fused::Fused) {
        self.fused = Some(f);
    }

    /// The call with `f` applied at depth `depth` (`map_at`).
    pub fn at_depth(mut self, depth: usize) -> MapCall {
        self.depth = depth.max(1);
        self.at = true;
        self
    }

    /// Go's `mapCall.eval`, on a vector of one type, with `depth` levels
    /// to go down.
    fn eval_one(&mut self, vecs: &[Any], depth: usize) -> Any {
        let rctx = self.rctx.clone();
        let sctx = &rctx.sctx;
        let name = if self.at { "map_at" } else { "map" };
        // An error inside the value (one map_at$args put there, say) is
        // kept as it is.
        let opts = if depth < self.depth {
            CATCH_ALL & !CATCH_WRAP_ERROR
        } else {
            CATCH_ALL
        };
        if let Some(vec) = catch_first(sctx, opts, vecs, name) {
            return vec;
        }
        let (vec, index) = unwrap_view_or_const(under(&vecs[0]));
        let (offsets, values, keys) = match vec {
            Any::Array(a) => (&a.offsets, &a.values, None),
            Any::Set(s) => (&s.offsets, &s.values, None),
            Any::Map(m) if self.at => (&m.offsets, &m.values, Some(&m.keys)),
            _ if !self.at => {
                return ErrorVec::new_wrapped(sctx, "map: expected array or set value", &vecs[0])
                    .into();
            }
            _ => {
                let msg = format!(
                    "map_at: depth {} is deeper than the value's arrays, sets and maps",
                    self.depth
                );
                return ErrorVec::new_wrapped(sctx, &msg, &vecs[0]).into();
            }
        };
        let compact = compact_view(offsets, values, index.as_deref());
        let keys = match (&compact, keys) {
            (Some(_), Some(k)) => Some(pick(k, &view_elems(offsets, index.as_deref().unwrap()))),
            (_, k) => k.cloned(),
        };
        let (offsets, values, index) = match &compact {
            Some((o, v)) => (o, v, None),
            None => (offsets, values, index),
        };
        let mut inner = if depth > 1 {
            apply_all(
                APPLY_RIP_UNIONS | APPLY_RIP_SUPERS,
                |vecs| self.eval_one(vecs, depth - 1),
                vec![values.clone()],
            )
        } else {
            // The function is evaluated on chunks of the elements, so the
            // intermediate values of a large vector of elements aren't all
            // held at once.
            let lambda = &mut self.lambda;
            let fused = &mut self.fused;
            super::chunked::eval_chunks(values, super::chunked::CHUNK_ELEMS, |v| {
                match fused.as_mut().and_then(|f| f.eval(v)) {
                    Some(out) => out,
                    None => lambda.eval(v),
                }
            })
        };
        if let Any::Dynamic(d) = &inner {
            inner = merge_into_one(sctx, d.tags.clone(), d.values.clone());
        }
        let out: Any = match vec {
            Any::Array(_) => {
                let typ = sctx.lookup_type_array(&inner.typ());
                Array::new(typ, offsets.clone(), inner).into()
            }
            Any::Map(m) => {
                let keys = keys.expect("a map's keys");
                let typ = sctx.lookup_type_map(&m.keys.typ(), &inner.typ());
                Map::new(typ, offsets.clone(), keys, inner).into()
            }
            _ => {
                let typ = sctx.lookup_type_set(&inner.typ());
                superdb_vector::normalize_set(typ, offsets.clone(), inner).into()
            }
        };
        match index {
            Some(index) => pick(&out, &index),
            None => out,
        }
    }
}

impl Evaluator for MapCall {
    fn eval(&mut self, this: &Any) -> Any {
        let vec = self.expr.eval(this);
        let depth = self.depth;
        apply_all(
            APPLY_RIP_UNIONS | APPLY_RIP_SUPERS,
            |vecs| self.eval_one(vecs, depth),
            vec![vec],
        )
    }
}

/// For the offsets and values of an array or set vector under a view
/// that shows fewer rows than it has (one row of a subquery, say), the
/// offsets and values of the rows shown, so a function of the elements is
/// evaluated on those only.  `None` if there's no such view.
/// The positions of the elements of the rows `index` shows, in order.
pub(crate) fn view_elems(offsets: &[u32], index: &[u32]) -> Vec<u32> {
    let mut elems = Vec::new();
    for &row in index {
        elems.extend(offsets[row as usize]..offsets[row as usize + 1]);
    }
    elems
}

pub(crate) fn compact_view(
    offsets: &[u32],
    values: &Any,
    index: Option<&[u32]>,
) -> Option<(Vec<u32>, Any)> {
    let ix = index?;
    if ix.len() >= offsets.len().saturating_sub(1) {
        return None;
    }
    let mut new_offsets = Vec::with_capacity(ix.len() + 1);
    new_offsets.push(0u32);
    let mut elems = Vec::new();
    for &row in ix {
        elems.extend(offsets[row as usize]..offsets[row as usize + 1]);
        new_offsets.push(elems.len() as u32);
    }
    Some((new_offsets, pick(values, &elems)))
}
