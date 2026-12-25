//! Functions over the elements of arrays and sets, vectorized over all the
//! rows of a vector at once.  (Not in Go: an extension of this engine.)
//!
//! * `range(n)` and `range(start, end)`: the array of the integers from
//!   `start` (0 for `range(n)`) to `end - 1`, empty if `end <= start`.
//! * `reduce(v, &agg)`: the aggregate function `agg` (sum, min, max, and,
//!   or, count, avg, collect, union, any, ...) over the elements of the
//!   array or set `v`, each row its own group.  The compiler passes the
//!   aggregate's name as a string.  An empty array gives what the
//!   aggregate gives for a group without values.
//!   `reduce(v, &agg, n)` aggregates all the elements at depth `n` of each
//!   row (1 is `v`'s elements, 2 the elements of those, ...), the arrays,
//!   sets and maps above them flattened.
//! * `reverse(v)` and `reverse(v, n)`: the array `v` with its elements in
//!   the reverse order, or with the order of the elements at depth `n`
//!   reversed within each array that holds them.
//! * `pairs(v)` and `pairs(v, closed)`: the consecutive elements of the
//!   array or set `v` as two-element arrays, `[[v[0],v[1]],[v[1],v[2]],...]`,
//!   and, if `closed`, `[v[n-1],v[0]]` last.
//! * `search_sorted(a, v)`: the number of elements of the sorted array `a`
//!   less than `v`, found by binary search: where `v` would be inserted to
//!   keep `a` sorted, before the elements equal to it.  `a` holds numbers
//!   and `v` is a number (compared as float64 unless both are int64), or
//!   both are strings (compared byte by byte).
//! * [`MAP_ARGS`] and [`MAP_ARGS_AT`]: the elements of `v` (at depth `n`
//!   for the second) paired with the row's other arguments,
//!   `{e:element,a0:arg0,a1:arg1,...}`, so `map(v, &f, args...)` and
//!   `map_at(v, n, &f, args...)` can call `f` on each element and the
//!   row's arguments.  The compiler calls them; they aren't meant to be
//!   called by name.

use std::sync::Arc;

use superdb::Field;
use superdb_vector::{
    APPLY_RIP_SUPERS, APPLY_RIP_UNIONS, Any, ApplyOpt, Array, Error as ErrorVec, Int, Kind, Map,
    Record, Set, add_no_rip, pick, string_value, under, unwrap_view_or_const,
};

use super::{Function, Spec};
use crate::context::Context;
use crate::expr::agg::{BoxAgg, Pattern, new_pattern};
use crate::expr::listexpr::merge_into_one;
use crate::expr::mapcall::{compact_view, view_elems};
use crate::expr::{CATCH_ALL, CATCH_ERROR, apply_all, catch_first};
use crate::op::aggregate::consume_in_order;

/// The name of the function `map(v, &f, args...)` compiles its first
/// argument into (see the module comment).  It can't be written in a
/// query.
pub const MAP_ARGS: &str = "map$args";

/// What `map_at(v, n, &f, args...)` compiles its first argument into:
/// `map$args_at(v, n, args...)`.
pub const MAP_ARGS_AT: &str = "map$args_at";

/// The deepest `reduce`, `reverse` and `map_at` go (as the compiler's
/// `MAX_DEPTH`).
const MAX_DEPTH: i64 = 32;

/// The most elements `range` makes for one row.
const MAX_RANGE: i64 = 1 << 26;

/// The function `name` if it's one of this module's.
pub(super) fn lookup(rctx: &Arc<Context>, name: &str) -> Option<Spec> {
    let rctx = rctx.clone();
    Some(match name {
        "range" => Spec::new(Range { rctx }, 1, 2),
        "reduce" => Spec::new(Reduce { rctx, agg: None }, 2, 3),
        "reverse" => Spec::new(Reverse { rctx }, 1, 2),
        "pairs" => Spec::new(Pairs { rctx }, 1, 2),
        "search_sorted" => Spec::new(SearchSorted { rctx }, 2, 2),
        MAP_ARGS => Spec::new(MapArgs { rctx, depth: false }, 2, -1),
        MAP_ARGS_AT => Spec::new(MapArgs { rctx, depth: true }, 3, -1),
        _ => return None,
    })
}

/// `range(n)`, `range(start, end)`.
pub struct Range {
    rctx: Arc<Context>,
}

impl Function for Range {
    fn call(&mut self, args: &[Any]) -> Any {
        let sctx = &self.rctx.sctx;
        if let Some(vec) = catch_first(sctx, CATCH_ALL, args, "range") {
            return vec;
        }
        for a in args {
            if !matches!(a.kind(), Kind::Int | Kind::Uint) {
                return ErrorVec::new_wrapped(sctx, "range: integer arguments required", a).into();
            }
        }
        let n = args[0].len();
        let int_at = |v: &Any, slot: u32| -> i64 {
            match v.kind() {
                Kind::Int => superdb_vector::int_value(v, slot),
                _ => i64::try_from(superdb_vector::uint_value(v, slot)).unwrap_or(i64::MAX),
            }
        };
        let mut offsets = Vec::with_capacity(n as usize + 1);
        offsets.push(0u32);
        let mut values: Vec<i64> = Vec::new();
        let mut too_big = Vec::new();
        for slot in 0..n {
            let (start, end) = match args.len() {
                1 => (0, int_at(&args[0], slot)),
                _ => (int_at(&args[0], slot), int_at(&args[1], slot)),
            };
            let len = end.saturating_sub(start).max(0);
            if len > MAX_RANGE || values.len() as i64 + len > u32::MAX as i64 {
                too_big.push(slot);
            } else {
                values.extend(start..end);
            }
            offsets.push(values.len() as u32);
        }
        let typ = sctx.lookup_type_array(&superdb::Type::INT64);
        let out: Any =
            Array::new(typ, offsets, Int::new(superdb::Type::INT64, values).into()).into();
        if too_big.is_empty() {
            return out;
        }
        // Rows with too many elements are errors.
        let mut tags = vec![0u32; n as usize];
        for &s in &too_big {
            tags[s as usize] = 1;
        }
        let errs: Any =
            ErrorVec::new_wrapped(sctx, "range: too many elements", &pick(&args[0], &too_big))
                .into();
        let d: Any = superdb_vector::Dynamic::new(tags, vec![out, errs]).into();
        superdb_vector::merge_same_types(&superdb_vector::stitch_vec(&d))
    }
}

/// `reduce(v, &agg)`, called as `reduce(v, "agg")`.
pub struct Reduce {
    rctx: Arc<Context>,
    /// The aggregate's pattern, for the name it was made for.
    agg: Option<(String, Pattern)>,
}

impl Reduce {
    fn pattern(&mut self, name: &str) -> Result<Pattern, String> {
        if let Some((n, p)) = &self.agg
            && n == name
        {
            return Ok(p.clone());
        }
        let p = new_pattern(&self.rctx, name, false, true, &[]).map_err(|e| e.to_string())?;
        self.agg = Some((name.to_string(), p.clone()));
        Ok(p)
    }
}

impl Function for Reduce {
    fn call(&mut self, args: &[Any]) -> Any {
        let rctx = self.rctx.clone();
        let sctx = &rctx.sctx;
        if let Some(vec) = catch_first(sctx, CATCH_ALL, &args[..1], "reduce") {
            return vec;
        }
        if args[1].kind() != Kind::String {
            return ErrorVec::new_wrapped(sctx, "reduce: aggregate name required", &args[1]).into();
        }
        // The compiler gives a constant name.
        let name = string_value(&args[1], 0).into_owned();
        let pattern = match self.pattern(&name) {
            Ok(p) => p,
            Err(msg) => {
                return ErrorVec::new_wrapped(sctx, &format!("reduce: {msg}"), &args[1]).into();
            }
        };
        let (vec, index) = unwrap_view_or_const(under(&args[0]));
        let (offsets, values) = match vec {
            Any::Array(a) => (&a.offsets, &a.values),
            Any::Set(s) => (&s.offsets, &s.values),
            Any::Map(m) => (&m.offsets, &m.values),
            _ => {
                return ErrorVec::new_wrapped(sctx, "reduce: array or set required", &args[0])
                    .into();
            }
        };
        let compact = compact_view(offsets, values, index.as_deref());
        let (offsets, values, index) = match &compact {
            Some((o, v)) => (o, v, None),
            None => (offsets, values, index),
        };
        let depth = match args.get(2) {
            None => 1,
            Some(d) => match depth_arg(d) {
                Some(d) => d,
                None => {
                    let msg = format!("reduce: depth must be an integer from 1 to {MAX_DEPTH}");
                    return ErrorVec::new_wrapped(sctx, &msg, d).into();
                }
            },
        };
        let flat;
        let (offsets, values) = if depth > 1 {
            match flatten_levels(offsets, values, depth - 1) {
                Ok(f) => {
                    flat = f;
                    (&flat.0, &flat.1)
                }
                Err(level) => {
                    let msg = format!(
                        "reduce: the elements at depth {level} are not all arrays, sets or maps"
                    );
                    return ErrorVec::new_wrapped(sctx, &msg, &args[0]).into();
                }
            }
        } else {
            (offsets, values)
        };
        let nrows = offsets.len() as u32 - 1;
        let mut groups = Vec::with_capacity(values.len() as usize);
        for r in 0..nrows {
            let (a, b) = (offsets[r as usize], offsets[r as usize + 1]);
            groups.extend(std::iter::repeat_n(r, (b - a) as usize));
        }
        let mut f: BoxAgg = pattern();
        f.resize(nrows);
        let arg = if f.no_rip() {
            add_no_rip(Some(values)).unwrap_or_else(|| values.clone())
        } else {
            values.clone()
        };
        if !groups.is_empty() {
            let res = consume_in_order(&arg, None, |range, v| {
                f.consume(&groups[range], v);
                Ok(())
            });
            if let Err(err) = res {
                return ErrorVec::new_string(sctx, &err.to_string(), args[0].len()).into();
            }
        }
        let out = f.result(&rctx);
        match index {
            Some(index) => pick(&out, &index),
            None => out,
        }
    }
}

/// The elements of an array or set paired with the row's other arguments
/// (see [`MAP_ARGS`] and [`MAP_ARGS_AT`]).
pub struct MapArgs {
    rctx: Arc<Context>,
    /// Whether the second argument is a depth.
    depth: bool,
}

impl Function for MapArgs {
    fn call(&mut self, args: &[Any]) -> Any {
        let sctx = &self.rctx.sctx;
        if !self.depth {
            return pair_args(sctx, &args[0], &args[1..], 1, 1);
        }
        let Some(depth) = depth_arg(&args[1]) else {
            let msg = format!("map_at: depth must be an integer from 1 to {MAX_DEPTH}");
            return ErrorVec::new_wrapped(sctx, &msg, &args[1]).into();
        };
        let mut a = vec![args[0].clone()];
        a.extend(args[2..].iter().cloned());
        apply_all(
            APPLY_RIP_UNIONS | APPLY_RIP_SUPERS,
            |vecs| {
                pair_args(
                    sctx,
                    &vecs[0],
                    &vecs[1..],
                    depth,
                    depth + MAX_DEPTH as usize,
                )
            },
            a,
        )
    }

    fn apply_opt(&self) -> ApplyOpt {
        APPLY_RIP_UNIONS
    }
}

/// The depth in a constant argument, if it's an integer from 1 to
/// [`MAX_DEPTH`].
fn depth_arg(v: &Any) -> Option<usize> {
    let d = match v.kind() {
        Kind::Int => superdb_vector::int_value(v, 0),
        Kind::Uint => i64::try_from(superdb_vector::uint_value(v, 0)).ok()?,
        _ => return None,
    };
    (1..=MAX_DEPTH).contains(&d).then_some(d as usize)
}

/// The error for a value whose arrays, sets and maps don't go `depth`
/// deep.
fn too_deep(sctx: &superdb::Context, name: &str, depth: usize, v: &Any) -> Any {
    let msg = format!("{name}: depth {depth} is deeper than the value's arrays, sets and maps");
    ErrorVec::new_wrapped(sctx, &msg, v).into()
}

/// The containers of `v`, which may mix types (a union, or a dynamic
/// vector): for each slot, the container it is in `members` and its
/// position there; each member is the offsets and the elements of an
/// array, set or map (its values).  `None` if a slot isn't an array, set
/// or map.
#[allow(clippy::type_complexity)]
fn containers(v: &Any) -> Option<(Vec<(u32, u32)>, Vec<(Vec<u32>, Any)>)> {
    let (vec, index) = unwrap_view_or_const(under(v));
    let n = v.len();
    let base = |s: u32| index.as_ref().map_or(s, |ix| ix[s as usize]);
    let one = |offsets: &Vec<u32>, values: &Any| {
        Some((
            (0..n).map(|s| (0, base(s))).collect(),
            vec![(offsets.clone(), values.clone())],
        ))
    };
    let d = match vec {
        Any::Array(a) => return one(&a.offsets, &a.values),
        Any::Set(s) => return one(&s.offsets, &s.values),
        Any::Map(m) => return one(&m.offsets, &m.values),
        Any::Dynamic(d) => d.clone(),
        Any::Union(u) => u.dynamic().clone(),
        _ => return None,
    };
    let fwd = d.forward_tag_map();
    let mut members = Vec::new();
    let mut parts = Vec::with_capacity(d.values.len());
    for m in &d.values {
        let (slots, ms) = containers(m)?;
        let first = members.len() as u32;
        members.extend(ms);
        parts.push((slots, first));
    }
    let mut slots = Vec::with_capacity(n as usize);
    for s in 0..n {
        let b = base(s) as usize;
        let (ps, first) = &parts[d.tags[b] as usize];
        let (m, p) = ps[fwd[b] as usize];
        slots.push((first + m, p));
    }
    Some((slots, members))
}

/// The elements of the arrays, sets or maps (their values) of `values`,
/// shown to the rows by `offsets`, flattened `levels` more levels down:
/// the offsets of each row's elements at that depth and the elements.
/// The containers at a level may be of several types (the elements are
/// then a dynamic vector).  `Err(depth)` if an element above that depth
/// isn't an array, set or map.
fn flatten_levels(offsets: &[u32], values: &Any, levels: usize) -> Result<(Vec<u32>, Any), usize> {
    let mut offsets = offsets.to_vec();
    let mut values = values.clone();
    for level in 0..levels {
        if values.is_empty() {
            // No elements: nothing deeper.
            return Ok((offsets, values));
        }
        let Some((slots, members)) = containers(&values) else {
            return Err(level + 2);
        };
        // For each slot, the count of the elements before it.
        let mut cum = Vec::with_capacity(slots.len() + 1);
        cum.push(0u32);
        let mut elems: Vec<Vec<u32>> = vec![Vec::new(); members.len()];
        let mut tags: Vec<u32> = Vec::new();
        for &(m, p) in &slots {
            let o = &members[m as usize].0;
            let (a, b) = (o[p as usize], o[p as usize + 1]);
            elems[m as usize].extend(a..b);
            if members.len() > 1 {
                tags.extend(std::iter::repeat_n(m, (b - a) as usize));
            }
            cum.push(cum[cum.len() - 1] + (b - a));
        }
        offsets = offsets.iter().map(|&k| cum[k as usize]).collect();
        values = if members.len() == 1 {
            let (_, v) = &members[0];
            if elems[0].len() as u32 == v.len()
                && elems[0].iter().enumerate().all(|(i, &e)| i as u32 == e)
            {
                v.clone()
            } else {
                pick(v, &elems[0])
            }
        } else {
            let vecs = members
                .iter()
                .zip(&elems)
                .map(|((_, v), e)| pick(v, e))
                .collect();
            superdb_vector::Dynamic::new(tags, vecs).into()
        };
    }
    Ok((offsets, values))
}

/// [`MapArgs`] on vectors of one type: the elements at depth `depth`
/// (`top` at the first level) of `v` paired with `extras`.
///
/// `top` above [`MAX_DEPTH`] is `map_at`'s depth plus `MAX_DEPTH`, so
/// depth 1 of `map_at`, which also goes through maps, isn't `map`'s.
fn pair_args(sctx: &superdb::Context, v: &Any, extras: &[Any], depth: usize, top: usize) -> Any {
    let name = if top == 1 { "map" } else { "map_at" };
    if let Some(vec) = catch_first(sctx, CATCH_ALL, std::slice::from_ref(v), name) {
        return vec;
    }
    // An error in another argument is the row's result, as for a call; a
    // null is a value the function gets.
    if let Some(vec) = catch_first(sctx, CATCH_ERROR, extras, name) {
        return vec;
    }
    let (vec, index) = unwrap_view_or_const(under(v));
    let (offsets, values, keys) = match vec {
        Any::Array(a) => (&a.offsets, &a.values, None),
        Any::Set(s) => (&s.offsets, &s.values, None),
        Any::Map(m) if top > 1 => (&m.offsets, &m.values, Some(&m.keys)),
        // map reports what isn't an array or a set.
        _ if top == 1 => return v.clone(),
        _ => return too_deep(sctx, name, top - MAX_DEPTH as usize, v),
    };
    let n = v.len();
    let mut new_offsets = Vec::with_capacity(n as usize + 1);
    new_offsets.push(0u32);
    let mut parents: Vec<u32> = Vec::with_capacity(values.len() as usize);
    let mut elems: Option<Vec<u32>> = index.as_ref().map(|_| Vec::new());
    for row in 0..n {
        let base = index.as_ref().map_or(row, |ix| ix[row as usize]) as usize;
        let (a, b) = (offsets[base], offsets[base + 1]);
        parents.extend(std::iter::repeat_n(row, (b - a) as usize));
        if let Some(e) = &mut elems {
            e.extend(a..b);
        }
        new_offsets.push(parents.len() as u32);
    }
    let (values, keys) = match &elems {
        Some(e) => (pick(values, e), keys.map(|k| pick(k, e))),
        None => (values.clone(), keys.cloned()),
    };
    let picked: Vec<Any> = extras.iter().map(|a| pick(a, &parents)).collect();
    let inner = if depth > 1 {
        let mut a = vec![values];
        a.extend(picked);
        let r = apply_all(
            APPLY_RIP_UNIONS | APPLY_RIP_SUPERS,
            |vecs| pair_args(sctx, &vecs[0], &vecs[1..], depth - 1, top),
            a,
        );
        match &r {
            Any::Dynamic(d) => merge_into_one(sctx, d.tags.clone(), d.values.clone()),
            _ => r,
        }
    } else {
        let mut fields = vec![Field::new("e", values.typ())];
        let mut vecs = vec![values];
        for (k, a) in picked.into_iter().enumerate() {
            fields.push(Field::new(format!("a{k}"), a.typ()));
            vecs.push(a);
        }
        let rtyp = sctx.must_lookup_type_record(fields);
        Record::new(rtyp, vecs, parents.len() as u32).into()
    };
    let ityp = inner.typ();
    match vec {
        // The records of a set are in the order of the set's elements,
        // which the records' first field keeps.
        Any::Set(_) => Set::new(sctx.lookup_type_set(&ityp), new_offsets, inner).into(),
        Any::Map(m) => {
            let keys = keys.expect("a map's keys");
            Map::new(
                sctx.lookup_type_map(&m.keys.typ(), &ityp),
                new_offsets,
                keys,
                inner,
            )
            .into()
        }
        _ => Array::new(sctx.lookup_type_array(&ityp), new_offsets, inner).into(),
    }
}

/// `reverse(v)`, `reverse(v, n)`.
pub struct Reverse {
    rctx: Arc<Context>,
}

impl Function for Reverse {
    fn call(&mut self, args: &[Any]) -> Any {
        let sctx = &self.rctx.sctx;
        let depth = match args.get(1) {
            None => 1,
            Some(d) => match depth_arg(d) {
                Some(d) => d,
                None => {
                    let msg = format!("reverse: depth must be an integer from 1 to {MAX_DEPTH}");
                    return ErrorVec::new_wrapped(sctx, &msg, d).into();
                }
            },
        };
        reverse_one(sctx, &args[0], depth, depth)
    }

    fn apply_opt(&self) -> ApplyOpt {
        APPLY_RIP_UNIONS
    }
}

/// [`Reverse`] on a vector of one type, `depth` levels to go down from
/// `top`.
fn reverse_one(sctx: &superdb::Context, v: &Any, depth: usize, top: usize) -> Any {
    if let Some(vec) = catch_first(sctx, CATCH_ALL, std::slice::from_ref(v), "reverse") {
        return vec;
    }
    let (vec, index) = unwrap_view_or_const(under(v));
    let (offsets, values, keys) = match vec {
        Any::Array(a) => (&a.offsets, &a.values, None),
        // The arrays reversed are under sets and maps, not sets or maps.
        Any::Set(s) if depth > 1 => (&s.offsets, &s.values, None),
        Any::Map(m) if depth > 1 => (&m.offsets, &m.values, Some(&m.keys)),
        _ if depth == top => {
            return ErrorVec::new_wrapped(sctx, "reverse: array required", v).into();
        }
        _ => return too_deep(sctx, "reverse", top, v),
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
    let out: Any = if depth == 1 {
        let mut perm = Vec::with_capacity(values.len() as usize);
        for w in offsets.windows(2) {
            perm.extend((w[0]..w[1]).rev());
        }
        let Any::Array(a) = vec else { unreachable!() };
        Array::new(a.typ.clone(), offsets.clone(), pick(values, &perm)).into()
    } else {
        let r = apply_all(
            APPLY_RIP_UNIONS | APPLY_RIP_SUPERS,
            |vecs| reverse_one(sctx, &vecs[0], depth - 1, top),
            vec![values.clone()],
        );
        let inner = match &r {
            Any::Dynamic(d) => merge_into_one(sctx, d.tags.clone(), d.values.clone()),
            _ => r,
        };
        let ityp = inner.typ();
        match vec {
            Any::Set(_) => {
                superdb_vector::normalize_set(sctx.lookup_type_set(&ityp), offsets.clone(), inner)
                    .into()
            }
            Any::Map(m) => {
                let keys = keys.expect("a map's keys");
                Map::new(
                    sctx.lookup_type_map(&m.keys.typ(), &ityp),
                    offsets.clone(),
                    keys,
                    inner,
                )
                .into()
            }
            _ => Array::new(sctx.lookup_type_array(&ityp), offsets.clone(), inner).into(),
        }
    };
    match index {
        Some(index) => pick(&out, &index),
        None => out,
    }
}

/// `pairs(v)`, `pairs(v, closed)`.
pub struct Pairs {
    rctx: Arc<Context>,
}

impl Function for Pairs {
    fn call(&mut self, args: &[Any]) -> Any {
        let sctx = &self.rctx.sctx;
        if let Some(vec) = catch_first(sctx, CATCH_ALL, &args[..1], "pairs") {
            return vec;
        }
        if let Some(c) = args.get(1)
            && c.kind() != Kind::Bool
        {
            return ErrorVec::new_wrapped(sctx, "pairs: closed must be a bool", c).into();
        }
        let (vec, index) = unwrap_view_or_const(under(&args[0]));
        let (offsets, values) = match vec {
            Any::Array(a) => (&a.offsets, &a.values),
            Any::Set(s) => (&s.offsets, &s.values),
            _ => {
                return ErrorVec::new_wrapped(sctx, "pairs: array or set required", &args[0])
                    .into();
            }
        };
        let n = args[0].len();
        let closed = |row: u32| match args.get(1) {
            Some(c) => superdb_vector::bool_value(c, row),
            None => false,
        };
        let mut outer = Vec::with_capacity(n as usize + 1);
        outer.push(0u32);
        let mut elems: Vec<u32> = Vec::with_capacity(2 * values.len() as usize);
        for row in 0..n {
            let base = index.as_ref().map_or(row, |ix| ix[row as usize]) as usize;
            let (a, b) = (offsets[base], offsets[base + 1]);
            if b - a >= 2 {
                for i in a..b - 1 {
                    elems.push(i);
                    elems.push(i + 1);
                }
                if closed(row) {
                    elems.push(b - 1);
                    elems.push(a);
                }
            }
            outer.push((elems.len() / 2) as u32);
        }
        let npairs = elems.len() / 2;
        let inner_offsets: Vec<u32> = (0..=npairs as u32).map(|k| 2 * k).collect();
        let picked = pick(values, &elems);
        let ptyp = sctx.lookup_type_array(&values.typ());
        let inner: Any = Array::new(ptyp.clone(), inner_offsets, picked).into();
        Array::new(sctx.lookup_type_array(&ptyp), outer, inner).into()
    }
}

/// `search_sorted(a, v)`.
pub struct SearchSorted {
    rctx: Arc<Context>,
}

impl Function for SearchSorted {
    fn call(&mut self, args: &[Any]) -> Any {
        let sctx = &self.rctx.sctx;
        if let Some(vec) = catch_first(sctx, CATCH_ALL, args, "search_sorted") {
            return vec;
        }
        let (vec, index) = unwrap_view_or_const(under(&args[0]));
        let Any::Array(a) = vec else {
            return ErrorVec::new_wrapped(sctx, "search_sorted: array required", &args[0]).into();
        };
        let (offsets, values) = (&a.offsets, &a.values);
        let value = &args[1];
        let num = |k: Kind| matches!(k, Kind::Int | Kind::Uint | Kind::Float);
        let (ek, vk) = (values.kind(), value.kind());
        // An empty array's elements may be of any type.
        let ek = if values.is_empty() { vk } else { ek };
        let n = args[0].len();
        let mut out = Vec::with_capacity(n as usize);
        let base = |row: u32| index.as_ref().map_or(row, |ix| ix[row as usize]) as usize;
        // The first position in [lo, hi) whose element isn't less than v.
        let search = |mut lo: u32, mut hi: u32, less: &dyn Fn(u32) -> bool| {
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if less(mid) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        let as_float = |v: &Any, slot: u32| match v.kind() {
            Kind::Int => superdb_vector::int_value(v, slot) as f64,
            Kind::Uint => superdb_vector::uint_value(v, slot) as f64,
            _ => superdb_vector::float_value(v, slot),
        };
        for row in 0..n {
            let b = base(row);
            let (lo, hi) = (offsets[b], offsets[b + 1]);
            let at = match (ek, vk) {
                (Kind::Int, Kind::Int) => {
                    let x = superdb_vector::int_value(value, row);
                    search(lo, hi, &|i| superdb_vector::int_value(values, i) < x)
                }
                (Kind::String, Kind::String) => {
                    let x = string_value(value, row);
                    search(lo, hi, &|i| *string_value(values, i) < *x)
                }
                (e, v) if num(e) && num(v) => {
                    let x = as_float(value, row);
                    search(lo, hi, &|i| as_float(values, i) < x)
                }
                _ => {
                    return ErrorVec::new_wrapped(
                        sctx,
                        "search_sorted: numbers or strings required",
                        &args[0],
                    )
                    .into();
                }
            };
            out.push(i64::from(at - lo));
        }
        Int::new(superdb::Type::INT64, out).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::function::types::tests::{rctx, run, sup, vec_of};

    #[test]
    fn reverse_at_depth() {
        assert_eq!(
            run("reverse", &[&["[1,2,3]", "[]::[int64]"]]),
            ["[3,2,1]", "[]::[int64]"]
        );
        assert_eq!(
            run("reverse", &[&["[[1,2],[3,4,5]]"], &["2"]]),
            ["[[2,1],[5,4,3]]"]
        );
        // A union of element types at the level reversed and above it.
        assert_eq!(
            run("reverse", &[&["[[1,\"a\"],[[2]]]"], &["2"]]),
            ["[[\"a\",1],[[2]]]"]
        );
        assert_eq!(
            run("reverse", &[&["[1]"], &["2"]]),
            [
                r#"[error({message:"reverse: depth 2 is deeper than the value's arrays, sets and maps",on:1})]"#
            ]
        );
        assert_eq!(
            run("reverse", &[&["[1]"], &["0"]]),
            [r#"error({message:"reverse: depth must be an integer from 1 to 32",on:0})"#]
        );
    }

    #[test]
    fn search_sorted_insertion_points() {
        assert_eq!(
            run(
                "search_sorted",
                &[
                    &["[1,3,3,7]", "[1,3,3,7]", "[1,3,3,7]", "[]::[int64]"],
                    &["0", "3", "8", "5"]
                ]
            ),
            ["0", "1", "4", "0"]
        );
        assert_eq!(
            run("search_sorted", &[&["[1.5,2.5]", "[1,2]"], &["2", "1.5"]]),
            ["1", "1"]
        );
        assert_eq!(
            run("search_sorted", &[&["[\"a\",\"b\",\"d\"]"], &["\"c\""]]),
            ["2"]
        );
        assert_eq!(
            run("search_sorted", &[&["[1]"], &["\"a\""]]),
            [r#"error({message:"search_sorted: numbers or strings required",on:[1]})"#]
        );
    }

    #[test]
    fn pairs_open_and_closed() {
        assert_eq!(
            run("pairs", &[&["[1,2,3]", "[1]", "[]::[int64]"]]),
            ["[[1,2],[2,3]]", "[]::[[int64]]", "[]::[[int64]]"]
        );
        assert_eq!(
            run("pairs", &[&["[1,2,3]", "[1,2,3]"], &["true", "false"]]),
            ["[[1,2],[2,3],[3,1]]", "[[1,2],[2,3]]"]
        );
        assert_eq!(
            run("pairs", &[&["[1,2]"], &["1"]]),
            [r#"error({message:"pairs: closed must be a bool",on:1})"#]
        );
    }

    #[test]
    fn flatten_levels_through_unions() {
        let rctx = rctx();
        // Arrays of [int64] and of [string] at the first level, one row.
        let v = vec_of(&rctx, &["[[1,2],[\"a\"],[3]]"]);
        let Any::Array(a) = unwrap_view_or_const(under(&v)).0 else {
            panic!("an array")
        };
        let (offsets, values) = flatten_levels(&a.offsets, &a.values, 1).unwrap();
        assert_eq!(offsets, [0, 4]);
        assert_eq!(sup(&values), ["1", "2", "\"a\"", "3"]);
        // An element that isn't an array.
        let v = vec_of(&rctx, &["[1,[2]]"]);
        let Any::Array(a) = unwrap_view_or_const(under(&v)).0 else {
            panic!("an array")
        };
        assert_eq!(flatten_levels(&a.offsets, &a.values, 1).err(), Some(2));
    }
}
