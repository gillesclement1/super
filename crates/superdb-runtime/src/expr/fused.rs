//! A lambda of `map` or `map_at` made of arithmetic, comparisons and
//! logic on int64, float64 and bool values, evaluated in one pass over
//! flat slices instead of one vector per operator.  (Not in Go: an
//! extension of this engine.)
//!
//! Rungen inlines the lambda's user functions into a program of [`Op`]s
//! whose inputs (the leaves) are expressions of the element, compiled as
//! usual: fields, indexes, the map's extra arguments.  On a vector of
//! elements, the leaves are evaluated; if each is a flat int64, float64
//! or bool vector (no null, error or union), the program runs over the
//! elements in chunks of [`CHUNK`], each operation one loop over the
//! chunk.  Anything else, and any operation whose result would differ from
//! the vector operators' (an integer divided by zero, a float compared
//! with NaN, a cast out of range, mixed int and float operands), returns
//! `None` and the lambda is evaluated as usual: the results are the same.

use superdb::Type;
use superdb_vector::bitvec::Bits;
use superdb_vector::{Any, Array, Bool, Float, Int, Kind, under};

use super::BoxEval;

/// The elements a chunk of the program holds.
pub const CHUNK: usize = 2048;

/// An operation of a [`Fused`] program, on the results of earlier
/// operations (by index).
#[derive(Clone, Debug)]
pub enum Op {
    /// The value of leaf `i`.
    Leaf(usize),
    Int(i64),
    Float(f64),
    Bool(bool),
    /// `+ - * / %` (arith), on two ints or two floats.
    Arith(ArithOp, usize, usize),
    /// `== != < <= > >=`, on two ints, two floats or (== and !=) two bools.
    Cmp(CmpOp, usize, usize),
    And(usize, usize),
    Or(usize, usize),
    Not(usize),
    Neg(usize),
    /// `c ? a : b`, both of one type.
    Cond(usize, usize, usize),
    Round(usize),
    Abs(usize),
    Sqrt(usize),
    /// `cast(x, <float64>)` of an int or a float.
    ToFloat(usize),
    /// `cast(x, <int64>)` of an int or a float (truncated, as a cast does).
    ToInt(usize),
    /// `least(...)` and `greatest(...)` of ints or of floats.
    Least(Vec<usize>),
    Greatest(Vec<usize>),
    /// `sin`, `cos`, ... of an int or a float, a float (Go's math, as the
    /// functions compute it).
    Math(MathFn, usize),
    /// `atan2(y, x)` and `pow(x, y)` of ints or floats, a float.
    Atan2(usize, usize),
    Pow(usize, usize),
    /// `floor` and `ceil`: an int as it is, a float rounded.
    Floor(usize),
    Ceil(usize),
}

/// The functions of one number of [`Op::Math`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MathFn {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Exp,
    Log,
}

impl MathFn {
    fn f(self) -> fn(f64) -> f64 {
        use super::function::math::gomath;
        match self {
            MathFn::Sin => gomath::sin,
            MathFn::Cos => gomath::cos,
            MathFn::Tan => gomath::tan,
            MathFn::Asin => gomath::asin,
            MathFn::Acos => gomath::acos,
            MathFn::Atan => gomath::atan,
            MathFn::Exp => gomath::exp,
            MathFn::Log => gomath::log,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ty {
    I,
    F,
    B,
}

/// The values of an operation over a chunk.
enum Col {
    I(Vec<i64>),
    F(Vec<f64>),
    B(Vec<bool>),
}

/// The leaves' values over all the elements.
enum Input {
    I(Vec<i64>),
    F(Vec<f64>),
    B(Vec<bool>),
}

/// A part of an array result of fixed length: an element computed by an
/// operation, or the spread of an array of the element (`...p[2:]`).
#[derive(Clone, Debug)]
pub enum Part {
    Value(usize),
    Spread(usize),
}

/// A fused lambda: its leaves and its program, whose last operation is
/// the result, or whose parts make an array.
pub struct Fused {
    leaves: Vec<BoxEval>,
    ops: Vec<Op>,
    /// For an array result: the spreads (compiled as usual) and the
    /// parts, in order.
    spreads: Vec<BoxEval>,
    parts: Option<Vec<Part>>,
    /// For a record result: its fields' names and operations.
    fields: Option<Vec<(String, usize)>>,
    rctx: Option<std::sync::Arc<crate::context::Context>>,
    /// The cost of each operation with its inputs (see [`weights`]).
    weights: Vec<u32>,
}

impl Fused {
    pub fn new(leaves: Vec<BoxEval>, ops: Vec<Op>) -> Fused {
        let weights = weights(&ops);
        Fused {
            leaves,
            ops,
            spreads: Vec::new(),
            parts: None,
            fields: None,
            rctx: None,
            weights,
        }
    }

    /// A lambda whose result is an array of the parts `parts`.
    pub fn new_list(
        rctx: &std::sync::Arc<crate::context::Context>,
        leaves: Vec<BoxEval>,
        ops: Vec<Op>,
        spreads: Vec<BoxEval>,
        parts: Vec<Part>,
    ) -> Fused {
        let weights = weights(&ops);
        Fused {
            leaves,
            ops,
            spreads,
            parts: Some(parts),
            fields: None,
            rctx: Some(rctx.clone()),
            weights,
        }
    }

    /// A lambda whose result is a record of the fields `fields`.
    pub fn new_record(
        rctx: &std::sync::Arc<crate::context::Context>,
        leaves: Vec<BoxEval>,
        ops: Vec<Op>,
        fields: Vec<(String, usize)>,
    ) -> Fused {
        let weights = weights(&ops);
        Fused {
            leaves,
            ops,
            spreads: Vec::new(),
            parts: None,
            fields: Some(fields),
            rctx: Some(rctx.clone()),
            weights,
        }
    }

    /// The lambda on the elements `this`, or `None` if it can't be fused
    /// for them.
    pub fn eval(&mut self, this: &Any) -> Option<Any> {
        let n = this.len() as usize;
        let mut inputs = Vec::with_capacity(self.leaves.len());
        for leaf in &mut self.leaves {
            inputs.push(flat(&leaf.eval(this), n)?);
        }
        let types = self.types(&inputs)?;
        if self.parts.is_some() {
            return self.eval_list(this, &inputs, &types, n);
        }
        if self.fields.is_some() {
            return self.eval_record(&inputs, &types, n);
        }
        let out_ty = *types.last()?;
        let mut out = match out_ty {
            Ty::I => Col::I(Vec::with_capacity(n)),
            Ty::F => Col::F(Vec::with_capacity(n)),
            Ty::B => Col::B(Vec::with_capacity(n)),
        };
        let mut start = 0;
        while start < n {
            let end = (start + CHUNK).min(n);
            let col = self.run(&inputs, &types, start, end)?;
            match (&mut out, col) {
                (Col::I(o), Col::I(c)) => o.extend(c),
                (Col::F(o), Col::F(c)) => o.extend(c),
                (Col::B(o), Col::B(c)) => o.extend(c),
                _ => return None,
            }
            start = end;
        }
        Some(match out {
            Col::I(v) => Int::new(Type::INT64, v).into(),
            Col::F(v) => Float::new(Type::FLOAT64, v).into(),
            Col::B(v) => Bool::new(bits(&v)).into(),
        })
    }

    /// An array result: each element of the parts of one type (int64,
    /// float64 or bool), a spread an array of that type, its elements in
    /// their place; `None` otherwise (a union element type, say).
    fn eval_list(&mut self, this: &Any, inputs: &[Input], types: &[Ty], n: usize) -> Option<Any> {
        let parts = self.parts.clone()?;
        let mut ty = None;
        for p in &parts {
            if let Part::Value(i) = p {
                if ty.is_some_and(|t| t != types[*i]) {
                    return None;
                }
                ty = Some(types[*i]);
            }
        }
        let ty = ty?;
        let mut spreads = Vec::with_capacity(self.spreads.len());
        for s in &mut self.spreads {
            spreads.push(flat_list(&s.eval(this), n, ty)?);
        }
        // Each element's columns over all the elements.
        let wanted: Vec<usize> = parts
            .iter()
            .filter_map(|p| match p {
                Part::Value(i) => Some(*i),
                Part::Spread(_) => None,
            })
            .collect();
        let mut cols: Vec<Col> = wanted
            .iter()
            .map(|_| match ty {
                Ty::I => Col::I(Vec::with_capacity(n)),
                Ty::F => Col::F(Vec::with_capacity(n)),
                Ty::B => Col::B(Vec::with_capacity(n)),
            })
            .collect();
        let mut start = 0;
        while start < n {
            let end = (start + CHUNK).min(n);
            let mut chunk = self.run_all(inputs, types, start, end, &wanted)?;
            for (k, i) in wanted.iter().enumerate() {
                let c = std::mem::replace(&mut chunk[*i], Col::B(Vec::new()));
                match (&mut cols[k], c) {
                    (Col::I(o), Col::I(c)) => o.extend(c),
                    (Col::F(o), Col::F(c)) => o.extend(c),
                    (Col::B(o), Col::B(c)) => o.extend(c),
                    _ => return None,
                }
            }
            start = end;
        }
        // The offsets, then the values in order.
        let k = wanted.len() as u32;
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0u32);
        let mut total = 0u32;
        for r in 0..n {
            total += k;
            for (offs, _) in &spreads {
                total += offs[r + 1] - offs[r];
            }
            offsets.push(total);
        }
        fn fill<T: Copy>(
            parts: &[Part],
            cols: &[&[T]],
            spreads: &[(&[u32], &[T])],
            n: usize,
            total: usize,
        ) -> Vec<T> {
            let mut out = Vec::with_capacity(total);
            if spreads.iter().all(|(_, v)| v.is_empty()) {
                // No spread has an element (a 2D position): the columns
                // side by side.
                if let [a, b] = cols {
                    for (x, y) in a.iter().zip(b.iter()) {
                        out.push(*x);
                        out.push(*y);
                    }
                } else {
                    for r in 0..n {
                        for c in cols {
                            out.push(c[r]);
                        }
                    }
                }
                return out;
            }
            for r in 0..n {
                let mut c = 0;
                for p in parts {
                    match p {
                        Part::Value(_) => {
                            out.push(cols[c][r]);
                            c += 1;
                        }
                        Part::Spread(s) => {
                            let (offs, vals) = spreads[*s];
                            out.extend_from_slice(&vals[offs[r] as usize..offs[r + 1] as usize]);
                        }
                    }
                }
            }
            out
        }
        let total = total as usize;
        let values: Any = match ty {
            Ty::I => {
                let cs: Vec<&[i64]> = cols
                    .iter()
                    .map(|c| if let Col::I(v) = c { &v[..] } else { &[][..] })
                    .collect();
                let sp: Vec<(&[u32], &[i64])> = spreads
                    .iter()
                    .map(|(o, v)| (&o[..], if let Input::I(v) = v { &v[..] } else { &[][..] }))
                    .collect();
                Int::new(Type::INT64, fill(&parts, &cs, &sp, n, total)).into()
            }
            Ty::F => {
                let cs: Vec<&[f64]> = cols
                    .iter()
                    .map(|c| if let Col::F(v) = c { &v[..] } else { &[][..] })
                    .collect();
                let sp: Vec<(&[u32], &[f64])> = spreads
                    .iter()
                    .map(|(o, v)| (&o[..], if let Input::F(v) = v { &v[..] } else { &[][..] }))
                    .collect();
                Float::new(Type::FLOAT64, fill(&parts, &cs, &sp, n, total)).into()
            }
            Ty::B => {
                let cs: Vec<&[bool]> = cols
                    .iter()
                    .map(|c| if let Col::B(v) = c { &v[..] } else { &[][..] })
                    .collect();
                let sp: Vec<(&[u32], &[bool])> = spreads
                    .iter()
                    .map(|(o, v)| (&o[..], if let Input::B(v) = v { &v[..] } else { &[][..] }))
                    .collect();
                Bool::new(bits(&fill(&parts, &cs, &sp, n, total))).into()
            }
        };
        let typ = self.rctx.as_ref()?.sctx.lookup_type_array(&values.typ());
        Some(Array::new(typ, offsets, values).into())
    }

    /// A record result: each field's values over all the elements.
    fn eval_record(&mut self, inputs: &[Input], types: &[Ty], n: usize) -> Option<Any> {
        let fields = self.fields.clone()?;
        let mut cols: Vec<Col> = fields
            .iter()
            .map(|(_, i)| match types[*i] {
                Ty::I => Col::I(Vec::with_capacity(n)),
                Ty::F => Col::F(Vec::with_capacity(n)),
                Ty::B => Col::B(Vec::with_capacity(n)),
            })
            .collect();
        let mut start = 0;
        while start < n {
            let end = (start + CHUNK).min(n);
            let roots: Vec<usize> = fields.iter().map(|(_, i)| *i).collect();
            let mut chunk = self.run_all(inputs, types, start, end, &roots)?;
            for (k, (_, i)) in fields.iter().enumerate() {
                // A field may repeat an operation: its values are copied.
                let c = match &chunk[*i] {
                    Col::I(v) => Col::I(v.clone()),
                    Col::F(v) => Col::F(v.clone()),
                    Col::B(v) => Col::B(v.clone()),
                };
                match (&mut cols[k], c) {
                    (Col::I(o), Col::I(c)) => o.extend(c),
                    (Col::F(o), Col::F(c)) => o.extend(c),
                    (Col::B(o), Col::B(c)) => o.extend(c),
                    _ => return None,
                }
            }
            chunk.clear();
            start = end;
        }
        let sctx = &self.rctx.as_ref()?.sctx;
        let mut tfields = Vec::with_capacity(fields.len());
        let mut vecs: Vec<Any> = Vec::with_capacity(fields.len());
        for ((name, _), col) in fields.iter().zip(cols) {
            let v: Any = match col {
                Col::I(v) => Int::new(Type::INT64, v).into(),
                Col::F(v) => Float::new(Type::FLOAT64, v).into(),
                Col::B(v) => Bool::new(bits(&v)).into(),
            };
            tfields.push(superdb::Field {
                name: name.clone(),
                ty: v.typ(),
            });
            vecs.push(v);
        }
        let typ = sctx.lookup_type_record(tfields).ok()?;
        Some(superdb_vector::Record::new(typ, vecs, n as u32).into())
    }

    /// The type of each operation, or `None` if one doesn't type.
    fn types(&self, inputs: &[Input]) -> Option<Vec<Ty>> {
        let mut t: Vec<Ty> = Vec::with_capacity(self.ops.len());
        for op in &self.ops {
            let ty = match op {
                Op::Leaf(i) => match inputs.get(*i)? {
                    Input::I(_) => Ty::I,
                    Input::F(_) => Ty::F,
                    Input::B(_) => Ty::B,
                },
                Op::Int(_) => Ty::I,
                Op::Float(_) => Ty::F,
                Op::Bool(_) => Ty::B,
                Op::Arith(o, a, b) => match (t[*a], t[*b]) {
                    (Ty::I, Ty::I) => Ty::I,
                    (Ty::F, Ty::F) if *o != ArithOp::Mod => Ty::F,
                    _ => return None,
                },
                Op::Cmp(o, a, b) => match (t[*a], t[*b]) {
                    (Ty::I, Ty::I) | (Ty::F, Ty::F) => Ty::B,
                    (Ty::B, Ty::B) if matches!(o, CmpOp::Eq | CmpOp::Ne) => Ty::B,
                    _ => return None,
                },
                Op::And(a, b) | Op::Or(a, b) => match (t[*a], t[*b]) {
                    (Ty::B, Ty::B) => Ty::B,
                    _ => return None,
                },
                Op::Not(a) => match t[*a] {
                    Ty::B => Ty::B,
                    _ => return None,
                },
                Op::Neg(a) | Op::Abs(a) => match t[*a] {
                    Ty::B => return None,
                    ty => ty,
                },
                Op::Round(a) => match t[*a] {
                    Ty::B => return None,
                    ty => ty,
                },
                Op::Sqrt(a) => match t[*a] {
                    Ty::F => Ty::F,
                    _ => return None,
                },
                Op::Cond(c, a, b) => match (t[*c], t[*a], t[*b]) {
                    (Ty::B, x, y) if x == y => x,
                    _ => return None,
                },
                Op::ToFloat(a) => match t[*a] {
                    Ty::B => return None,
                    _ => Ty::F,
                },
                Op::ToInt(a) => match t[*a] {
                    Ty::B => return None,
                    _ => Ty::I,
                },
                Op::Math(_, a) => match t[*a] {
                    Ty::B => return None,
                    _ => Ty::F,
                },
                Op::Atan2(a, b) | Op::Pow(a, b) => match (t[*a], t[*b]) {
                    (Ty::B, _) | (_, Ty::B) => return None,
                    _ => Ty::F,
                },
                Op::Floor(a) | Op::Ceil(a) => match t[*a] {
                    Ty::B => return None,
                    ty => ty,
                },
                Op::Least(args) | Op::Greatest(args) => {
                    let first = t[*args.first()?];
                    if first == Ty::B || args.iter().any(|a| t[*a] != first) {
                        return None;
                    }
                    first
                }
            };
            t.push(ty);
        }
        Some(t)
    }

    /// The program over the elements `start..end`: the last operation's
    /// values.
    fn run(&self, inputs: &[Input], types: &[Ty], start: usize, end: usize) -> Option<Col> {
        let last = self.ops.len().checked_sub(1)?;
        self.run_all(inputs, types, start, end, &[last])?.pop()
    }

    /// The program over the elements `start..end`: the values of the
    /// operations `roots` need (the others are left empty).  An operation
    /// is computed when needed, and a conditional computes each branch on
    /// its own elements only: on all of them when the condition is the same
    /// over the chunk, else each branch in a context of the elements that
    /// take it (shared by the conditionals of the same condition: the
    /// fields of a record, say), its values put back in place.  So the
    /// further steps of a bounded recursion run only on the elements still
    /// moving; the values are the same.
    fn run_all(
        &self,
        inputs: &[Input],
        types: &[Ty],
        start: usize,
        end: usize,
        roots: &[usize],
    ) -> Option<Vec<Col>> {
        let mut ctx = Ctx::new(self.ops.len(), Lanes::Range(start, end));
        for r in roots {
            self.demand(inputs, types, &[], &mut ctx, *r)?;
        }
        Some(
            ctx.cols
                .into_iter()
                .map(|c| c.unwrap_or(Col::B(Vec::new())))
                .collect(),
        )
    }

    /// Computes operation `root` in the context `ctx`, whose ancestors
    /// are `chain` (each one's values and the elements of the next one
    /// among its own).
    fn demand(
        &self,
        inputs: &[Input],
        types: &[Ty],
        chain: &[(&[Option<Col>], &[u32])],
        ctx: &mut Ctx,
        root: usize,
    ) -> Option<()> {
        let mut stack: Vec<usize> = vec![root];
        let mut deps: Vec<usize> = Vec::new();
        while let Some(&k) = stack.last() {
            if ctx.cols[k].is_some() {
                stack.pop();
                continue;
            }
            // Computed by an ancestor: its values on these elements.
            if let Some(j) = chain.iter().rposition(|(cols, _)| cols[k].is_some()) {
                let mut col = chain[j].0[k].as_ref()?.clone();
                for (_, sel) in &chain[j..] {
                    col = gather_col(&col, sel);
                }
                ctx.cols[k] = Some(col);
                stack.pop();
                continue;
            }
            let n = ctx.lanes.len();
            match &self.ops[k] {
                Op::Leaf(i) => {
                    let col = match (&inputs[*i], &ctx.lanes) {
                        (Input::I(v), Lanes::Range(a, b)) => Col::I(v[*a..*b].to_vec()),
                        (Input::F(v), Lanes::Range(a, b)) => Col::F(v[*a..*b].to_vec()),
                        (Input::B(v), Lanes::Range(a, b)) => Col::B(v[*a..*b].to_vec()),
                        (Input::I(v), Lanes::Some(l)) => {
                            Col::I(l.iter().map(|l| v[*l as usize]).collect())
                        }
                        (Input::F(v), Lanes::Some(l)) => {
                            Col::F(l.iter().map(|l| v[*l as usize]).collect())
                        }
                        (Input::B(v), Lanes::Some(l)) => {
                            Col::B(l.iter().map(|l| v[*l as usize]).collect())
                        }
                    };
                    ctx.cols[k] = Some(col);
                    stack.pop();
                    continue;
                }
                Op::Cond(c, a, b) => {
                    let Some(cv) = &ctx.cols[*c] else {
                        stack.push(*c);
                        continue;
                    };
                    let Col::B(v) = cv else {
                        return None;
                    };
                    let all = v.iter().all(|x| *x);
                    let none = !v.iter().any(|x| *x);
                    if all || none {
                        let x = if all { *a } else { *b };
                        match &ctx.cols[x] {
                            Some(col) => {
                                ctx.cols[k] = Some(col.clone());
                                stack.pop();
                            }
                            None => stack.push(x),
                        }
                        continue;
                    }
                    // Two cheap branches are computed on all the elements.
                    if self.weights[*a].saturating_add(self.weights[*b]) < CHEAP {
                        let (ca, cb) = (ctx.cols[*a].is_none(), ctx.cols[*b].is_none());
                        if ca || cb {
                            if cb {
                                stack.push(*b);
                            }
                            if ca {
                                stack.push(*a);
                            }
                            continue;
                        }
                        let col = self.step(k, inputs, types, 0, n, &ctx.cols)?;
                        ctx.cols[k] = Some(col);
                        stack.pop();
                        continue;
                    }
                    // Each branch on the elements that take it.
                    let v = v.clone();
                    let mut parts = Vec::with_capacity(2);
                    for (branch, x) in [(true, *a), (false, *b)] {
                        let Ctx {
                            cols, lanes, subs, ..
                        } = &mut *ctx;
                        let (sel, sub) = subs.entry((*c, branch)).or_insert_with(|| {
                            let sel: Vec<u32> =
                                (0..n as u32).filter(|i| v[*i as usize] == branch).collect();
                            let sl = sel.iter().map(|i| lanes.at(*i)).collect();
                            (sel, Ctx::new(self.ops.len(), Lanes::Some(sl)))
                        });
                        let mut inner: Vec<(&[Option<Col>], &[u32])> = chain.to_vec();
                        // The chain's last selection leads to this context.
                        inner.push((&cols[..], &sel[..]));
                        self.demand(inputs, types, &inner, sub, x)?;
                        parts.push(sub.cols[x].as_ref()?.clone());
                    }
                    ctx.cols[k] = Some(scatter2(&v, &parts[0], &parts[1])?);
                    stack.pop();
                    continue;
                }
                op => {
                    deps.clear();
                    op_inputs(op, &mut deps);
                }
            }
            let before = stack.len();
            for d in deps.iter().rev() {
                if ctx.cols[*d].is_none() {
                    stack.push(*d);
                }
            }
            if stack.len() > before {
                continue;
            }
            stack.pop();
            let col = self.step(k, inputs, types, 0, n, &ctx.cols)?;
            ctx.cols[k] = Some(col);
        }
        Some(())
    }

    /// Operation `k` over the elements `start..end`, its inputs in `cols`.
    fn step(
        &self,
        k: usize,
        inputs: &[Input],
        types: &[Ty],
        start: usize,
        end: usize,
        cols: &[Option<Col>],
    ) -> Option<Col> {
        let m = end - start;
        let cols = Inputs(cols);
        let op = &self.ops[k];
        {
            let col = match op {
                Op::Leaf(i) => match &inputs[*i] {
                    Input::I(v) => Col::I(v[start..end].to_vec()),
                    Input::F(v) => Col::F(v[start..end].to_vec()),
                    Input::B(v) => Col::B(v[start..end].to_vec()),
                },
                Op::Int(x) => Col::I(vec![*x; m]),
                Op::Float(x) => Col::F(vec![*x; m]),
                Op::Bool(x) => Col::B(vec![*x; m]),
                Op::Arith(o, a, b) => match (&cols[*a], &cols[*b]) {
                    (Col::I(x), Col::I(y)) => Col::I(arith_ints(*o, x, y)?),
                    (Col::F(x), Col::F(y)) => Col::F(arith_floats(*o, x, y)?),
                    _ => return None,
                },
                Op::Cmp(o, a, b) => Col::B(match (&cols[*a], &cols[*b]) {
                    (Col::I(x), Col::I(y)) => cmp(*o, x, y),
                    (Col::F(x), Col::F(y)) => {
                        // The vector operators order NaN as a value.
                        if x.iter().chain(y).any(|v| v.is_nan()) {
                            return None;
                        }
                        cmp(*o, x, y)
                    }
                    (Col::B(x), Col::B(y)) => cmp(*o, x, y),
                    _ => return None,
                }),
                Op::And(a, b) => match (&cols[*a], &cols[*b]) {
                    (Col::B(x), Col::B(y)) => {
                        Col::B(x.iter().zip(y).map(|(p, q)| *p && *q).collect())
                    }
                    _ => return None,
                },
                Op::Or(a, b) => match (&cols[*a], &cols[*b]) {
                    (Col::B(x), Col::B(y)) => {
                        Col::B(x.iter().zip(y).map(|(p, q)| *p || *q).collect())
                    }
                    _ => return None,
                },
                Op::Not(a) => match &cols[*a] {
                    Col::B(x) => Col::B(x.iter().map(|p| !p).collect()),
                    _ => return None,
                },
                Op::Neg(a) => match &cols[*a] {
                    Col::I(x) => {
                        // `-` of the least int64 is an error value.
                        if x.contains(&i64::MIN) {
                            return None;
                        }
                        Col::I(x.iter().map(|v| -v).collect())
                    }
                    Col::F(x) => Col::F(x.iter().map(|v| -v).collect()),
                    _ => return None,
                },
                Op::Abs(a) => match &cols[*a] {
                    Col::I(x) => {
                        if x.contains(&i64::MIN) {
                            return None;
                        }
                        Col::I(x.iter().map(|v| v.abs()).collect())
                    }
                    Col::F(x) => Col::F(x.iter().map(|v| v.abs()).collect()),
                    _ => return None,
                },
                Op::Round(a) => match &cols[*a] {
                    Col::I(x) => Col::I(x.clone()),
                    Col::F(x) => Col::F(x.iter().map(|v| v.round()).collect()),
                    _ => return None,
                },
                Op::Sqrt(a) => match &cols[*a] {
                    Col::F(x) => Col::F(x.iter().map(|v| v.sqrt()).collect()),
                    _ => return None,
                },
                Op::Cond(c, a, b) => match (&cols[*c], &cols[*a], &cols[*b]) {
                    (Col::B(c), Col::I(x), Col::I(y)) => Col::I(pick3(c, x, y)),
                    (Col::B(c), Col::F(x), Col::F(y)) => Col::F(pick3(c, x, y)),
                    (Col::B(c), Col::B(x), Col::B(y)) => Col::B(pick3(c, x, y)),
                    _ => return None,
                },
                Op::ToFloat(a) => match &cols[*a] {
                    Col::I(x) => Col::F(x.iter().map(|v| *v as f64).collect()),
                    Col::F(x) => Col::F(x.clone()),
                    _ => return None,
                },
                Op::ToInt(a) => match &cols[*a] {
                    Col::I(x) => Col::I(x.clone()),
                    Col::F(x) => {
                        // In range (a cast fails outside it, and on NaN).
                        const MAX: f64 = 9_223_372_036_854_775_808.0;
                        if x.iter().any(|v| !(*v > -MAX - 1.0 && *v < MAX)) {
                            return None;
                        }
                        Col::I(x.iter().map(|v| *v as i64).collect())
                    }
                    _ => return None,
                },
                Op::Math(m, a) => {
                    let x = floats_of(&cols[*a])?;
                    let f = m.f();
                    let out: Vec<f64> = x.iter().map(|v| f(*v)).collect();
                    // The function gives an error where it makes a NaN of a
                    // number (log: of a number <= 0): left to it.
                    if *m == MathFn::Log {
                        if x.iter().any(|v| *v <= 0.0) {
                            return None;
                        }
                    } else if out
                        .iter()
                        .zip(x.iter())
                        .any(|(o, v)| o.is_nan() && !v.is_nan())
                    {
                        return None;
                    }
                    Col::F(out)
                }
                Op::Atan2(a, b) | Op::Pow(a, b) => {
                    let (x, y) = (floats_of(&cols[*a])?, floats_of(&cols[*b])?);
                    let f: fn(f64, f64) -> f64 = if matches!(op, Op::Atan2(..)) {
                        super::function::math::gomath::atan2
                    } else {
                        super::function::math::gomath::pow
                    };
                    Col::F(x.iter().zip(y.iter()).map(|(p, q)| f(*p, *q)).collect())
                }
                Op::Floor(a) | Op::Ceil(a) => match &cols[*a] {
                    Col::I(x) => Col::I(x.clone()),
                    Col::F(x) => {
                        let f: fn(f64) -> f64 = if matches!(op, Op::Floor(_)) {
                            f64::floor
                        } else {
                            f64::ceil
                        };
                        Col::F(x.iter().map(|v| f(*v)).collect())
                    }
                    _ => return None,
                },
                Op::Least(args) | Op::Greatest(args) => {
                    let least = matches!(op, Op::Least(_));
                    match &cols[args[0]] {
                        Col::I(x) => {
                            let mut acc = x.clone();
                            for a in &args[1..] {
                                let Col::I(y) = &cols[*a] else { return None };
                                for (p, q) in acc.iter_mut().zip(y) {
                                    if (least && *q < *p) || (!least && *q > *p) {
                                        *p = *q;
                                    }
                                }
                            }
                            Col::I(acc)
                        }
                        Col::F(x) => {
                            let mut acc = x.clone();
                            for a in &args[1..] {
                                let Col::F(y) = &cols[*a] else { return None };
                                if y.iter().any(|v| v.is_nan()) {
                                    return None;
                                }
                                for (p, q) in acc.iter_mut().zip(y) {
                                    if (least && *q < *p) || (!least && *q > *p) {
                                        *p = *q;
                                    }
                                }
                            }
                            if acc.iter().any(|v| v.is_nan()) {
                                return None;
                            }
                            Col::F(acc)
                        }
                        Col::B(_) => return None,
                    }
                }
            };
            debug_assert!(matches!(
                (&col, types[k]),
                (Col::I(_), Ty::I) | (Col::F(_), Ty::F) | (Col::B(_), Ty::B)
            ));
            Some(col)
        }
    }
}

/// Below this cost, the two branches of a conditional are computed on
/// all the elements rather than each on its own (see [`weights`]).
const CHEAP: u32 = 64;

/// The cost of each operation with its inputs, as a tree (a value read
/// twice counts twice), at most 1 << 20: one for an operation, ten for a
/// function of the math library.
fn weights(ops: &[Op]) -> Vec<u32> {
    let mut w: Vec<u32> = Vec::with_capacity(ops.len());
    let mut deps = Vec::new();
    for op in ops {
        deps.clear();
        op_inputs(op, &mut deps);
        let own = match op {
            Op::Math(..) | Op::Atan2(..) | Op::Pow(..) => 10,
            _ => 1,
        };
        let total = deps
            .iter()
            .fold(own, |acc: u32, d| acc.saturating_add(w[*d]));
        w.push(total.min(1 << 20));
    }
    w
}

/// A context of the program: the elements it runs on (by their place
/// in the leaves), the values computed on them, and the contexts of the
/// branches of its conditionals, by condition and branch (with the
/// places of their elements among these).
struct Ctx {
    lanes: Lanes,
    cols: Vec<Option<Col>>,
    subs: std::collections::HashMap<(usize, bool), (Vec<u32>, Ctx)>,
}

impl Ctx {
    fn new(nops: usize, lanes: Lanes) -> Ctx {
        let mut cols = Vec::with_capacity(nops);
        cols.resize_with(nops, || None);
        Ctx {
            lanes,
            cols,
            subs: std::collections::HashMap::new(),
        }
    }
}

/// The elements of a context, by their place in the leaves: those of a
/// chunk, or some of them.
enum Lanes {
    Range(usize, usize),
    Some(Vec<u32>),
}

impl Lanes {
    fn len(&self) -> usize {
        match self {
            Lanes::Range(a, b) => b - a,
            Lanes::Some(l) => l.len(),
        }
    }

    /// The place in the leaves of the `i`th element.
    fn at(&self, i: u32) -> u32 {
        match self {
            Lanes::Range(a, _) => *a as u32 + i,
            Lanes::Some(l) => l[i as usize],
        }
    }
}

/// The values of `c` at the places `sel`.
fn gather_col(c: &Col, sel: &[u32]) -> Col {
    match c {
        Col::I(v) => Col::I(sel.iter().map(|i| v[*i as usize]).collect()),
        Col::F(v) => Col::F(sel.iter().map(|i| v[*i as usize]).collect()),
        Col::B(v) => Col::B(sel.iter().map(|i| v[*i as usize]).collect()),
    }
}

/// The values of `t` where `c` is true and of `f` where it is false, each
/// in order.
fn scatter2(c: &[bool], t: &Col, f: &Col) -> Option<Col> {
    fn go<T: Copy>(c: &[bool], t: &[T], f: &[T]) -> Option<Vec<T>> {
        let (mut i, mut j) = (0, 0);
        let mut out = Vec::with_capacity(c.len());
        for x in c {
            if *x {
                out.push(*t.get(i)?);
                i += 1;
            } else {
                out.push(*f.get(j)?);
                j += 1;
            }
        }
        Some(out)
    }
    Some(match (t, f) {
        (Col::I(t), Col::I(f)) => Col::I(go(c, t, f)?),
        (Col::F(t), Col::F(f)) => Col::F(go(c, t, f)?),
        (Col::B(t), Col::B(f)) => Col::B(go(c, t, f)?),
        _ => return None,
    })
}

/// The values computed so far, indexed as the operations: an input of
/// an operation is always computed before it.
struct Inputs<'a>(&'a [Option<Col>]);

impl std::ops::Index<usize> for Inputs<'_> {
    type Output = Col;
    fn index(&self, i: usize) -> &Col {
        self.0[i]
            .as_ref()
            .expect("an input is computed before its operation")
    }
}

impl Clone for Col {
    fn clone(&self) -> Col {
        match self {
            Col::I(v) => Col::I(v.clone()),
            Col::F(v) => Col::F(v.clone()),
            Col::B(v) => Col::B(v.clone()),
        }
    }
}

/// The operations whose values `op` reads.
fn op_inputs(op: &Op, out: &mut Vec<usize>) {
    match op {
        Op::Leaf(_) | Op::Int(_) | Op::Float(_) | Op::Bool(_) => {}
        Op::Arith(_, a, b) | Op::Cmp(_, a, b) | Op::And(a, b) | Op::Or(a, b) => {
            out.extend([*a, *b])
        }
        Op::Atan2(a, b) | Op::Pow(a, b) => out.extend([*a, *b]),
        Op::Not(a)
        | Op::Neg(a)
        | Op::Round(a)
        | Op::Abs(a)
        | Op::Sqrt(a)
        | Op::ToFloat(a)
        | Op::ToInt(a)
        | Op::Math(_, a)
        | Op::Floor(a)
        | Op::Ceil(a) => out.push(*a),
        Op::Cond(c, a, b) => out.extend([*c, *a, *b]),
        Op::Least(args) | Op::Greatest(args) => out.extend(args.iter().copied()),
    }
}

/// The values of an int or float column as floats (an int as the math
/// functions read it).
fn floats_of(c: &Col) -> Option<std::borrow::Cow<'_, [f64]>> {
    match c {
        Col::F(x) => Some(std::borrow::Cow::Borrowed(&x[..])),
        Col::I(x) => Some(std::borrow::Cow::Owned(
            x.iter().map(|v| *v as f64).collect(),
        )),
        Col::B(_) => None,
    }
}

/// The values of a leaf if they're all int64, float64 or bool, with no
/// null, error or union among them.
fn flat(v: &Any, n: usize) -> Option<Input> {
    if v.len() as usize != n {
        return None;
    }
    let mut kind = None;
    let mut probe = under(v);
    loop {
        match probe {
            Any::Float(f) if f.typ == Type::FLOAT64 => kind = Some(Kind::Float),
            Any::Int(i) if i.typ == Type::INT64 => kind = Some(Kind::Int),
            Any::Bool(_) => kind = Some(Kind::Bool),
            Any::View(w) => {
                probe = under(&w.any);
                continue;
            }
            Any::Dict(d) => {
                probe = under(&d.any);
                continue;
            }
            Any::Const(c) => {
                probe = under(&c.any);
                continue;
            }
            _ => {}
        }
        break;
    }
    Some(match kind? {
        Kind::Float => Input::F(gather(v, &|a| match a {
            Any::Float(f) => Some(&f.values[..]),
            _ => None,
        })?),
        Kind::Int => Input::I(gather(v, &|a| match a {
            Any::Int(i) => Some(&i.values[..]),
            _ => None,
        })?),
        _ => Input::B(
            (0..n as u32)
                .map(|s| superdb_vector::bool_value(v, s))
                .collect(),
        ),
    })
}

/// The offsets and values of `v`, a vector of arrays whose elements are
/// of type `ty` with no null, error or union among them (maybe under a
/// view or a constant); `None` otherwise.
fn flat_list(v: &Any, n: usize, ty: Ty) -> Option<(Vec<u32>, Input)> {
    if v.len() as usize != n {
        return None;
    }
    let (arr, index): (&Array, Option<Vec<u32>>) = match under(v) {
        Any::Array(a) => (a, None),
        Any::View(w) => match under(&w.any) {
            Any::Array(a) => (a, Some(w.index.clone())),
            _ => return None,
        },
        Any::Const(c) => match under(&c.any) {
            Any::Array(a) => (a, Some(vec![0; n])),
            _ => return None,
        },
        _ => return None,
    };
    let et = arr.values.typ();
    let want = match ty {
        Ty::I => Type::INT64,
        Ty::F => Type::FLOAT64,
        Ty::B => Type::BOOL,
    };
    if et != want {
        return None;
    }
    // Rows with no element need no values (the common `...p[2:]` of a
    // 2D position).
    let rows = |r: usize| -> usize {
        match &index {
            Some(ix) => ix[r] as usize,
            None => r,
        }
    };
    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0u32);
    let mut elems: Vec<u32> = Vec::new();
    for r in 0..n {
        let row = rows(r);
        let (a, b) = (arr.offsets[row], arr.offsets[row + 1]);
        elems.extend(a..b);
        offsets.push(elems.len() as u32);
    }
    if elems.is_empty() {
        let empty = match ty {
            Ty::I => Input::I(Vec::new()),
            Ty::F => Input::F(Vec::new()),
            Ty::B => Input::B(Vec::new()),
        };
        return Some((offsets, empty));
    }
    let all = flat(&arr.values, arr.values.len() as usize)?;
    fn pickv<T: Copy>(v: &[T], elems: &[u32]) -> Vec<T> {
        elems.iter().map(|e| v[*e as usize]).collect()
    }
    Some((
        offsets,
        match all {
            Input::I(v) => Input::I(pickv(&v, &elems)),
            Input::F(v) => Input::F(pickv(&v, &elems)),
            Input::B(v) => Input::B(pickv(&v, &elems)),
        },
    ))
}

/// The values of `v`, a float or int vector maybe under views,
/// dictionaries and constants, read with `vals`.
fn gather<T: Copy>(v: &Any, vals: &dyn Fn(&Any) -> Option<&[T]>) -> Option<Vec<T>> {
    let v = under(v);
    if let Some(x) = vals(v) {
        return Some(x.to_vec());
    }
    match v {
        Any::View(w) => {
            let inner = under(&w.any);
            if let Some(x) = vals(inner) {
                return Some(w.index.iter().map(|i| x[*i as usize]).collect());
            }
            let all = gather(inner, vals)?;
            Some(w.index.iter().map(|i| all[*i as usize]).collect())
        }
        Any::Dict(d) => {
            let all = gather(&d.any, vals)?;
            Some(d.index.iter().map(|i| all[*i as usize]).collect())
        }
        Any::Const(c) => {
            let all = gather(&c.any, vals)?;
            Some(vec![*all.first()?; v.len() as usize])
        }
        _ => None,
    }
}

fn bits(v: &[bool]) -> Bits {
    let mut words = vec![0u64; v.len().div_ceil(64)];
    for (i, b) in v.iter().enumerate() {
        if *b {
            words[i / 64] |= 1 << (i % 64);
        }
    }
    Bits::new(words, v.len() as u32)
}

fn arith_ints(o: ArithOp, x: &[i64], y: &[i64]) -> Option<Vec<i64>> {
    Some(match o {
        ArithOp::Add => x.iter().zip(y).map(|(a, b)| a.wrapping_add(*b)).collect(),
        ArithOp::Sub => x.iter().zip(y).map(|(a, b)| a.wrapping_sub(*b)).collect(),
        ArithOp::Mul => x.iter().zip(y).map(|(a, b)| a.wrapping_mul(*b)).collect(),
        // Division by zero is an error value: left to the vector operators.
        ArithOp::Div | ArithOp::Mod if y.contains(&0) => return None,
        ArithOp::Div => x.iter().zip(y).map(|(a, b)| a.wrapping_div(*b)).collect(),
        ArithOp::Mod => x.iter().zip(y).map(|(a, b)| a.wrapping_rem(*b)).collect(),
    })
}

fn arith_floats(o: ArithOp, x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
    Some(match o {
        ArithOp::Add => x.iter().zip(y).map(|(a, b)| a + b).collect(),
        ArithOp::Sub => x.iter().zip(y).map(|(a, b)| a - b).collect(),
        ArithOp::Mul => x.iter().zip(y).map(|(a, b)| a * b).collect(),
        ArithOp::Div => x.iter().zip(y).map(|(a, b)| a / b).collect(),
        ArithOp::Mod => return None,
    })
}

fn cmp<T: PartialOrd>(o: CmpOp, x: &[T], y: &[T]) -> Vec<bool> {
    let f: fn(&T, &T) -> bool = match o {
        CmpOp::Eq => |a, b| a == b,
        CmpOp::Ne => |a, b| a != b,
        CmpOp::Lt => |a, b| a < b,
        CmpOp::Le => |a, b| a <= b,
        CmpOp::Gt => |a, b| a > b,
        CmpOp::Ge => |a, b| a >= b,
    };
    x.iter().zip(y).map(|(a, b)| f(a, b)).collect()
}

fn pick3<T: Copy>(c: &[bool], x: &[T], y: &[T]) -> Vec<T> {
    c.iter()
        .zip(x.iter().zip(y))
        .map(|(c, (a, b))| if *c { *a } else { *b })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_test_program() {
        // (a - b) * 3 > 4 ? round(a * 0.5)::int64 : -a, a and b int64 leaves
        // given as constants.
        let ops = vec![
            Op::Int(7),
            Op::Int(2),
            Op::Arith(ArithOp::Sub, 0, 1),
            Op::Int(3),
            Op::Arith(ArithOp::Mul, 2, 3),
            Op::Int(4),
            Op::Cmp(CmpOp::Gt, 4, 5),
            Op::ToFloat(0),
            Op::Float(0.5),
            Op::Arith(ArithOp::Mul, 7, 8),
            Op::Round(9),
            Op::ToInt(10),
            Op::Neg(0),
            Op::Cond(6, 11, 12),
        ];
        let f = Fused::new(Vec::new(), ops);
        let types = f.types(&[]).unwrap();
        let Some(Col::I(v)) = f.run(&[], &types, 0, 3) else {
            panic!("ints");
        };
        assert_eq!(v, [4, 4, 4]);
    }

    #[test]
    fn branches_on_their_own_elements() {
        // x > 2 ? (x < 5 ? sqrt(x) + sin(x) ... : x * 10) : -x, with
        // branches dear enough to run each on its elements, a division by
        // zero (an int, which gives up) only where its branch isn't taken.
        let mut ops = vec![
            Op::Leaf(0),                   // 0 x
            Op::Float(2.0),                // 1
            Op::Cmp(CmpOp::Gt, 0, 1),      // 2 x > 2
            Op::Float(5.0),                // 3
            Op::Cmp(CmpOp::Lt, 0, 3),      // 4 x < 5
            Op::Sqrt(0),                   // 5
            Op::Math(MathFn::Sin, 0),      // 6
            Op::Arith(ArithOp::Add, 5, 6), // 7
        ];
        // more math, so the branch is dear
        for _ in 0..8 {
            let last = ops.len() - 1;
            ops.push(Op::Math(MathFn::Cos, last));
        }
        let dear = ops.len() - 1;
        ops.extend([
            Op::Float(10.0),                             // dear + 1
            Op::Arith(ArithOp::Mul, 0, dear + 1),        // dear + 2
            Op::Cond(4, dear, dear + 2),                 // dear + 3
            Op::ToInt(0),                                // dear + 4
            Op::Int(0),                                  // dear + 5
            Op::Arith(ArithOp::Div, dear + 4, dear + 5), // dear + 6: x / 0
            Op::ToFloat(dear + 6),                       // dear + 7
            Op::Neg(0),                                  // dear + 8
            Op::Cmp(CmpOp::Lt, 0, 1),                    // dear + 9: x < 2
            Op::Cond(dear + 9, dear + 8, dear + 7),      // dear + 10: never x / 0 here
            Op::Cond(2, dear + 3, dear + 10),            // dear + 11
        ]);
        let x = [1.0, 3.0, 7.0, 0.5, 4.0, 9.0];
        let f = Fused::new(Vec::new(), ops);
        let inputs = [Input::F(x.to_vec())];
        let types = f.types(&inputs).unwrap();
        let Some(Col::F(v)) = f.run(&inputs, &types, 0, x.len()) else {
            panic!("floats");
        };
        let want: Vec<f64> = x
            .iter()
            .map(|x| {
                if *x > 2.0 {
                    if *x < 5.0 {
                        let mut y = x.sqrt() + super::super::function::math::gomath::sin(*x);
                        for _ in 0..8 {
                            y = super::super::function::math::gomath::cos(y);
                        }
                        y
                    } else {
                        x * 10.0
                    }
                } else {
                    -x
                }
            })
            .collect();
        assert_eq!(v, want);
    }

    /// A leaf or spread that gives a vector fixed in advance.
    struct Given(Any);

    impl crate::expr::Evaluator for Given {
        fn eval(&mut self, _: &Any) -> Any {
            self.0.clone()
        }
    }

    fn floats(v: &[f64]) -> Any {
        Float::new(Type::FLOAT64, v.to_vec()).into()
    }

    #[test]
    fn an_array_of_fixed_length() {
        // [x * 2.0, ...s, x] for x = 1, 2, 3 and s = [], [9], [7, 8].
        let rctx = crate::context::Context::new(superdb::Context::new());
        let x = floats(&[1.0, 2.0, 3.0]);
        let typ = rctx.sctx.lookup_type_array(&Type::FLOAT64);
        let s: Any = Array::new(typ, vec![0, 0, 1, 3], floats(&[9.0, 7.0, 8.0])).into();
        let ops = vec![Op::Leaf(0), Op::Float(2.0), Op::Arith(ArithOp::Mul, 0, 1)];
        let parts = vec![Part::Value(2), Part::Spread(0), Part::Value(0)];
        let mut f = Fused::new_list(
            &rctx,
            vec![Box::new(Given(x.clone()))],
            ops.clone(),
            vec![Box::new(Given(s))],
            parts.clone(),
        );
        let Some(Any::Array(out)) = f.eval(&x) else {
            panic!("an array");
        };
        assert_eq!(out.offsets, [0, 2, 5, 9]);
        let Any::Float(v) = &out.values else {
            panic!("floats");
        };
        assert_eq!(v.values, [2.0, 1.0, 4.0, 9.0, 2.0, 6.0, 7.0, 8.0, 3.0]);
        // A spread of ints with float elements gives up (a union).
        let ityp = rctx.sctx.lookup_type_array(&Type::INT64);
        let si: Any = Array::new(
            ityp,
            vec![0, 0, 0, 1],
            Int::new(Type::INT64, vec![5]).into(),
        )
        .into();
        let mut g = Fused::new_list(
            &rctx,
            vec![Box::new(Given(x.clone()))],
            ops,
            vec![Box::new(Given(si))],
            parts,
        );
        assert!(g.eval(&x).is_none());
    }

    #[test]
    fn a_record_of_fixed_fields() {
        // {d:x * 2.0, x:x, b:x > 1.5} for x = 1, 2.
        let rctx = crate::context::Context::new(superdb::Context::new());
        let x = floats(&[1.0, 2.0]);
        let ops = vec![
            Op::Leaf(0),
            Op::Float(2.0),
            Op::Arith(ArithOp::Mul, 0, 1),
            Op::Float(1.5),
            Op::Cmp(CmpOp::Gt, 0, 3),
        ];
        let fields = vec![
            ("d".to_string(), 2),
            ("x".to_string(), 0),
            ("b".to_string(), 4),
        ];
        let mut f = Fused::new_record(&rctx, vec![Box::new(Given(x.clone()))], ops, fields);
        let Some(Any::Record(r)) = f.eval(&x) else {
            panic!("a record");
        };
        assert_eq!(r.len(), 2);
        let (Any::Float(d), Any::Float(xs)) = (&r.fields[0], &r.fields[1]) else {
            panic!("floats");
        };
        assert_eq!(
            (&d.values[..], &xs.values[..]),
            (&[2.0, 4.0][..], &[1.0, 2.0][..])
        );
        assert!(!superdb_vector::bool_value(&r.fields[2], 0));
        assert!(superdb_vector::bool_value(&r.fields[2], 1));
    }

    #[test]
    fn falls_back() {
        // An int divided by zero, a NaN compared, mixed types.
        let div = Fused::new(
            Vec::new(),
            vec![Op::Int(1), Op::Int(0), Op::Arith(ArithOp::Div, 0, 1)],
        );
        let t = div.types(&[]).unwrap();
        assert!(div.run(&[], &t, 0, 2).is_none());
        let nan = Fused::new(
            Vec::new(),
            vec![
                Op::Float(f64::NAN),
                Op::Float(1.0),
                Op::Cmp(CmpOp::Lt, 0, 1),
            ],
        );
        let t = nan.types(&[]).unwrap();
        assert!(nan.run(&[], &t, 0, 2).is_none());
        let mixed = Fused::new(
            Vec::new(),
            vec![Op::Int(1), Op::Float(1.0), Op::Arith(ArithOp::Add, 0, 1)],
        );
        assert!(mixed.types(&[]).is_none());
    }
}
