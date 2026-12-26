//! Fusing the lambda of `map` and `map_at` (see [`crate::expr::fused`]):
//! the lambda's user functions are inlined into a program of operations
//! on int64, float64 and bool values, whose leaves are expressions of the
//! element compiled as usual.  (Not in Go: an extension of this engine.)

use std::collections::HashMap;

use superdb_dag as dag;

use super::Builder;
use crate::expr::fused::{ArithOp, CmpOp, Fused, MathFn, Op, Part};

/// The deepest the functions of a lambda are inlined.
const MAX_INLINE: usize = 64;

/// The most operations a program holds: a recursion that no literal
/// bounds stops there, and the lambda isn't fused.
const MAX_OPS: usize = 8192;

/// What a parameter of an inlined function stands for: an expression of
/// the element (a path, which fields and indexes extend), an operation
/// of the program, or a record of fixed fields, each an operation or a
/// record (a value of the program, not of the element).
#[derive(Clone)]
enum Bound {
    Path(dag::Expr),
    Op(usize),
    Rec(Vec<(String, Bound)>),
    /// An array of fixed length (a literal, a slice of one by literals).
    Arr(Vec<Bound>),
}

/// The program being built.
struct Fuser<'a> {
    b: &'a mut Builder,
    ops: Vec<Op>,
    leaves: Vec<dag::Expr>,
    /// The functions being inlined (a recursive one isn't).
    stack: Vec<String>,
    /// The spreads of an array result (`...p[2:]`): expressions of the
    /// element, compiled as usual.
    spreads: Vec<dag::Expr>,
    /// Set once the program holds [`MAX_OPS`] operations: nothing more
    /// is fused.
    over: bool,
    /// The constants of the program, by kind and bits.
    consts: HashMap<(u8, u64), usize>,
}

/// The result of a lambda: one operation, or the parts of an array of
/// fixed length (each element an operation, or a spread of an array of
/// the element).
enum Res {
    One(usize),
    List(Vec<Part>),
    /// A record of fixed fields, each an operation.
    Record(Vec<(String, usize)>),
}

impl Builder {
    /// The fused form of the lambda `call` of a map, or `None` if it has
    /// no operation to fuse (a lambda that is a leaf) or can't be fused.
    pub(super) fn fuse_lambda(&mut self, call: &dag::CallExpr) -> Option<Fused> {
        let mut f = Fuser {
            b: self,
            ops: Vec::new(),
            leaves: Vec::new(),
            stack: Vec::new(),
            spreads: Vec::new(),
            over: false,
            consts: HashMap::new(),
        };
        let e = dag::Expr::CallExpr(Box::new(call.clone()));
        let top = match f.result(&e, None)? {
            Res::One(top) => top,
            Res::List(parts) => {
                let mut leaves = Vec::with_capacity(f.leaves.len());
                for l in &f.leaves {
                    leaves.push(f.b.compile_expr(l).ok()?);
                }
                let mut spreads = Vec::with_capacity(f.spreads.len());
                for s in &f.spreads {
                    spreads.push(f.b.compile_expr(s).ok()?);
                }
                let rctx = f.b.rctx.clone();
                return Some(Fused::new_list(&rctx, leaves, f.ops, spreads, parts));
            }
            Res::Record(fields) => {
                let mut leaves = Vec::with_capacity(f.leaves.len());
                for l in &f.leaves {
                    leaves.push(f.b.compile_expr(l).ok()?);
                }
                let rctx = f.b.rctx.clone();
                return Some(Fused::new_record(&rctx, leaves, f.ops, fields));
            }
        };
        if matches!(f.ops[top], Op::Leaf(_)) {
            return None;
        }
        // The result is the last operation.
        if top != f.ops.len() - 1 {
            let op = f.ops[top].clone();
            f.ops.push(op);
        }
        let mut leaves = Vec::with_capacity(f.leaves.len());
        for l in &f.leaves {
            leaves.push(f.b.compile_expr(l).ok()?);
        }
        Some(Fused::new(leaves, f.ops))
    }
}

impl Fuser<'_> {
    /// The result of `e`: an array expression of fixed length (no more
    /// than one spread of a path or a slice of one, whose elements keep
    /// their place) at the top of the lambda, through the functions it
    /// calls, or one operation.
    fn result(&mut self, e: &dag::Expr, env: Option<&HashMap<String, Bound>>) -> Option<Res> {
        match e {
            dag::Expr::ArrayExpr(a) => {
                let mut parts = Vec::with_capacity(a.elems.len());
                for el in &a.elems {
                    match el {
                        dag::VectorElem::VectorValue(v) => {
                            parts.push(Part::Value(self.op(v.expr.as_ref()?, env)?));
                        }
                        dag::VectorElem::Spread(sp) => {
                            let x = elem_expr(sp.expr.as_ref()?, env)?;
                            if !is_path_or_slice(&x) || !self.spreads.is_empty() {
                                return None;
                            }
                            self.spreads.push(x);
                            parts.push(Part::Spread(self.spreads.len() - 1));
                        }
                    }
                }
                if !parts.iter().any(|p| matches!(p, Part::Value(_))) {
                    return None;
                }
                Some(Res::List(parts))
            }
            dag::Expr::RecordExpr(r) => {
                let mut fields: Vec<(String, usize)> = Vec::with_capacity(r.elems.len());
                for el in &r.elems {
                    let dag::RecordElem::Field(fd) = el else {
                        return None;
                    };
                    if fields.iter().any(|(n, _)| *n == fd.name) {
                        return None;
                    }
                    fields.push((fd.name.clone(), self.op(fd.value.as_ref()?, env)?));
                }
                if fields.is_empty() {
                    return None;
                }
                Some(Res::Record(fields))
            }
            dag::Expr::CallExpr(call) => {
                if let Some(f) = self.b.defs.func(&call.tag).cloned()
                    && self.stack.len() < MAX_INLINE
                    && !self.stack.contains(&call.tag)
                    && f.params.len() == call.args.len()
                    && matches!(
                        f.expr,
                        Some(dag::Expr::ArrayExpr(_)) | Some(dag::Expr::CallExpr(_))
                    )
                {
                    let inner = self.bind(&f.params, &call.args, env)?;
                    self.stack.push(call.tag.clone());
                    let out = self.result(f.expr.as_ref()?, Some(&inner));
                    self.stack.pop();
                    return out;
                }
                Some(Res::One(self.op(e, env)?))
            }
            _ => Some(Res::One(self.op(e, env)?)),
        }
    }

    /// The parameters `params` of a function bound to its arguments
    /// `args` in the scope `env`.
    fn bind(
        &mut self,
        params: &[String],
        args: &[dag::Expr],
        env: Option<&HashMap<String, Bound>>,
    ) -> Option<HashMap<String, Bound>> {
        let mut inner = HashMap::new();
        for (p, a) in params.iter().zip(args) {
            // A path stays a path, so its fields and indexes are
            // leaves; anything else is computed by the program.
            let bound = if is_path(a) {
                // A parameter of a record stays that record.
                match lookup(a, env) {
                    Some(b) => b,
                    None => Bound::Path(elem_expr(a, env)?),
                }
            } else {
                let (ops, leaves) = (self.ops.len(), self.leaves.len());
                match self.value(a, env) {
                    Some(b) => b,
                    None => {
                        if self.over {
                            return None;
                        }
                        // What the attempt added is dropped.
                        self.ops.truncate(ops);
                        self.leaves.truncate(leaves);
                        Bound::Path(elem_expr(a, env)?)
                    }
                }
            };
            inner.insert(p.clone(), bound);
        }
        Some(inner)
    }

    fn push(&mut self, op: Op) -> usize {
        // A constant is computed once: an earlier one of the same value
        // (still in the program) is reused.
        let key = match op {
            Op::Int(x) => Some((0u8, x as u64)),
            Op::Float(x) => Some((1u8, x.to_bits())),
            Op::Bool(x) => Some((2u8, x as u64)),
            _ => None,
        };
        if let Some(key) = key {
            if let Some(&i) = self.consts.get(&key)
                && i < self.ops.len()
                && same_const(&self.ops[i], &op)
            {
                return i;
            }
            self.consts.insert(key, self.ops.len());
        }
        self.ops.push(op);
        self.ops.len() - 1
    }

    /// `push`, unless the program is full.
    fn push_checked(&mut self, op: Op) -> Option<usize> {
        if self.over || self.ops.len() >= MAX_OPS {
            self.over = true;
            return None;
        }
        Some(self.push(op))
    }

    /// The value of `e`: a record of fixed fields (a record expression,
    /// with spreads of records; a parameter bound to one, or a field of
    /// one; a conditional of two records of the same fields, field by
    /// field; a call of a function giving one), or one operation.
    fn value(&mut self, e: &dag::Expr, env: Option<&HashMap<String, Bound>>) -> Option<Bound> {
        use dag::Expr;
        if self.over {
            return None;
        }
        match e {
            Expr::RecordExpr(r) => {
                let mut fields: Vec<(String, Bound)> = Vec::with_capacity(r.elems.len());
                for el in &r.elems {
                    match el {
                        dag::RecordElem::Field(fd) => {
                            let v = self.value(fd.value.as_ref()?, env)?;
                            match fields.iter_mut().find(|(n, _)| *n == fd.name) {
                                Some(f) => f.1 = v,
                                None => fields.push((fd.name.clone(), v)),
                            }
                        }
                        dag::RecordElem::Spread(sp) => {
                            let Bound::Rec(rf) = self.value(sp.expr.as_ref()?, env)? else {
                                return None;
                            };
                            for (n, v) in rf {
                                match fields.iter_mut().find(|(m, _)| *m == n) {
                                    Some(f) => f.1 = v,
                                    None => fields.push((n, v)),
                                }
                            }
                        }
                    }
                }
                Some(Bound::Rec(fields))
            }
            Expr::ArrayExpr(a) => {
                let mut out = Vec::with_capacity(a.elems.len());
                for el in &a.elems {
                    let dag::VectorElem::VectorValue(v) = el else {
                        return None;
                    };
                    out.push(self.value(v.expr.as_ref()?, env)?);
                }
                Some(Bound::Arr(out))
            }
            Expr::SliceExpr(x) if !x.base1 => {
                let Bound::Arr(a) = self.value(x.expr.as_ref()?, env)? else {
                    return None;
                };
                let mut bound = |b: &Option<dag::Expr>, dflt: usize| -> Option<usize> {
                    match b {
                        None => Some(dflt),
                        Some(b) => {
                            let i = self.op(b, env)?;
                            match self.ops[i] {
                                Op::Int(v) if v >= 0 && (v as usize) <= a.len() => Some(v as usize),
                                _ => None,
                            }
                        }
                    }
                };
                let (from, to) = (bound(&x.from, 0)?, bound(&x.to, a.len())?);
                Some(Bound::Arr(a.get(from..to.max(from))?.to_vec()))
            }
            Expr::IndexExpr(x) if !x.base1 && lookup(e, env).is_none() && !is_path(e) => {
                let Bound::Arr(a) = self.value(x.expr.as_ref()?, env)? else {
                    return None;
                };
                let i = self.op(x.index.as_ref()?, env)?;
                match self.ops[i] {
                    Op::Int(v) if v >= 0 => a.get(v as usize).cloned(),
                    _ => None,
                }
            }
            Expr::ThisExpr(_) | Expr::DotExpr(_) | Expr::IndexExpr(_)
                if lookup(e, env).is_some() =>
            {
                lookup(e, env)
            }
            Expr::DotExpr(d) => match self.value(d.lhs.as_ref()?, env)? {
                Bound::Rec(fields) => fields
                    .into_iter()
                    .find(|(n, _)| *n == d.rhs)
                    .map(|(_, v)| v),
                _ => None,
            },
            Expr::CondExpr(c) => {
                let k = self.op(c.cond.as_ref()?, env)?;
                if let Op::Bool(b) = self.ops[k] {
                    let chosen = if b { &c.then } else { &c.r#else };
                    return self.value(chosen.as_ref()?, env);
                }
                let a = self.value(c.then.as_ref()?, env)?;
                let b = self.value(c.r#else.as_ref()?, env)?;
                self.cond(k, a, b)
            }
            Expr::CallExpr(call) if self.b.defs.func(&call.tag).is_some() => {
                let f = self.b.defs.func(&call.tag).cloned()?;
                if self.stack.len() >= MAX_INLINE || f.params.len() != call.args.len() {
                    return None;
                }
                let inner = self.bind(&f.params, &call.args, env)?;
                self.stack.push(call.tag.clone());
                let out = self.value(f.expr.as_ref()?, Some(&inner));
                self.stack.pop();
                out
            }
            _ => Some(Bound::Op(self.op(e, env)?)),
        }
    }

    /// `k ? a : b` of two values, a record field by field.
    fn cond(&mut self, k: usize, a: Bound, b: Bound) -> Option<Bound> {
        match (a, b) {
            (Bound::Op(x), Bound::Op(y)) => Some(Bound::Op(self.push_checked(Op::Cond(k, x, y))?)),
            (Bound::Arr(x), Bound::Arr(y)) if x.len() == y.len() => {
                let mut out = Vec::with_capacity(x.len());
                for (v, w) in x.into_iter().zip(y) {
                    out.push(self.cond(k, v, w)?);
                }
                Some(Bound::Arr(out))
            }
            (Bound::Rec(x), Bound::Rec(mut y)) => {
                if x.len() != y.len() {
                    return None;
                }
                let mut out = Vec::with_capacity(x.len());
                for (n, v) in x {
                    let j = y.iter().position(|(m, _)| *m == n)?;
                    let (_, w) = y.swap_remove(j);
                    out.push((n, self.cond(k, v, w)?));
                }
                Some(Bound::Rec(out))
            }
            _ => None,
        }
    }

    /// An int, float or bool constant of operation `i`.
    fn constant(&self, i: usize) -> Option<&Op> {
        match &self.ops[i] {
            o @ (Op::Int(_) | Op::Float(_) | Op::Bool(_)) => Some(o),
            _ => None,
        }
    }

    /// `l op r` of two constants, where its value is certain: integer
    /// `+ - *` without overflow, comparisons of two ints, of two floats
    /// (no NaN) or of two bools, `and` and `or` of two bools.
    fn fold(&self, op: &str, l: usize, r: usize) -> Option<Op> {
        use std::cmp::Ordering;
        let (x, y) = (self.constant(l)?, self.constant(r)?);
        let ord = match (x, y) {
            (Op::Int(a), Op::Int(b)) => {
                match op {
                    "+" => return a.checked_add(*b).map(Op::Int),
                    "-" => return a.checked_sub(*b).map(Op::Int),
                    "*" => return a.checked_mul(*b).map(Op::Int),
                    _ => {}
                }
                a.cmp(b)
            }
            (Op::Float(a), Op::Float(b)) => {
                // The same arithmetic as the program's, done once.
                let v = match op {
                    "+" => Some(a + b),
                    "-" => Some(a - b),
                    "*" => Some(a * b),
                    "/" => Some(a / b),
                    _ => None,
                };
                if let Some(v) = v {
                    return (!v.is_nan()).then_some(Op::Float(v));
                }
                a.partial_cmp(b)?
            }
            (Op::Bool(a), Op::Bool(b)) => match op {
                "and" => return Some(Op::Bool(*a && *b)),
                "or" => return Some(Op::Bool(*a || *b)),
                "==" => return Some(Op::Bool(a == b)),
                "!=" => return Some(Op::Bool(a != b)),
                _ => return None,
            },
            _ => return None,
        };
        Some(Op::Bool(match op {
            "==" => ord == Ordering::Equal,
            "!=" => ord != Ordering::Equal,
            "<" => ord == Ordering::Less,
            "<=" => ord != Ordering::Greater,
            ">" => ord == Ordering::Greater,
            ">=" => ord != Ordering::Less,
            _ => return None,
        }))
    }

    fn leaf(&mut self, e: dag::Expr) -> usize {
        let i = match self.leaves.iter().position(|l| *l == e) {
            Some(i) => i,
            None => {
                self.leaves.push(e);
                self.leaves.len() - 1
            }
        };
        self.push(Op::Leaf(i))
    }

    /// The operation computing `e`, in the scope `env` (the parameters of
    /// the function being inlined; `None` at the top, where `this` is the
    /// element).
    fn op(&mut self, e: &dag::Expr, env: Option<&HashMap<String, Bound>>) -> Option<usize> {
        use dag::Expr;
        match e {
            Expr::PrimitiveExpr(p) => {
                match superdb::sup::parse_value(self.b.sctx(), &p.value).ok()? {
                    superdb::Value::Int64(x) => Some(self.push(Op::Int(x))),
                    superdb::Value::Float64(x) if !x.is_nan() => Some(self.push(Op::Float(x))),
                    superdb::Value::Bool(x) => Some(self.push(Op::Bool(x))),
                    _ => None,
                }
            }
            Expr::BinaryExpr(b) => {
                let (l, r) = (b.lhs.as_ref()?, b.rhs.as_ref()?);
                // A path compared with a string literal (the kind of a
                // record, say) is a leaf: a bool of the element.
                if matches!(b.op.as_str(), "==" | "!=") && (is_string_lit(l) || is_string_lit(r)) {
                    let x = elem_expr(e, env)?;
                    let Expr::BinaryExpr(xb) = &x else {
                        return None;
                    };
                    let (xl, xr) = (xb.lhs.as_ref()?, xb.rhs.as_ref()?);
                    if !((is_path(xl) && is_string_lit(xr)) || (is_string_lit(xl) && is_path(xr))) {
                        return None;
                    }
                    return Some(self.leaf(x));
                }
                let arith = match b.op.as_str() {
                    "+" => Some(ArithOp::Add),
                    "-" => Some(ArithOp::Sub),
                    "*" => Some(ArithOp::Mul),
                    "/" => Some(ArithOp::Div),
                    "%" => Some(ArithOp::Mod),
                    _ => None,
                };
                let cmp = match b.op.as_str() {
                    "==" => Some(CmpOp::Eq),
                    "!=" => Some(CmpOp::Ne),
                    "<" => Some(CmpOp::Lt),
                    "<=" => Some(CmpOp::Le),
                    ">" => Some(CmpOp::Gt),
                    ">=" => Some(CmpOp::Ge),
                    _ => None,
                };
                if arith.is_none() && cmp.is_none() && !matches!(b.op.as_str(), "and" | "or") {
                    return self.as_leaf(e, env);
                }
                let a = self.op(l, env)?;
                let c = self.op(r, env)?;
                if let Some(k) = self.fold(b.op.as_str(), a, c) {
                    return self.push_checked(k);
                }
                self.push_checked(match (arith, cmp, b.op.as_str()) {
                    (Some(o), _, _) => Op::Arith(o, a, c),
                    (_, Some(o), _) => Op::Cmp(o, a, c),
                    (_, _, "and") => Op::And(a, c),
                    _ => Op::Or(a, c),
                })
            }
            Expr::UnaryExpr(u) => {
                let a = self.op(u.operand.as_ref()?, env)?;
                match (u.op.as_str(), &self.ops[a]) {
                    ("-", Op::Float(x)) => return Some(self.push(Op::Float(-x))),
                    ("-", Op::Int(x)) if *x != i64::MIN => return Some(self.push(Op::Int(-x))),
                    ("!", Op::Bool(x)) => return Some(self.push(Op::Bool(!x))),
                    _ => {}
                }
                match u.op.as_str() {
                    "!" => Some(self.push(Op::Not(a))),
                    "-" => Some(self.push(Op::Neg(a))),
                    _ => None,
                }
            }
            Expr::CondExpr(c) => {
                let k = self.op(c.cond.as_ref()?, env)?;
                // A constant condition (a literal bound to a parameter,
                // say) leaves one branch: a recursion it bounds ends.
                if let Op::Bool(t) = self.ops[k] {
                    return self.op(
                        if t {
                            c.then.as_ref()?
                        } else {
                            c.r#else.as_ref()?
                        },
                        env,
                    );
                }
                let a = self.op(c.then.as_ref()?, env)?;
                let b = self.op(c.r#else.as_ref()?, env)?;
                self.push_checked(Op::Cond(k, a, b))
            }
            Expr::CallExpr(call) => self.call(e, call, env),
            Expr::IndexExpr(_) | Expr::SliceExpr(_) | Expr::ArrayExpr(_)
                if lookup(e, env).is_none() && !is_path(e) =>
            {
                match self.value(e, env)? {
                    Bound::Op(i) => Some(i),
                    _ => None,
                }
            }
            Expr::ThisExpr(_) | Expr::DotExpr(_) | Expr::IndexExpr(_) => match lookup(e, env) {
                Some(Bound::Op(i)) => Some(i),
                Some(Bound::Rec(_) | Bound::Arr(_)) => None,
                Some(Bound::Path(_)) | None => {
                    if let Expr::DotExpr(d) = e
                        && !is_path(e)
                        && let Some(Bound::Rec(fields)) = self.value(d.lhs.as_ref()?, env)
                    {
                        return match fields.into_iter().find(|(n, _)| *n == d.rhs)? {
                            (_, Bound::Op(i)) => Some(i),
                            _ => None,
                        };
                    }
                    self.as_leaf(e, env)
                }
            },
            _ => self.as_leaf(e, env),
        }
    }

    /// `e` as a leaf: an expression of the element.
    fn as_leaf(&mut self, e: &dag::Expr, env: Option<&HashMap<String, Bound>>) -> Option<usize> {
        // Only a path is a leaf: anything else (a call of another
        // function, say) would be evaluated twice when the fused form
        // falls back, so the lambda isn't fused.
        let e = elem_expr(e, env)?;
        if !is_path(&e) {
            return None;
        }
        Some(self.leaf(e))
    }

    fn call(
        &mut self,
        e: &dag::Expr,
        call: &dag::CallExpr,
        env: Option<&HashMap<String, Bound>>,
    ) -> Option<usize> {
        if let Some(f) = self.b.defs.func(&call.tag).cloned() {
            // A recursive function is inlined too: a constant condition
            // (`k <= 1` of a literal) ends it, or the depth or the size of
            // the program, and then the lambda isn't fused.
            if self.over || self.stack.len() >= MAX_INLINE || f.params.len() != call.args.len() {
                return self.as_leaf(e, env);
            }
            let inner = self.bind(&f.params, &call.args, env)?;
            self.stack.push(call.tag.clone());
            let out = match self.value(f.expr.as_ref()?, Some(&inner)) {
                Some(Bound::Op(i)) => Some(i),
                _ => None,
            };
            self.stack.pop();
            return out;
        }
        let one = |s: &mut Self, op: fn(usize) -> Op| -> Option<usize> {
            let [a] = call.args.as_slice() else {
                return None;
            };
            let a = s.op(a, env)?;
            Some(s.push(op(a)))
        };
        match call.tag.as_str() {
            "sin" => one(self, |a| Op::Math(MathFn::Sin, a)),
            "cos" => one(self, |a| Op::Math(MathFn::Cos, a)),
            "tan" => one(self, |a| Op::Math(MathFn::Tan, a)),
            "asin" => one(self, |a| Op::Math(MathFn::Asin, a)),
            "acos" => one(self, |a| Op::Math(MathFn::Acos, a)),
            "atan" => one(self, |a| Op::Math(MathFn::Atan, a)),
            "exp" => one(self, |a| Op::Math(MathFn::Exp, a)),
            "log" => one(self, |a| Op::Math(MathFn::Log, a)),
            "floor" => one(self, Op::Floor),
            "ceil" => one(self, Op::Ceil),
            "atan2" | "pow" => {
                let [a, b] = call.args.as_slice() else {
                    return None;
                };
                let (a, b) = (self.op(a, env)?, self.op(b, env)?);
                Some(self.push(if call.tag == "atan2" {
                    Op::Atan2(a, b)
                } else {
                    Op::Pow(a, b)
                }))
            }
            "pi" if call.args.is_empty() => Some(self.push(Op::Float(std::f64::consts::PI))),
            // The length of an array of the program is known.
            "len"
                if call.args.len() == 1
                    && !is_path(&call.args[0])
                    && matches!(
                        call.args[0],
                        dag::Expr::ArrayExpr(_) | dag::Expr::SliceExpr(_)
                    )
                    || matches!(call.args.as_slice(), [a] if matches!(lookup(a, env), Some(Bound::Arr(_)))) =>
            {
                match self.value(&call.args[0], env)? {
                    Bound::Arr(a) => Some(self.push(Op::Int(a.len() as i64))),
                    _ => None,
                }
            }
            "round" => one(self, Op::Round),
            "abs" => one(self, Op::Abs),
            "sqrt" => one(self, Op::Sqrt),
            "least" | "greatest" if !call.args.is_empty() => {
                let mut args = Vec::with_capacity(call.args.len());
                for a in &call.args {
                    args.push(self.op(a, env)?);
                }
                Some(self.push(if call.tag == "least" {
                    Op::Least(args)
                } else {
                    Op::Greatest(args)
                }))
            }
            "cast" => {
                let [a, dag::Expr::TypeExpr(t)] = call.args.as_slice() else {
                    return self.as_leaf(e, env);
                };
                let typ = self.b.lookup_type(t.id).ok()?;
                let op: fn(usize) -> Op = if typ == superdb::Type::FLOAT64 {
                    Op::ToFloat
                } else if typ == superdb::Type::INT64 {
                    Op::ToInt
                } else {
                    return self.as_leaf(e, env);
                };
                let a = self.op(a, env)?;
                Some(self.push(op(a)))
            }
            _ => self.as_leaf(e, env),
        }
    }
}

/// Whether two constants are the same (a float bit for bit).
fn same_const(a: &Op, b: &Op) -> bool {
    match (a, b) {
        (Op::Int(x), Op::Int(y)) => x == y,
        (Op::Float(x), Op::Float(y)) => x.to_bits() == y.to_bits(),
        (Op::Bool(x), Op::Bool(y)) => x == y,
        _ => false,
    }
}

/// What `e`, a parameter or a field of one (`s.lam`), stands for when
/// it is a value of the program: an operation or a record.  `None` for
/// anything else (a path of the element, say).
fn lookup(e: &dag::Expr, env: Option<&HashMap<String, Bound>>) -> Option<Bound> {
    match e {
        dag::Expr::ThisExpr(t) => {
            let (first, rest) = t.chain.split_first()?;
            let mut b = env?.get(&first.id)?;
            for c in rest {
                let Bound::Rec(fields) = b else {
                    return None;
                };
                b = &fields.iter().find(|(n, _)| *n == c.id)?.1;
            }
            match b {
                Bound::Path(_) => None,
                b => Some(b.clone()),
            }
        }
        dag::Expr::DotExpr(d) => match lookup(d.lhs.as_ref()?, env)? {
            Bound::Rec(fields) => fields
                .into_iter()
                .find(|(n, _)| *n == d.rhs)
                .map(|(_, v)| v),
            _ => None,
        },
        dag::Expr::IndexExpr(x) if !x.base1 => {
            let Bound::Arr(a) = lookup(x.expr.as_ref()?, env)? else {
                return None;
            };
            let dag::Expr::PrimitiveExpr(p) = x.index.as_ref()? else {
                return None;
            };
            let i: usize = p.value.parse().ok()?;
            a.into_iter().nth(i)
        }
        _ => None,
    }
}

/// Whether `e` is a path: `this` and its fields, with indexes by
/// literals.
fn is_path(e: &dag::Expr) -> bool {
    match e {
        dag::Expr::ThisExpr(_) => true,
        dag::Expr::DotExpr(d) => d.lhs.as_ref().is_some_and(is_path),
        dag::Expr::IndexExpr(i) => {
            i.expr.as_ref().is_some_and(is_path)
                && matches!(i.index, Some(dag::Expr::PrimitiveExpr(_)))
        }
        _ => false,
    }
}

/// Whether `e` is a string literal.
fn is_string_lit(e: &dag::Expr) -> bool {
    matches!(e, dag::Expr::PrimitiveExpr(p) if p.value.starts_with('"'))
}

/// Whether `e` is a path or a slice of one by literals (`p[2:]`).
fn is_path_or_slice(e: &dag::Expr) -> bool {
    match e {
        dag::Expr::SliceExpr(s) => {
            s.expr.as_ref().is_some_and(is_path)
                && s.from
                    .as_ref()
                    .is_none_or(|x| matches!(x, dag::Expr::PrimitiveExpr(_)))
                && s.to
                    .as_ref()
                    .is_none_or(|x| matches!(x, dag::Expr::PrimitiveExpr(_)))
        }
        e => is_path(e),
    }
}

/// `e` as an expression of the element: the parameters of the functions
/// inlined replaced by what they stand for, which must be expressions of
/// the element (a parameter bound to an operation can't be).  `None` if
/// it can't be, or if `e` holds something whose scope isn't the row (a
/// subquery, a lambda, an aggregate).
fn elem_expr(e: &dag::Expr, env: Option<&HashMap<String, Bound>>) -> Option<dag::Expr> {
    use dag::Expr;
    let rec = |x: &Option<Expr>| -> Option<Option<Expr>> {
        match x {
            Some(x) => Some(Some(elem_expr(x, env)?)),
            None => Some(None),
        }
    };
    Some(match e {
        Expr::ThisExpr(t) => {
            let Some(env) = env else {
                return Some(e.clone());
            };
            let first = t.chain.first()?;
            match env.get(&first.id)? {
                Bound::Op(_) | Bound::Rec(_) | Bound::Arr(_) => return None,
                Bound::Path(p) => {
                    let mut out = p.clone();
                    for c in &t.chain[1..] {
                        out = match &out {
                            Expr::ThisExpr(t2) => {
                                let mut t2 = t2.clone();
                                t2.chain.push(c.clone());
                                Expr::ThisExpr(t2)
                            }
                            other => Expr::DotExpr(Box::new(dag::DotExpr {
                                lhs: Some(other.clone()),
                                rhs: c.id.clone(),
                                noneish: c.noneish,
                                nullish: c.nullish,
                            })),
                        };
                    }
                    out
                }
            }
        }
        Expr::PrimitiveExpr(_) | Expr::TypeExpr(_) => e.clone(),
        Expr::DotExpr(d) => Expr::DotExpr(Box::new(dag::DotExpr {
            lhs: rec(&d.lhs)?,
            ..(**d).clone()
        })),
        Expr::IndexExpr(i) => Expr::IndexExpr(Box::new(dag::IndexExpr {
            expr: rec(&i.expr)?,
            index: rec(&i.index)?,
            base1: i.base1,
        })),
        Expr::BinaryExpr(b) => Expr::BinaryExpr(Box::new(dag::BinaryExpr {
            op: b.op.clone(),
            lhs: rec(&b.lhs)?,
            rhs: rec(&b.rhs)?,
        })),
        Expr::UnaryExpr(u) => Expr::UnaryExpr(Box::new(dag::UnaryExpr {
            op: u.op.clone(),
            operand: rec(&u.operand)?,
        })),
        Expr::SliceExpr(x) => Expr::SliceExpr(Box::new(dag::SliceExpr {
            expr: rec(&x.expr)?,
            from: rec(&x.from)?,
            to: rec(&x.to)?,
            base1: x.base1,
        })),
        Expr::CondExpr(c) => Expr::CondExpr(Box::new(dag::CondExpr {
            cond: rec(&c.cond)?,
            then: rec(&c.then)?,
            r#else: rec(&c.r#else)?,
        })),
        Expr::CallExpr(c) => {
            let mut args = Vec::with_capacity(c.args.len());
            for a in &c.args {
                args.push(elem_expr(a, env)?);
            }
            Expr::CallExpr(Box::new(dag::CallExpr {
                tag: c.tag.clone(),
                args,
            }))
        }
        _ => return None,
    })
}
