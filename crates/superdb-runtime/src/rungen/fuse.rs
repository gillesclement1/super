//! Fusing the lambda of `map` and `map_at` (see [`crate::expr::fused`]):
//! the lambda's user functions are inlined into a program of operations
//! on int64, float64 and bool values, whose leaves are expressions of the
//! element compiled as usual.  (Not in Go: an extension of this engine.)

use std::collections::HashMap;

use superdb_dag as dag;

use super::Builder;
use crate::expr::fused::{ArithOp, CmpOp, Fused, Op};

/// The deepest the functions of a lambda are inlined.
const MAX_INLINE: usize = 64;

/// What a parameter of an inlined function stands for: an expression of
/// the element (a path, which fields and indexes extend), or an operation
/// of the program.
#[derive(Clone)]
enum Bound {
    Path(dag::Expr),
    Op(usize),
}

/// The program being built.
struct Fuser<'a> {
    b: &'a mut Builder,
    ops: Vec<Op>,
    leaves: Vec<dag::Expr>,
    /// The functions being inlined (a recursive one isn't).
    stack: Vec<String>,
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
        };
        let e = dag::Expr::CallExpr(Box::new(call.clone()));
        let top = f.op(&e, None)?;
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
    fn push(&mut self, op: Op) -> usize {
        self.ops.push(op);
        self.ops.len() - 1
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
                Some(self.push(match (arith, cmp, b.op.as_str()) {
                    (Some(o), _, _) => Op::Arith(o, a, c),
                    (_, Some(o), _) => Op::Cmp(o, a, c),
                    (_, _, "and") => Op::And(a, c),
                    _ => Op::Or(a, c),
                }))
            }
            Expr::UnaryExpr(u) => {
                let a = self.op(u.operand.as_ref()?, env)?;
                match u.op.as_str() {
                    "!" => Some(self.push(Op::Not(a))),
                    "-" => Some(self.push(Op::Neg(a))),
                    _ => None,
                }
            }
            Expr::CondExpr(c) => {
                let k = self.op(c.cond.as_ref()?, env)?;
                let a = self.op(c.then.as_ref()?, env)?;
                let b = self.op(c.r#else.as_ref()?, env)?;
                Some(self.push(Op::Cond(k, a, b)))
            }
            Expr::CallExpr(call) => self.call(e, call, env),
            Expr::ThisExpr(t) => {
                if let Some(env) = env
                    && let [first] = t.chain.as_slice()
                    && let Some(Bound::Op(i)) = env.get(&first.id)
                {
                    return Some(*i);
                }
                self.as_leaf(e, env)
            }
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
            if self.stack.len() >= MAX_INLINE
                || self.stack.contains(&call.tag)
                || f.params.len() != call.args.len()
            {
                return self.as_leaf(e, env);
            }
            let mut inner = HashMap::new();
            for (p, a) in f.params.iter().zip(&call.args) {
                // A path stays a path, so its fields and indexes are
                // leaves; anything else is computed by the program.
                let bound = if is_path(a) {
                    Bound::Path(elem_expr(a, env)?)
                } else {
                    let (ops, leaves) = (self.ops.len(), self.leaves.len());
                    match self.op(a, env) {
                        Some(i) => Bound::Op(i),
                        None => {
                            // What the attempt added is dropped.
                            self.ops.truncate(ops);
                            self.leaves.truncate(leaves);
                            Bound::Path(elem_expr(a, env)?)
                        }
                    }
                };
                inner.insert(p.clone(), bound);
            }
            self.stack.push(call.tag.clone());
            let out = self.op(f.expr.as_ref()?, Some(&inner));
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
                Bound::Op(_) => return None,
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
