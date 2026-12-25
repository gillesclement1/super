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
use superdb_vector::{Any, Bool, Float, Int, Kind, under};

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

/// A fused lambda: its leaves and its program, whose last operation is
/// the result.
pub struct Fused {
    leaves: Vec<BoxEval>,
    ops: Vec<Op>,
}

impl Fused {
    pub fn new(leaves: Vec<BoxEval>, ops: Vec<Op>) -> Fused {
        Fused { leaves, ops }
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
        let m = end - start;
        let mut cols: Vec<Col> = Vec::with_capacity(self.ops.len());
        for (k, op) in self.ops.iter().enumerate() {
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
            cols.push(col);
        }
        cols.pop()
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
