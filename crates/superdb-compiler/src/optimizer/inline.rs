//! Inlining calls of user functions in a filter, for the pruners only.
//! (Not in Go: an extension of this engine.)
//!
//! A pruner sees comparisons of fields with literals.  A filter written
//! with a function, as in
//!
//! ```text
//! fn in_box(b, x0, y0, x1, y1): b.x1 >= x0 and b.x0 <= x1 and b.y1 >= y0 and b.y0 <= y1
//! where in_box(bbox, -75.0, 46.0, -74.9, 46.1)
//! ```
//!
//! has the same comparisons once the call is replaced by the function's
//! body with its arguments in place of its parameters.  [`for_pruning`]
//! does that for arguments that are fields or literals, and folds the
//! arithmetic of number literals the replacement makes (`x0 - d`).  What
//! it can't inline becomes a [`BadExpr`], which no pruner uses, so a
//! conjunction still prunes on its other terms.  The filter itself is
//! unchanged: its result only feeds the pruners, which as always can only
//! skip data the filter would drop.

use std::collections::HashMap;

use superdb_dag::{BadExpr, BinaryExpr, Expr, FuncDef, PrimitiveExpr, ThisExpr};

use crate::semantic::grow;

/// The deepest nesting of calls inlined.
const MAX_DEPTH: usize = 8;

/// `e` with the calls of `funcs` in it inlined (see the module comment).
pub(super) fn for_pruning(e: &Expr, funcs: &HashMap<String, FuncDef>) -> Expr {
    inline(e, funcs, &HashMap::new(), 0)
}

fn bad() -> Expr {
    BadExpr {}.into()
}

/// `e` with its parameters (`params`: name to argument) replaced and its
/// calls inlined, at call depth `depth`.
fn inline(
    e: &Expr,
    funcs: &HashMap<String, FuncDef>,
    params: &HashMap<String, Expr>,
    depth: usize,
) -> Expr {
    grow(|| match e {
        Expr::BinaryExpr(b) => {
            let side = |s: &Option<Expr>| s.as_ref().map(|s| inline(s, funcs, params, depth));
            let (lhs, rhs) = (side(&b.lhs), side(&b.rhs));
            fold(&b.op, lhs.as_ref(), rhs.as_ref()).unwrap_or_else(|| {
                BinaryExpr {
                    op: b.op.clone(),
                    lhs,
                    rhs,
                }
                .into()
            })
        }
        Expr::PrimitiveExpr(_) => e.clone(),
        Expr::ThisExpr(t) => {
            // In a function's body, a path starts with a parameter.
            if depth == 0 {
                return e.clone();
            }
            let Some(first) = t.chain.first() else {
                return bad();
            };
            match params.get(&first.id) {
                Some(Expr::ThisExpr(arg)) => {
                    let mut chain = arg.chain.clone();
                    chain.extend(t.chain[1..].iter().cloned());
                    ThisExpr { chain }.into()
                }
                Some(lit @ Expr::PrimitiveExpr(_)) if t.chain.len() == 1 => lit.clone(),
                _ => bad(),
            }
        }
        Expr::CallExpr(c) => {
            let Some(f) = funcs.get(&c.tag) else {
                return if depth == 0 { e.clone() } else { bad() };
            };
            let Some(body) = &f.expr else {
                return bad();
            };
            if depth >= MAX_DEPTH || f.params.len() != c.args.len() {
                return bad();
            }
            let mut inner = HashMap::new();
            for (p, a) in f.params.iter().zip(&c.args) {
                let a = inline(a, funcs, params, depth);
                if !matches!(a, Expr::ThisExpr(_) | Expr::PrimitiveExpr(_)) {
                    // A parameter bound to anything else can't be used.
                    continue;
                }
                inner.insert(p.clone(), a);
            }
            inline(body, funcs, &inner, depth + 1)
        }
        // Outside of a function, what has no calls to inline is kept for
        // the pruners as it is.
        _ if depth == 0 => e.clone(),
        _ => bad(),
    })
}

/// A number of a literal: an int64, or a float64 when `float`.
fn number(e: Option<&Expr>) -> Option<(f64, i64, bool)> {
    let Some(Expr::PrimitiveExpr(p)) = e else {
        return None;
    };
    let v = p.value.as_str();
    if v.contains("::") {
        return None;
    }
    if let Ok(i) = v.parse::<i64>() {
        return Some((i as f64, i, false));
    }
    if !v.contains(['.', 'e', 'E']) {
        return None;
    }
    let f = v.parse::<f64>().ok()?;
    f.is_finite().then_some((f, 0, true))
}

/// The literal for `op` of two number literals, if both are numbers and
/// `op` is +, - or *.
fn fold(op: &str, lhs: Option<&Expr>, rhs: Option<&Expr>) -> Option<Expr> {
    let (lf, li, lfloat) = number(lhs)?;
    let (rf, ri, rfloat) = number(rhs)?;
    let value = if lfloat || rfloat {
        let f = match op {
            "+" => lf + rf,
            "-" => lf - rf,
            "*" => lf * rf,
            _ => return None,
        };
        if !f.is_finite() {
            return None;
        }
        // Debug formatting keeps a decimal point or an exponent, as a
        // float64 literal needs.
        format!("{f:?}")
    } else {
        let i = match op {
            "+" => li.checked_add(ri)?,
            "-" => li.checked_sub(ri)?,
            "*" => li.checked_mul(ri)?,
            _ => return None,
        };
        i.to_string()
    };
    Some(PrimitiveExpr { value }.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(v: &str) -> Expr {
        PrimitiveExpr {
            value: v.to_string(),
        }
        .into()
    }

    #[test]
    fn folds_numbers() {
        let f = |op, a, b| fold(op, Some(&lit(a)), Some(&lit(b)));
        let Some(Expr::PrimitiveExpr(ref p)) = f("-", "-75.", "0.5") else {
            panic!("no fold");
        };
        assert_eq!(p.value, "-75.5");
        let Some(Expr::PrimitiveExpr(ref p)) = f("*", "3", "4") else {
            panic!("no fold");
        };
        assert_eq!(p.value, "12");
        assert!(f("/", "3", "4").is_none());
        assert!(f("+", "1::int8", "4").is_none());
        assert!(f("+", "9223372036854775807", "1").is_none());
        assert!(f("+", "\"a\"", "1").is_none());
    }
}
