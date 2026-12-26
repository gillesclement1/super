//! A function of one argument evaluated once per distinct value of the
//! vector its argument views is evaluated on several threads when those
//! values are costly (port/DIVERGENCES.md, "runtime: a function's values
//! for its memo are evaluated on several threads"), but not when its body
//! makes a recursive call: a recursion evaluates the values of a vector
//! together, and pieces of the vector would each make its calls again.
//!
//! In a test binary of its own: it sets `SUPER_THREADS`.

use std::sync::Arc;

use superdb_compiler::{compiler, parser};
use superdb_runtime::exec::{Environment, Query};
use superdb_runtime::vio::Puller;
use superdb_vector::{to_values, unlabel};

/// Runs `query` on 4 threads: its output as SUP lines, and the number of
/// copies of function bodies compiled to evaluate them on several threads.
fn run(query: &str) -> (Vec<String>, usize) {
    // SAFETY: this binary's only test sets it, before any thread reads it.
    unsafe { std::env::set_var("SUPER_THREADS", "4") };
    let ast = parser::parse_text(query).unwrap();
    let env = compiler::Environment {
        dynamic: true,
        ..Default::default()
    };
    let mut main = compiler::analyze(&ast, &env, false).unwrap();
    compiler::optimize(&mut main, &env, 0).unwrap();
    let rctx = superdb_runtime::Context::new(superdb::Context::new());
    let mut q = Query::new(&rctx, Arc::new(Environment::new()), &main).unwrap();
    let mut f = superdb::sup::Formatter::new();
    let mut out = Vec::new();
    while let Some(vec) = q.pull(false).unwrap() {
        if let (Some(vec), _) = unlabel(&vec) {
            for v in to_values(vec).unwrap() {
                out.push(f.format(&v));
            }
        }
    }
    drop(q);
    (out, rctx.udf_copies_compiled())
}

/// 4,000 rows against 400 values {k, n} of a join, the function on the
/// right-hand values, summed.
fn query(func: &str) -> String {
    format!(
        "{func}
         values range(4000) | unnest this | values {{id:this, k:this % 400}}
         | join (values range(400) | unnest this | values {{k:this, n:2000 + this}}) as {{L, R}} on L.k = R.k
         | values w(R)
         | aggregate s:=sum(this)"
    )
}

#[test]
fn a_recursive_function_is_not_spread() {
    // Costly without recursion: spread (the control).
    let (out, copies) = run(&query(
        "fn w(r): (reduce(map(range(r.n), lambda x: x * x % 7), &sum))",
    ));
    assert_eq!(out.len(), 1);
    assert!(copies > 0, "the costly function was not spread");
    // As costly, with a recursion in its body: not spread, the same sum.
    let (rout, rcopies) = run(&query(
        "fn rs(a, lo, hi): (hi - lo == 1 ? a[lo] : rs(a, lo, lo + (hi - lo) / 2) + rs(a, lo + (hi - lo) / 2, hi))
         fn w(r): (rs(map(range(r.n), lambda x: x * x % 7), 0, r.n))",
    ));
    assert_eq!(rcopies, 0, "the recursive function was spread");
    assert_eq!(rout, out);
}
