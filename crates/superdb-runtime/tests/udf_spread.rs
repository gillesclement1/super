//! A function of one argument evaluated once per distinct value of the
//! vector its argument views is evaluated on several threads when those
//! values are costly (port/DIVERGENCES.md, "runtime: a function's values
//! for its memo are evaluated on several threads"): in small pieces, but
//! in one piece per thread when its first values make a recursive call.
//! A recursion evaluates the values of a vector together, and every piece
//! of the vector makes its calls again.
//!
//! In a test binary of its own: it sets `SUPER_THREADS`.

use std::sync::Arc;

use superdb_compiler::{compiler, parser};
use superdb_runtime::exec::{Environment, Query};
use superdb_runtime::vio::Puller;
use superdb_vector::{to_values, unlabel};

const THREADS: usize = 4;

/// Runs `query` on [`THREADS`] threads: its output as SUP lines, and the
/// number of pieces of vectors functions evaluated on several threads.
fn run(query: &str) -> (Vec<String>, usize) {
    // SAFETY: this binary's only test sets it, before any thread reads it.
    unsafe { std::env::set_var("SUPER_THREADS", THREADS.to_string()) };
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
    (out, rctx.udf_pieces_spread())
}

/// 4,000 rows against 400 values {k, n} of a join, the function on the
/// right-hand values, summed.
fn query(func: &str) -> String {
    format!(
        "{func}
         values range(4000) | unnest this | values {{id:this, k:this % 400}}
         | join (values range(400) | unnest this | values {{k:this, n:8000 + this}}) as {{L, R}} on L.k = R.k
         | values w(R)
         | aggregate s:=sum(this)"
    )
}

const RS: &str = "fn rs(a, lo, hi): (hi - lo == 1 ? a[lo] : rs(a, lo, lo + (hi - lo) / 2) + rs(a, lo + (hi - lo) / 2, hi))";

#[test]
fn a_recursion_is_spread_in_one_piece_per_thread() {
    // Costly without recursion: small pieces.
    let (out, pieces) = run(&query(
        "fn w(r): (reduce(map(range(r.n), lambda x: x * x % 7), &sum))",
    ));
    assert_eq!(out.len(), 1);
    assert!(pieces > THREADS, "{pieces} pieces");
    // As costly, by a recursion: one piece per thread, the same sum.
    let (rout, rpieces) = run(&query(&format!(
        "{RS} fn w(r): (rs(map(range(r.n), lambda x: x * x % 7), 0, r.n))"
    )));
    assert!(rpieces > 0 && rpieces <= THREADS, "{rpieces} pieces");
    assert_eq!(rout, out);
    // A recursion in a branch its values don't take: small pieces.
    let (bout, bpieces) = run(&query(&format!(
        "{RS} fn w(r): (r.n < 0 ? rs([1], 0, 1) : reduce(map(range(r.n), lambda x: x * x % 7), &sum))"
    )));
    assert!(bpieces > THREADS, "{bpieces} pieces");
    assert_eq!(bout, out);
}
