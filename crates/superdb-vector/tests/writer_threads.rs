//! The column writer encodes frames on other threads (`encode_threads`)
//! and writes them in order: the bytes are those of one thread, which are
//! Go's.  (Not in Go: Go encodes each frame when it ends.)

use superdb::Context;
use superdb::bsup::Reader;
use superdb_vector::bsup::{WriterOpts, new_writer};
use superdb_vector::from_values;

/// Values of several types, so that frames have unions, records, arrays of
/// floats (the segments LZ4 compresses) and strings.
fn values(sctx: &Context) -> Vec<superdb::Value> {
    let mut text = String::new();
    for i in 0..400 {
        match i % 4 {
            0 => text.push_str(&format!(
                "{{id:{i},g:{{type:\"Polygon\",coordinates:[[[{x},{y}],[{x1},{y}],[{x1},{y1}],[{x},{y}]]]}}}}\n",
                x = -71.0 - f64::from(i) * 0.001,
                y = 46.0 + f64::from(i) * 0.0007,
                x1 = -71.0 - f64::from(i) * 0.001 + 0.01,
                y1 = 46.0 + f64::from(i) * 0.0007 + 0.01,
            )),
            1 => text.push_str(&format!("{{id:{i},name:\"n{i}\",tags:[\"a\",\"b{i}\"]}}\n")),
            2 => text.push_str(&format!("{i}\n")),
            _ => text.push_str(&format!("[{}.5,{}.25]\n", i, i * 3)),
        }
    }
    let mut r = superdb::sup::Reader::new(sctx, text.as_bytes());
    let mut out = Vec::new();
    while let Some(v) = r.read().unwrap() {
        out.push(v);
    }
    out
}

/// The values written with `threads`, in frames of `cap` values, pushed
/// `chunk` at a time.
fn write(threads: usize, cap: u64, chunk: usize) -> Vec<u8> {
    let sctx = Context::new();
    let vals = values(&sctx);
    let mut w = new_writer(
        Vec::new(),
        WriterOpts {
            frame_cap: cap,
            rows: false,
            encode_threads: threads,
        },
    );
    for part in vals.chunks(chunk) {
        w.push(&from_values(&sctx, part).unwrap()).unwrap();
    }
    w.close().unwrap()
}

#[test]
fn same_bytes_as_one_thread() {
    for (cap, chunk) in [(1, 1), (3, 2), (7, 5), (50, 13), (1000, 400)] {
        let one = write(1, cap, chunk);
        for threads in [2, 4, 16] {
            assert!(
                write(threads, cap, chunk) == one,
                "cap {cap} chunk {chunk} threads {threads}"
            );
        }
    }
}

#[test]
fn reads_back() {
    let b = write(8, 3, 2);
    let mut r = Reader::new(&b[..]);
    let mut got = Vec::new();
    while let Some(v) = r.next_value().unwrap() {
        got.push(superdb::sup::format_value(&v));
    }
    let want: Vec<String> = values(&Context::new())
        .iter()
        .map(superdb::sup::format_value)
        .collect();
    assert_eq!(got, want);
}
