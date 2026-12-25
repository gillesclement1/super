//! `pack` and `unpack`, which convert between values and their bytes in a
//! fixed binary layout.  (Not in Go: an extension of this engine.)
//!
//! The layout of a value comes from its type, so one pair of functions
//! covers every layout a type can describe:
//!
//! * a fixed-width number (`int8` to `int64`, `uint8` to `uint64`,
//!   `float16`, `float32`, `float64`) is its bytes in the byte order asked
//!   for, and a `bool` is one byte, 0 or 1;
//! * a record is its fields, in order, with no padding;
//! * an array or a set is its elements, in order, with no length (a
//!   layout that has a length stores it in a field of its own);
//! * a named type, a union or an option is the layout of its value;
//! * `bytes`, which only `pack` writes, are copied as they are, so `pack`
//!   also joins bytes.
//!
//! `pack(v)` and `pack(v, order)` give the bytes of `v`.
//! `unpack(b, offset, <T>)`, `unpack(b, offset, <T>, order)` and
//! `unpack(b, offset, <T>, order, counts)` read a value of type `T` from
//! the bytes `b`, starting at byte `offset`.  `order` is `"little"` (the
//! default) or `"big"`.  An array in `T` needs its number of elements:
//! `counts` is an integer, or an array of integers with one count for each
//! array of `T`, in the order the arrays appear in `T`, outermost first
//! (the elements of an array share the counts that follow its own).  For
//! example, `unpack(b, 9, <[[float64]]>, "little", [n, 2])` reads `n`
//! pairs of doubles.
//!
//! A row the function can't convert (an offset past the end of `b`, a type
//! with no fixed layout, a null in `v`...) gives an error value
//! `{message, on}` with the row's first argument, and the other rows are
//! converted.

use std::sync::Arc;

use superdb::Type;
use superdb_vector::scode::{self, Builder};
use superdb_vector::types::{Primitive, TypeView, view};
use superdb_vector::{
    Any, Bytes, Dynamic, DynamicValueBuilder, Error as ErrorVec, Kind, StringVec, bytes_value,
    merge_same_types, pick, stitch_vec, string_value, type_value_value, value_at,
};

use super::{Function, Spec};
use crate::context::Context;
use crate::expr::{CATCH_ALL, catch_first};

/// The function `name` if it's one of this module's.
pub(super) fn lookup(rctx: &Arc<Context>, name: &str) -> Option<Spec> {
    let rctx = rctx.clone();
    Some(match name {
        "pack" => Spec::new(Pack { rctx }, 1, 2),
        "unpack" => Spec::new(Unpack { rctx }, 3, 5),
        _ => return None,
    })
}

/// The width in bytes of a primitive with a fixed layout.
fn width(p: Primitive) -> Option<usize> {
    use Primitive as P;
    Some(match p {
        P::Uint8 | P::Int8 | P::Bool => 1,
        P::Uint16 | P::Int16 | P::Float16 => 2,
        P::Uint32 | P::Int32 | P::Float32 => 4,
        P::Uint64 | P::Int64 | P::Float64 => 8,
        _ => return None,
    })
}

/// Whether `order` is big-endian: `"big"` or `"little"`.
fn parse_order(order: &str) -> Result<bool, String> {
    match order {
        "little" => Ok(false),
        "big" => Ok(true),
        _ => Err(format!(
            "byte order must be \"little\" or \"big\", not {order:?}"
        )),
    }
}

/// The byte order at `slot` of the optional argument `order`.
fn order_at(order: Option<&Any>, slot: u32) -> Result<bool, String> {
    match order {
        None => Ok(false),
        Some(v) if v.kind() == Kind::String => parse_order(&string_value(v, slot)),
        Some(_) => Err("byte order must be a string".into()),
    }
}

/// The results of a function applied row by row: each row is a value
/// (a type and a body) or an error message.
struct Rows<'a> {
    rctx: &'a Context,
    /// For each row, its index among the values (`Ok`) or the errors.
    tags: Vec<Result<u32, u32>>,
    values: DynamicValueBuilder,
    nvalues: u32,
    err_msgs: Vec<String>,
    err_slots: Vec<u32>,
}

impl<'a> Rows<'a> {
    fn new(rctx: &'a Context) -> Rows<'a> {
        Rows {
            rctx,
            tags: Vec::new(),
            values: DynamicValueBuilder::new(),
            nvalues: 0,
            err_msgs: Vec::new(),
            err_slots: Vec::new(),
        }
    }

    fn value(&mut self, typ: &Type, body: &[u8]) {
        self.values.write(typ, body);
        self.tags.push(Ok(self.nvalues));
        self.nvalues += 1;
    }

    fn error(&mut self, slot: u32, msg: String) {
        self.tags.push(Err(self.err_msgs.len() as u32));
        self.err_msgs.push(msg);
        self.err_slots.push(slot);
    }

    /// The rows as one vector; `on` is the vector whose values the errors
    /// are on.
    fn build(self, name: &str, on: &Any) -> Any {
        let sctx = &self.rctx.sctx;
        let errs: Option<Any> = (!self.err_msgs.is_empty()).then(|| {
            let mut msgs = StringVec::new_empty(0);
            for m in &self.err_msgs {
                msgs.append(&format!("{name}: {m}"));
            }
            ErrorVec::new_vec_wrapped(sctx, msgs.into(), pick(on, &self.err_slots)).into()
        });
        if self.nvalues == 0 {
            // No values: the errors, or an empty vector for no rows.
            return errs.unwrap_or_else(|| pick(on, &[]));
        }
        let values = self.values.build(sctx);
        let Some(errs) = errs else {
            return values;
        };
        let tags = self
            .tags
            .iter()
            .map(|t| u32::from(t.is_err()))
            .collect::<Vec<_>>();
        let d: Any = Dynamic::new(tags, vec![values, errs]).into();
        merge_same_types(&stitch_vec(&d))
    }
}

/// `pack(v)`, `pack(v, order)` (see the module comment).
pub struct Pack {
    rctx: Arc<Context>,
}

impl Function for Pack {
    fn call(&mut self, args: &[Any]) -> Any {
        if let Some(vec) = catch_first(&self.rctx.sctx, CATCH_ALL, args, "pack") {
            return vec;
        }
        let vec = &args[0];
        let n = vec.len();
        let mut b = scode::Builder::new();
        let mut out = Bytes::new_empty(n);
        let mut errs: Vec<(u32, String)> = Vec::new();
        let mut buf = Vec::new();
        for slot in 0..n {
            buf.clear();
            let res = order_at(args.get(1), slot).and_then(|big| {
                let (typ, body) = value_at(&mut b, vec, slot);
                encode(&typ, body, big, &mut buf)
            });
            match res {
                Ok(()) => out.append(&buf),
                Err(msg) => {
                    out.append(&[]);
                    errs.push((slot, msg));
                }
            }
        }
        if errs.is_empty() {
            return out.into();
        }
        // Rebuild with the errors in their rows.
        let mut rows = Rows::new(&self.rctx);
        let out: Any = out.into();
        let mut next = errs.iter().peekable();
        for slot in 0..n {
            if let Some((s, msg)) = next.peek()
                && *s == slot
            {
                rows.error(slot, msg.clone());
                next.next();
            } else {
                rows.value(&Type::BYTES, bytes_value(&out, slot));
            }
        }
        rows.build("pack", vec)
    }
}

/// Appends the bytes of the value of type `t` with body `body` to `out`.
fn encode(t: &Type, body: &[u8], big: bool, out: &mut Vec<u8>) -> Result<(), String> {
    use Primitive as P;
    match view(t) {
        TypeView::Primitive(p) => match p {
            P::Uint8 | P::Uint16 | P::Uint32 | P::Uint64 => {
                let v = scode::decode_uint(body);
                put(out, &v.to_le_bytes()[..width(p).unwrap()], big);
            }
            P::Int8 | P::Int16 | P::Int32 | P::Int64 => {
                let v = scode::decode_int(body);
                put(out, &v.to_le_bytes()[..width(p).unwrap()], big);
            }
            // The bodies of floats are their IEEE 754 bytes, little-endian.
            P::Float16 | P::Float32 | P::Float64 => put(out, body, big),
            P::Bool => out.push(u8::from(scode::decode_bool(body))),
            P::Bytes => out.extend_from_slice(body),
            P::Null => return Err("null value".into()),
            _ => return Err(format!("no binary layout for type {}", sup_type(t))),
        },
        TypeView::Record(fields) => {
            let mut it = scode::Iter::new(body);
            for f in fields {
                encode(&f.ty, it.next_body(), big, out)?;
            }
        }
        TypeView::Array(e) | TypeView::Set(e) => {
            let mut it = scode::Iter::new(body);
            while !it.done() {
                encode(e, it.next_body(), big, out)?;
            }
        }
        TypeView::Named(_, inner) => encode(inner, body, big, out)?,
        TypeView::Union(types) => {
            let (tag, b) = scode::untag(body);
            encode(&types[tag], b, big, out)?;
        }
        TypeView::Option(inner) => match scode::decode_option(body) {
            Some(b) => encode(inner, b, big, out)?,
            None => return Err("none value".into()),
        },
        _ => return Err(format!("no binary layout for type {}", sup_type(t))),
    }
    Ok(())
}

/// Appends `le`, little-endian bytes, to `out` in the byte order asked for.
fn put(out: &mut Vec<u8>, le: &[u8], big: bool) {
    if big {
        out.extend(le.iter().rev());
    } else {
        out.extend_from_slice(le);
    }
}

fn sup_type(t: &Type) -> String {
    superdb::sup::format_type(t)
}

/// `unpack(b, offset, <T>)`, `unpack(b, offset, <T>, order)`,
/// `unpack(b, offset, <T>, order, counts)` (see the module comment).
pub struct Unpack {
    rctx: Arc<Context>,
}

impl Function for Unpack {
    fn call(&mut self, args: &[Any]) -> Any {
        let sctx = &self.rctx.sctx;
        if let Some(vec) = catch_first(sctx, CATCH_ALL, args, "unpack") {
            return vec;
        }
        let data = &args[0];
        let n = data.len();
        let mut rows = Rows::new(&self.rctx);
        if data.kind() == Kind::Null {
            return data.clone();
        }
        if data.kind() != Kind::Bytes {
            for slot in 0..n {
                rows.error(slot, "bytes argument required".into());
            }
            return rows.build("unpack", data);
        }
        if args[2].kind() != Kind::Type {
            for slot in 0..n {
                rows.error(slot, "the third argument must be a type".into());
            }
            return rows.build("unpack", data);
        }
        let mut sb = scode::Builder::new();
        let mut out = Builder::new();
        let mut counts = Vec::new();
        // The type of a constant argument is translated once.
        let mut last: Option<(Type, Type)> = None;
        for slot in 0..n {
            let res = (|| -> Result<Type, String> {
                let off = int_at(&mut sb, &args[1], slot).ok_or("offset must be an integer")?;
                let big = order_at(args.get(3), slot)?;
                counts.clear();
                if let Some(c) = args.get(4) {
                    let (t, body) = value_at(&mut sb, c, slot);
                    ints(&t, body, &mut counts).ok_or("counts must be integers")?;
                }
                let ext = type_value_value(&args[2], slot);
                let typ = match &last {
                    Some((e, t)) if *e == ext => t.clone(),
                    _ => {
                        let t = if sctx.is_local(&ext) {
                            ext.clone()
                        } else {
                            sctx.translate_type(&ext).map_err(|e| e.to_string())?
                        };
                        last = Some((ext, t.clone()));
                        t
                    }
                };
                let bytes = bytes_value(data, slot);
                let off = usize::try_from(off).map_err(|_| "negative offset")?;
                let mut r = Reader {
                    data: bytes,
                    pos: off,
                    big,
                };
                out.truncate();
                let used = decode(&typ, &mut r, &counts, &mut out)?;
                if used < counts.len() {
                    return Err(format!("{} counts given for {used} arrays", counts.len()));
                }
                Ok(typ)
            })();
            match res {
                Ok(typ) => rows.value(&typ, scode::body(out.bytes())),
                Err(msg) => rows.error(slot, msg),
            }
        }
        rows.build("unpack", data)
    }
}

/// The integer at `slot` of `vec`, if it's a signed or unsigned integer
/// that fits an `i64`.
fn int_at(b: &mut Builder, vec: &Any, slot: u32) -> Option<i64> {
    let (t, body) = value_at(b, vec, slot);
    let mut v = Vec::new();
    ints(&t, body, &mut v)?;
    (v.len() == 1 && !matches!(view(&t), TypeView::Array(_) | TypeView::Set(_))).then(|| v[0])
}

/// Appends to `out` the integers of the value of type `t` with body
/// `body`: an integer, or an array or set of integers.  `None` if it holds
/// anything else, or an unsigned integer too big for an `i64`.
fn ints(t: &Type, body: &[u8], out: &mut Vec<i64>) -> Option<()> {
    use Primitive as P;
    match view(t) {
        TypeView::Primitive(P::Int8 | P::Int16 | P::Int32 | P::Int64) => {
            out.push(scode::decode_int(body));
        }
        TypeView::Primitive(P::Uint8 | P::Uint16 | P::Uint32 | P::Uint64) => {
            out.push(i64::try_from(scode::decode_uint(body)).ok()?);
        }
        TypeView::Named(_, inner) => ints(inner, body, out)?,
        TypeView::Array(e) | TypeView::Set(e) => {
            let mut it = scode::Iter::new(body);
            while !it.done() {
                let b = it.next_body();
                match view(e) {
                    TypeView::Array(_) | TypeView::Set(_) => return None,
                    _ => ints(e, b, out)?,
                }
            }
        }
        _ => return None,
    }
    Some(())
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    big: bool,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len());
        let Some(end) = end else {
            return Err(format!(
                "reading {n} bytes at offset {} of {} bytes",
                self.pos,
                self.data.len()
            ));
        };
        let b = &self.data[self.pos..end];
        self.pos = end;
        Ok(b)
    }

    /// The next `n` bytes as a little-endian array of 8 bytes.
    fn le(&mut self, n: usize) -> Result<[u8; 8], String> {
        let b = self.take(n)?;
        let mut le = [0u8; 8];
        if self.big {
            for (k, &c) in b.iter().rev().enumerate() {
                le[k] = c;
            }
        } else {
            le[..n].copy_from_slice(b);
        }
        Ok(le)
    }
}

/// The number of counts an array of type `t` and the arrays in it need.
fn arity(t: &Type) -> usize {
    match view(t) {
        TypeView::Array(e) | TypeView::Set(e) => 1 + arity(e),
        TypeView::Record(fields) => fields.iter().map(|f| arity(&f.ty)).sum(),
        TypeView::Named(_, inner) => arity(inner),
        _ => 0,
    }
}

/// Reads a value of type `t` from `r` and appends it to `out`, as a tagged
/// value.  Returns the number of counts used.
fn decode(t: &Type, r: &mut Reader, counts: &[i64], out: &mut Builder) -> Result<usize, String> {
    use Primitive as P;
    match view(t) {
        TypeView::Primitive(p) => {
            let Some(w) = width(p) else {
                return Err(format!("no binary layout for type {}", sup_type(t)));
            };
            let le = r.le(w)?;
            match p {
                P::Uint8 | P::Uint16 | P::Uint32 | P::Uint64 => {
                    out.append(&scode::encode_uint(u64::from_le_bytes(le)));
                }
                P::Int8 | P::Int16 | P::Int32 | P::Int64 => {
                    // Sign-extend from the width.
                    let shift = 64 - 8 * w as u32;
                    let v = (i64::from_le_bytes(le) << shift) >> shift;
                    out.append(&scode::encode_int(v));
                }
                P::Float16 | P::Float32 | P::Float64 => out.append(&le[..w]),
                P::Bool => out.append(&scode::encode_bool(le[0] != 0)),
                _ => unreachable!("width of a layout primitive"),
            }
            Ok(0)
        }
        TypeView::Record(fields) => {
            out.begin_container();
            let mut used = 0;
            for f in fields {
                used += decode(&f.ty, r, &counts[used.min(counts.len())..], out)?;
            }
            out.end_container();
            Ok(used)
        }
        TypeView::Array(e) | TypeView::Set(e) => {
            let Some(&n) = counts.first() else {
                return Err(format!("no count for the array type {}", sup_type(t)));
            };
            let n = usize::try_from(n).map_err(|_| format!("negative count {n}"))?;
            // A count can't ask for more elements than the bytes hold,
            // nor, for elements that may take no bytes, more than a range
            // may.
            let left = r.data.len() - r.pos.min(r.data.len());
            let size = min_size(e);
            if (size > 0 && n > left / size) || (size == 0 && n > MAX_ZERO_SIZED) {
                return Err(format!(
                    "{n} elements of {} at offset {} of {} bytes",
                    sup_type(e),
                    r.pos,
                    r.data.len()
                ));
            }
            let rest = &counts[1..];
            let need = arity(e);
            out.begin_container();
            for _ in 0..n {
                decode(e, r, rest, out)?;
            }
            if n == 0 && need > rest.len() {
                // Check the counts of an empty array too.
                return Err(format!("no count for the array type {}", sup_type(e)));
            }
            if matches!(view(t), TypeView::Set(_)) {
                out.transform_container(scode::normalize_set);
            }
            out.end_container();
            Ok(1 + need)
        }
        TypeView::Named(_, inner) => decode(inner, r, counts, out),
        _ => Err(format!("no binary layout for type {}", sup_type(t))),
    }
}

/// The most elements of an array whose elements may take no bytes.
const MAX_ZERO_SIZED: usize = 1 << 26;

/// The fewest bytes a value of type `t` takes (0 for an array, whose
/// count may be 0).
fn min_size(t: &Type) -> usize {
    match view(t) {
        TypeView::Primitive(p) => width(p).unwrap_or(0),
        TypeView::Record(fields) => fields.iter().map(|f| min_size(&f.ty)).sum(),
        TypeView::Named(_, inner) => min_size(inner),
        _ => 0,
    }
}
