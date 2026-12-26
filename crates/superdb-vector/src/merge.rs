//! Merging the vectors of a dynamic that have the same type (Go's
//! `vector/vbuild/merge.go`), by writing them into a [`crate::vbuild`]
//! builder of their type.

use crate::Any;
pub use crate::vbuild::merge;

/// Go's `mergeSameTypes` (in `runtime/expr/superdefuse.go`): a Dynamic
/// with its vectors of the same type merged (Go's
/// `MergeSameTypesInDynamic`), or any other vector unchanged.
pub fn merge_same_types(vec: &Any) -> Any {
    match vec {
        Any::Dynamic(d) => crate::vbuild::merge_same_types_in_dynamic(d),
        _ => vec.clone(),
    }
}

/// The vectors `vecs`, all of one type, one after the other, when each is
/// plain: int and float values, or arrays, sets, records and named types
/// of them (no view, constant, dictionary, union or error).  `None` otherwise, for the general merge.  (Not in Go: the
/// chunks of `map`'s function put back together without a builder.)
pub fn concat_plain(vecs: &[Any]) -> Option<Any> {
    let first = vecs.first()?;
    // Only a plain vector has a type to compare (a Dynamic has none).
    if !vecs.iter().all(|v| {
        matches!(
            v,
            Any::Float(_)
                | Any::Int(_)
                | Any::Array(_)
                | Any::Set(_)
                | Any::Named(_)
                | Any::Record(_)
        )
    }) {
        return None;
    }
    let typ = first.typ();
    if vecs.iter().any(|v| v.typ() != typ) {
        return None;
    }
    concat_same(vecs)
}

fn concat_same(vecs: &[Any]) -> Option<Any> {
    use crate::{Array, Float, Int, Named, Record, Set};
    Some(match vecs.first()? {
        Any::Float(f) => {
            let mut out = Vec::with_capacity(vecs.iter().map(|v| v.len() as usize).sum());
            for v in vecs {
                let Any::Float(x) = v else { return None };
                out.extend_from_slice(&x.values);
            }
            Float::new(f.typ.clone(), out).into()
        }
        Any::Int(i) => {
            let mut out = Vec::with_capacity(vecs.iter().map(|v| v.len() as usize).sum());
            for v in vecs {
                let Any::Int(x) = v else { return None };
                out.extend_from_slice(&x.values);
            }
            Int::new(i.typ.clone(), out).into()
        }
        Any::Array(a) => {
            let (offsets, inner) = concat_lists(vecs, |v| match v {
                Any::Array(x) => Some((&x.offsets[..], &x.values)),
                _ => None,
            })?;
            Array::new(a.typ.clone(), offsets, inner).into()
        }
        Any::Set(a) => {
            let (offsets, inner) = concat_lists(vecs, |v| match v {
                Any::Set(x) => Some((&x.offsets[..], &x.values)),
                _ => None,
            })?;
            Set::new(a.typ.clone(), offsets, inner).into()
        }
        Any::Named(n) => {
            let mut inner = Vec::with_capacity(vecs.len());
            for v in vecs {
                let Any::Named(x) = v else { return None };
                inner.push(x.any.clone());
            }
            Named::new(n.typ.clone(), concat_same(&inner)?).into()
        }
        Any::Record(r) => {
            let mut fields = Vec::with_capacity(r.fields.len());
            for k in 0..r.fields.len() {
                let mut col = Vec::with_capacity(vecs.len());
                for v in vecs {
                    let Any::Record(x) = v else { return None };
                    col.push(x.fields.get(k)?.clone());
                }
                fields.push(concat_same(&col)?);
            }
            let len = vecs.iter().map(|v| v.len()).sum();
            Record::new(r.typ.clone(), fields, len).into()
        }
        _ => return None,
    })
}

/// The offsets and values of the lists of `vecs` one after the other.
fn concat_lists<'a>(
    vecs: &'a [Any],
    parts: impl Fn(&'a Any) -> Option<(&'a [u32], &'a Any)>,
) -> Option<(Vec<u32>, Any)> {
    let mut offsets = Vec::with_capacity(vecs.iter().map(|v| v.len() as usize).sum::<usize>() + 1);
    offsets.push(0u32);
    let mut inner = Vec::with_capacity(vecs.len());
    let mut base = 0u32;
    for v in vecs {
        let (offs, vals) = parts(v)?;
        let start = *offs.first()?;
        if start != 0 || *offs.last()? != vals.len() {
            return None;
        }
        offsets.extend(offs[1..].iter().map(|o| o + base));
        base += vals.len();
        inner.push(vals.clone());
    }
    Some((offsets, concat_same(&inner)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Array, Float, Int};
    use superdb::Type;

    #[test]
    fn plain_vectors_one_after_the_other() {
        let sctx = superdb::Context::new();
        let typ = sctx.lookup_type_array(&Type::FLOAT64);
        let a: Any = Array::new(
            typ.clone(),
            vec![0, 2, 3],
            Float::new(Type::FLOAT64, vec![1.0, 2.0, 3.0]).into(),
        )
        .into();
        let b: Any = Array::new(
            typ.clone(),
            vec![0, 0, 1],
            Float::new(Type::FLOAT64, vec![4.0]).into(),
        )
        .into();
        let Some(Any::Array(c)) = concat_plain(&[a.clone(), b]) else {
            panic!("an array");
        };
        assert_eq!(c.offsets, [0, 2, 3, 3, 4]);
        let Any::Float(v) = &c.values else {
            panic!("floats")
        };
        assert_eq!(v.values, [1.0, 2.0, 3.0, 4.0]);
        // Two types, or a vector that isn't plain: the general merge.
        let i: Any = Int::new(Type::INT64, vec![1]).into();
        assert!(concat_plain(&[a.clone(), i]).is_none());
        let view: Any = crate::View::new(a.clone(), vec![1]).into();
        assert!(concat_plain(&[a.clone(), view]).is_none());
        let d: Any = crate::Dynamic::new(vec![0], vec![a.clone()]).into();
        assert!(concat_plain(&[d, a]).is_none());
    }
}
