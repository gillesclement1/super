# reduce

apply an aggregate function to the elements of an array, set or map

## Synopsis

```
reduce(v: array|set|map, agg: function) -> any
reduce(v: array|set|map, agg: function, n: int64) -> any
```

## Description

The `reduce` function applies the [aggregate function](../../aggregates/intro.md)
`agg`, given as `&<name>` (`&sum`, `&min`, `&max`, `&count`, `&collect`,
`&and`, `&or`, ...), to the elements of `v`, each value its own group.
For a map, the aggregate is over its values.  An empty `v` gives what the
aggregate gives for a group without values.

With a depth `n`, the aggregate is over all the elements at depth `n` of
`v`, in order, the arrays, sets and maps above them flattened:
`reduce(v, agg, 1)` is `reduce(v, agg)`, and `reduce(v, &collect, 2)`
flattens an array of arrays.  `n` is a constant from 1 to 32.  If the
elements above depth `n` are not all arrays, sets or maps, the result
is an error.

The aggregate runs once on the elements of all the rows, without a
subquery per row.

(`reduce` is experimental and not in the Go implementation.)

## Examples

---

_Sum and maximum of each array_
```mdtest-spq
# spq
values {sum:reduce(this, &sum), max:reduce(this, &max)}
# input
[1,2,3]
[]::[int64]
# expected output
{sum:6,max:3}
{sum:null,max:null}
```

---

_Over all the leaves of nested arrays, or flattened_
```mdtest-spq
# spq
values reduce(this, &sum, 2), reduce(this, &collect, 2)
# input
[[1,2],[3],[]]
# expected output
6
[1,2,3]
```

---

_A depth deeper than the value_
```mdtest-spq
# spq
values reduce(this, &sum, 2)
# input
[1,[2]]
# expected output
error({message:"reduce: the elements at depth 2 are not all arrays, sets or maps",on:[1,[2]]})
```
