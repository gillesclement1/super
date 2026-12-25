# map_at

apply a function to the elements at a given depth of nested arrays, sets or maps

## Synopsis

```
map_at(v: array|set|map, n: int64, f: function) -> array|set|map|error
map_at(v: array|set|map, n: int64, f: function, arg: any, ...) -> array|set|map|error
```

## Description

The `map_at` function applies `f` to every element at depth `n` of `v`
and returns `v` with the same structure: depth 1 is the elements of `v`
(`map_at(v, 1, f)` is [`map(v, f)`](map.md)), depth 2 the elements of
those elements, and so on.  The arrays, sets and maps above depth `n`
are kept as they are, and a map keeps its keys: `f` is applied to its
values.  `n` is a constant from 1 to 32.

As with `map`, `f` is an existing function or a lambda expression, and
more arguments are passed to `f` with each element, using the values of
the element's row.

`f` is evaluated once on all the elements at depth `n` of all the rows,
without a subquery per row.

An element above depth `n` that is not an array, set or map gives an
error in its place.

(`map_at` is experimental and not in the Go implementation.)

## Examples

---

_Swap the two numbers of each position of a polygon's rings_
```mdtest-spq
# spq
values map_at(this, 2, lambda p: [p[1], p[0]])
# input
[[[1,2],[3,4],[1,2]]]
# expected output
[[[2,1],[4,3],[2,1]]]
```

---

_Translate positions with a value from the row_
```mdtest-spq
# spq
values map_at(rings, 2, lambda p, d: [p[0] + d, p[1]], dx)
# input
{rings:[[[0.,0.],[1.,0.]],[[5.,5.]]],dx:10.}
# expected output
[[[10.,0.],[11.,0.]],[[15.,5.]]]
```

---

_The values of a map, keys kept_
```mdtest-spq
# spq
values map_at(this, 2, lambda x: x * 10)
# input
map{"a":[1,2],"b":[3]}
# expected output
map{"a":[10,20],"b":[30]}
```

---

_A depth deeper than some of the values_
```mdtest-spq
# spq
values map_at(this, 3, lambda x: x * 2)
# input
[[1],[[2,3]]]
# expected output
[[error({message:"map_at: depth 3 is deeper than the value's arrays, sets and maps",on:1})],[[4,6]]]
```
