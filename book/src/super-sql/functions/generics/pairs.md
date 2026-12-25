# pairs

the consecutive elements of an array or set, two by two

## Synopsis

```
pairs(v: array|set) -> [[any]]|error
pairs(v: array|set, closed: bool) -> [[any]]|error
```

## Description

The `pairs` function returns the pairs of consecutive elements of `v`
as two-element arrays: `[[v[0],v[1]],[v[1],v[2]],...]`.  When `closed`
is true, the pair `[v[n-1],v[0]]` comes last, closing a ring.  An array
of fewer than two elements has no pairs.

With [`map`](map.md) and [`reduce`](reduce.md), `pairs` computes a
function of the edges of a line or a ring without a subquery, and with
[`map_at`](map_at.md) it applies to arrays at any depth.

(`pairs` is experimental and not in the Go implementation.)

## Examples

---

_The edges of a line, open and closed_
```mdtest-spq
# spq
values pairs(this), pairs(this, true)
# input
[1,2,3]
[7]
# expected output
[[1,2],[2,3]]
[[1,2],[2,3],[3,1]]
[]::[[int64]]
[]::[[int64]]
```

---

_The length of a planar line_
```mdtest-spq
# spq
values reduce(map(pairs(this), lambda e: sqrt(pow(e[1][0] - e[0][0], 2) + pow(e[1][1] - e[0][1], 2))), &sum)
# input
[[0.,0.],[3.,4.],[3.,0.]]
# expected output
9.
```
