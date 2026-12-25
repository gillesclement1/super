# reverse

reverse the order of the elements of an array, at any depth

## Synopsis

```
reverse(v: array) -> array|error
reverse(v: array|set|map, n: int64) -> array|set|map|error
```

## Description

The `reverse` function returns the array `v` with its elements in the
reverse order.  With a depth `n`, it reverses the elements at depth `n`
within each array that holds them: `reverse(v, 1)` is `reverse(v)`,
`reverse(v, 2)` reverses each element of `v`, and so on.  The arrays,
sets and maps above depth `n` keep their order.  `n` is a constant from
1 to 32.

The arrays holding the elements at depth `n` must be arrays; above them,
an element that is not an array, set or map gives an error in its place.

(`reverse` is experimental and not in the Go implementation.)

## Examples

---

_Reverse an array_
```mdtest-spq
# spq
values reverse(this)
# input
[1,2,3]
[]::[int64]
# expected output
[3,2,1]
[]::[int64]
```

---

_Reverse each ring of a polygon, not the order of the rings_
```mdtest-spq
# spq
values reverse(this, 2)
# input
[[[0,0],[1,0],[1,1]],[[5,5],[6,6]]]
# expected output
[[[1,1],[1,0],[0,0]],[[6,6],[5,5]]]
```

---

_A value that is not an array_
```mdtest-spq
# spq
values reverse(this)
# input
"abc"
# expected output
error({message:"reverse: array required",on:"abc"})
```
