# search_sorted

where a value goes in a sorted array, by binary search

## Synopsis

```
search_sorted(a: [number]|[string], v: number|string) -> int64|error
```

## Description

The `search_sorted` function returns the number of elements of the
sorted array `a` that are less than `v`, found by binary search: the
position where `v` would be inserted to keep `a` sorted, before the
elements equal to it.  Numbers are compared as float64 unless the
elements and `v` are both int64; strings are compared byte by byte.  If
`a` isn't sorted in ascending order, the result is the position of some
element, but which is unspecified.

With [`pairs`](pairs.md), [`map`](map.md) and slices, `search_sorted`
finds the elements of a range of values without testing each element:
`a[search_sorted(a, lo):search_sorted(a, hi)]` holds the elements from
`lo` up to, not including, `hi`.

(`search_sorted` is experimental and not in the Go implementation.)

## Examples

---

_Insertion points_
```mdtest-spq
# spq
values search_sorted([1,3,3,7], this)
# input
0
3
4
9
# expected output
0
1
3
4
```

---

_The elements in a range of keys_
```mdtest-spq
# spq
values a[search_sorted(a, 3):search_sorted(a, 7)]
# input
{a:[1,3,3,5,7,9]}
# expected output
[3,3,5]
```
