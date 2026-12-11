# Range searches

A range search finds all points in the tree within a given distance of a query
point, including the points at exactly that distance.

```julia
inrange(tree, points, radius) -> idxs
inrangecount(tree, points, radius) -> count
```

```@repl inrange
import Random; Random.seed!(6) # hide
using NearestNeighbors
data = rand(2, 200);
tree = KDTree(data);
idxs = inrange(tree, [0.5, 0.5], 0.1)
```

The result is the indices of the points in `data`, in no particular order (use
`sort!` on it if needed). As for [nearest neighbor searches](knn.md), a
[`FilteredTree`](@ref) restricts the search to a subset of the points.

If only the number of points is needed, [`inrangecount`](@ref) counts them
without storing the indices:

```@repl inrange
inrangecount(tree, [0.5, 0.5], 0.1)
```

## Searching in a box

Instead of a point and a radius, `inrange` and `inrangecount` also accept a
[`HyperRectangle`](@ref) and then find the points inside that axis-aligned box.
The box is given by its lower and upper corner, and its bounds are inclusive.
This does not depend on the metric of the tree.

```@repl inrange
box = HyperRectangle([0.2, 0.3], [0.7, 0.5]);
idxs = inrange(tree, box);
length(idxs)
inrangecount(tree, box)
```

```@raw html
<details><summary>Code for the figure</summary>
```
```@example inrange
using CairoMakie

fig = Figure(size = (520, 480))
ax = Axis(fig[1, 1]; aspect = DataAspect())
poly!(ax, Rect2f(box.mins, box.maxes .- box.mins); color = (:orange, 0.15), strokecolor = :orange, strokewidth = 1.5)
scatter!(ax, data[1, :], data[2, :]; color = (:gray, 0.7), markersize = 6)
scatter!(ax, data[1, idxs], data[2, idxs]; color = :orange, markersize = 9)
nothing # hide
```
```@raw html
</details>
```

```@example inrange
fig # hide
```

A function can be passed as the first argument here as well, and box searches
work with a `FilteredTree`. They are not supported for a `PeriodicTree`.

## Many query points

With several query points, as the columns of a matrix or a vector of points,
the result has one entry per query point:

```@repl inrange
queries = rand(2, 3);
inrange(tree, queries, 0.1)
inrangecount(tree, queries, 0.1)
```

## Computing with the points in range

Often the indices are only an intermediate step towards something else: a
weighted sum over the points in range, the largest value among them, and so
on. Passing a function as the first argument calls it with the index and the
distance of every point in range, without creating a vector of indices. With
`do` syntax:

```@repl inrange
weights = rand(200);
total = Ref(0.0);
inrange(tree, [0.5, 0.5], 0.1) do i, d
    total[] += weights[i] * exp(-d^2)
end
total[]
```

This is also how to get the distances to the points in range:

```@repl inrange
idxs, dists = Int[], Float64[];
inrange(tree, [0.5, 0.5], 0.1) do i, d
    push!(idxs, i)
    push!(dists, d)
end
idxs
dists
```

## Pairs of points in the tree

[`inrange_pairs`](@ref) finds all pairs of points in the tree that are within
`radius` of each other. Each pair `(i, j)` is reported once, with `i < j`.

```@repl inrange
pairs = inrange_pairs(tree, 0.07);
length(pairs)
pairs[1:3]
```

Here every pair is drawn as a line between its two points:

```@raw html
<details><summary>Code for the figure</summary>
```
```@example inrange
using CairoMakie

fig = Figure(size = (520, 480))
ax = Axis(fig[1, 1]; aspect = DataAspect())
segments = [Point2f(data[:, i]) => Point2f(data[:, j]) for (i, j) in pairs]
linesegments!(ax, segments; color = :steelblue, linewidth = 1.5)
scatter!(ax, data[1, :], data[2, :]; color = :black, markersize = 5)
nothing # hide
```
```@raw html
</details>
```

```@example inrange
fig # hide
```

This is much faster than calling `inrange` for every point in the tree, since
the tree is traversed against itself only once.

## Reusing the output

[`inrange!`](@ref) appends the result for a single query point to an existing
(empty) vector, so that its memory can be reused between queries:

```@repl inrange
idxs = Int32[];
inrange!(idxs, tree, [0.5, 0.5], 0.1);
idxs
empty!(idxs);
inrange!(idxs, tree, [0.2, 0.2], 0.1);
idxs
```
