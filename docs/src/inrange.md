# Range searches

A range search finds all points in the tree within a given distance of a query
point.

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

```@example inrange
using CairoMakie, Main.DocFigures # hide
fig = Figure(size = (520, 480)) # hide
ax = Axis(fig[1, 1]; aspect = DataAspect()) # hide
segments = [Point2f(data[:, i]) => Point2f(data[:, j]) for (i, j) in pairs] # hide
linesegments!(ax, segments; color = (COLORS[1], 0.8), linewidth = 1.5) # hide
scatter!(ax, data[1, :], data[2, :]; color = :black, markersize = 5) # hide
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
