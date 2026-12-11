# Nearest neighbor searches

A k-nearest neighbor (kNN) search finds the `k` points in the tree that are
closest to a query point.

```julia
knn(tree, points, k) -> idxs, dists
nn(tree, points) -> idx, dist
```

```@repl knn
import Random; Random.seed!(5) # hide
using NearestNeighbors
data = rand(2, 200);
tree = KDTree(data);
idxs, dists = knn(tree, [0.5, 0.5], 4)
```

`idxs` holds the indices of the neighbors in `data` and `dists` the distances
to them, sorted with the closest neighbor first.

[`nn`](@ref) is a shorthand for a single neighbor, and returns the index and
distance directly instead of in vectors:

```@repl knn
nn(tree, [0.5, 0.5])
```

## Many query points

Several points can be queried at once, given in the same formats as the data
of a tree: the columns of a matrix or a vector of points. The result then has
one entry per query point. The entries are views into a single array holding
the results of all points one after the other (a `VectorOfVectors` from
[ArraysOfArrays.jl](https://github.com/JuliaArrays/ArraysOfArrays.jl)), which
avoids allocating a vector for every point. Use `collect` on an entry for a
`Vector` of its own.

```@repl knn
queries = rand(2, 3);
idxs, dists = knn(tree, queries, 2);
idxs
dists
nn(tree, queries)
```

With many query points the searches run on multiple threads, if Julia was
started with more than one (`julia --threads=N`). Pass `parallel = false` to
turn that off. The same holds for [`allknn`](@ref), [`allnn`](@ref) and the
range searches.

## Limiting the distance

With `maxdist`, only neighbors closer than that distance are returned, so the
result can have fewer than `k` entries:

```@repl knn
knn(tree, [0.5, 0.5], 5; maxdist = 0.05)
```

This is faster than searching for all `k` neighbors and discarding those too
far away, since the search never looks beyond `maxdist`.

## Searching a subset of the points

A [`FilteredTree`](@ref) is a view of a tree that only contains the points
whose index satisfies a predicate. Searching it finds the nearest neighbors
among those points. For example, to only search among the points with an even
index:

```@repl knn
evens = FilteredTree(iseven, tree);
knn(evens, [0.5, 0.5], 4)
```

Nothing is copied or rebuilt, so a `FilteredTree` is cheap enough to create for
every query. This is how to find the neighbors of a point that is itself in
the tree, without getting the point back as its own nearest neighbor:

```@repl knn
knn(FilteredTree(!=(7), tree), data[:, 7], 3)
```

A `FilteredTree` works with the range searches as well. See
[Recipes](recipes.md) for more uses.

## Neighbors of the points in the tree

[`allknn`](@ref) finds the `k` nearest neighbors of every point stored in the
tree, not counting the point itself. [`allnn`](@ref) does the same for a
single neighbor. Neither of them accepts a `FilteredTree`.

```@repl knn
idxs, dists = allknn(tree, 3);
idxs[1]   # the three nearest neighbors of point 1
```

Drawing a line from every point to its three nearest neighbors gives the kNN
graph of the data:

```@raw html
<details><summary>Code for the figure</summary>
```
```@example knn
using CairoMakie

fig = Figure(size = (520, 480))
ax = Axis(fig[1, 1]; aspect = DataAspect())
segments = [Point2f(data[:, i]) => Point2f(data[:, j]) for i in axes(data, 2) for j in idxs[i]]
linesegments!(ax, segments; color = (:steelblue, 0.6))
scatter!(ax, data[1, :], data[2, :]; color = :black, markersize = 5)
nothing # hide
```
```@raw html
</details>
```

```@example knn
fig # hide
```

## Reusing the output

[`knn!`](@ref) writes the result for a single query point into existing
vectors, which avoids allocating in a loop. It also lets the element types of
the result be chosen:

```@repl knn
idxs = zeros(Int32, 4); dists = zeros(Float32, 4);
knn!(idxs, dists, tree, [0.5, 0.5], 4);
idxs
```
