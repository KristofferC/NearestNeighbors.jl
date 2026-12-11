# Nearest neighbor searches

A k-nearest neighbor (kNN) search finds the `k` points in the tree that are
closest to a query point.

```julia
knn(tree, points, k; skip = Returns(false)) -> idxs, dists
nn(tree, points; skip = Returns(false)) -> idx, dist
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
one entry per query point.

```@repl knn
queries = rand(2, 3);
idxs, dists = knn(tree, queries, 2);
idxs
dists
nn(tree, queries)
```

## Skipping points

`skip` is a predicate on the index of a point. Points for which it returns
`true` are ignored by the search. For example, to only search among the points
with an even index:

```@repl knn
knn(tree, [0.5, 0.5], 4; skip = isodd)
```

See [Recipes](recipes.md) for more uses.

## Neighbors of the points in the tree

[`allknn`](@ref) finds the `k` nearest neighbors of every point stored in the
tree, not counting the point itself. [`allnn`](@ref) does the same for a
single neighbor.

```@repl knn
idxs, dists = allknn(tree, 3);
idxs[1]   # the three nearest neighbors of point 1
```

Drawing a line from every point to its three nearest neighbors gives the kNN
graph of the data:

```@example knn
using CairoMakie, Main.DocFigures # hide
fig = Figure(size = (520, 480)) # hide
ax = Axis(fig[1, 1]; aspect = DataAspect()) # hide
segments = [Point2f(data[:, i]) => Point2f(data[:, j]) for i in axes(data, 2) for j in idxs[i]] # hide
linesegments!(ax, segments; color = (COLORS[1], 0.6), linewidth = 1) # hide
scatter!(ax, data[1, :], data[2, :]; color = :black, markersize = 5) # hide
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
