# NearestNeighbors.jl

NearestNeighbors.jl is a Julia package for nearest neighbor searches: finding
the `k` points closest to a query point, or all points within a given distance
of it.

## Installation

```julia
using Pkg
Pkg.add("NearestNeighbors")
```

## Quick start

Build a tree from the data once, then query it as many times as needed:

```@repl quick
import Random; Random.seed!(4) # hide
using NearestNeighbors
data = rand(2, 300);   # 300 points in 2D, one point per column
tree = KDTree(data)
point = [0.5, 0.5];
idxs, dists = knn(tree, point, 8);   # the 8 nearest neighbors
idxs
dists
```

`idxs` are the indices of the neighbors in `data` and `dists` the distances to
them. Plotting the points, the query point and the neighbors found:

```@example quick
using CairoMakie, Main.DocFigures # hide
fig = Figure(size = (520, 480)) # hide
ax = Axis(fig[1, 1]; aspect = DataAspect(), limits = (0, 1, 0, 1)) # hide
scatter!(ax, data[1, :], data[2, :]; color = (:gray, 0.6), markersize = 6) # hide
poly!(ax, Circle(Point2f(point), Float32(maximum(dists))); color = (COLORS[2], 0.12), strokecolor = COLORS[2], strokewidth = 1.5) # hide
scatter!(ax, data[1, idxs], data[2, idxs]; color = COLORS[2], markersize = 9, label = "8 nearest neighbors") # hide
scatter!(ax, [point[1]], [point[2]]; color = :black, marker = :xcross, markersize = 12, label = "query point") # hide
axislegend(ax; position = :rt) # hide
fig # hide
```

To find every point within a radius instead, use `inrange`:

```@repl quick
inrange(tree, point, 0.1)
```

## Where to go next

- [Building trees](trees.md): the tree types, supported data formats and options.
- [Nearest neighbor searches](knn.md) and [Range searches](inrange.md): the queries.
- [Metrics](metrics.md): supported and custom distance measures.
- [Periodic boundaries](periodic.md): searches in periodic domains.
- [Tree traversal](traversal.md): walking the nodes of a tree.
- [Recipes](recipes.md): searching subsets of the points, threading, memory-mapped data.
- [API reference](api.md): all docstrings.
- [Upgrading to 1.0](migration.md): changes to make in code written for 0.4.
