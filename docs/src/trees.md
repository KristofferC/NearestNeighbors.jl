# Building trees

All searches go through a tree that is built once from the data. There are four
types:

* [`KDTree`](@ref): recursively splits the points with axis-aligned
  hyperplanes. Usually the fastest tree, but it does not support metrics
  other than the Minkowski ones.
* [`BallTree`](@ref): recursively groups the points into hyperspheres. Works
  with any metric.
* [`BruteTree`](@ref): not a tree at all, it checks every point. Useful as a
  baseline and for small data sets.
* [`PeriodicTree`](@ref): wraps one of the above for searches in a periodic
  domain, see [Periodic boundaries](periodic.md).

The first three are constructed in the same way, from the points and
optionally a metric and some keyword options:

```julia
KDTree(data, metric; leafsize, reorder, parallel)
BallTree(data, metric; leafsize, reorder, parallel)
BruteTree(data, metric)
```

The sections on [Data](@ref), [Metrics](@ref trees-metrics) and [Options](@ref) below go
through the arguments. As a first example, here are a `KDTree` and a `BallTree`
built from the same 400 random points in 2D:

```@repl trees
import Random; Random.seed!(1) # hide
using NearestNeighbors
data = randn(2, 400);
kdtree = KDTree(data)
balltree = BallTree(data)
```

The figure below shows the leaves of these two trees. Each leaf holds at most
`leafsize` points, drawn in one color together with the region of the leaf: a
box for the `KDTree` and a sphere for the `BallTree`.

```@example trees
using CairoMakie, Main.DocFigures # hide
fig = Figure(size = (820, 420)) # hide
ax1 = Axis(fig[1, 1]; aspect = DataAspect(), title = "KDTree") # hide
ax2 = Axis(fig[1, 2]; aspect = DataAspect(), title = "BallTree") # hide
leafplot!(ax1, kdtree) # hide
leafplot!(ax2, balltree) # hide
linkaxes!(ax1, ax2) # hide
fig # hide
```

A search only has to look inside the leaves whose region can contain a
result, which is what makes it fast. The boxes of a `KDTree` tile space without
overlap, while the spheres of a `BallTree` can overlap.

The `KDTree` gets its boxes by splitting the data in two, over and over. Here
are the first four levels:

```@example trees
fig = Figure(size = (820, 240)) # hide
for depth in 0:3 # hide
    ax = Axis(fig[1, depth + 1]; aspect = DataAspect(), title = "depth $depth") # hide
    hidedecorations!(ax) # hide
    scatter!(ax, data[1, :], data[2, :]; color = (:gray, 0.6), markersize = 3) # hide
    depthplot!(ax, kdtree, depth) # hide
end # hide
fig # hide
```

## Data

The points can be given as either

* a matrix of size `nd × np`, with one point per column, where `nd` is the
  dimension and `np` the number of points, or
* a vector of points of fixed dimension, i.e. a `Vector{V}` where `V` is an
  `AbstractVector` type for which `length(V)` is defined, such as
  `SVector{3, Float64}` from StaticArrays.jl. A `BruteTree` also accepts
  points like `Vector{Float64}`.

A vector of tuples of numbers, like `[(0.0, 0.0), (1.0, 0.0)]`, also works.
The tuples are converted to `SVector`s, which is what the tree then stores.
Query points and the corners of a `HyperRectangle` can be tuples as well.

```@repl trees
using StaticArrays
points = [SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 2.0)];
KDTree(points)
```

Trees are static: points cannot be added or removed after construction. The
package is also not suited for very high dimensional data, where both
compilation and queries become slow.

## [Metrics](@id trees-metrics)

The metric is the second argument and defaults to `Euclidean()`. Metrics come
from [Distances.jl](https://github.com/JuliaStats/Distances.jl), and the most
common ones are re-exported. `KDTree` supports `Euclidean`, `Chebyshev`,
`Cityblock` and `Minkowski`, while `BallTree` and `BruteTree` also accept other
metrics, including your own. See [Metrics](metrics.md) for the details.

```@repl trees
BallTree(data, Minkowski(3.5))
```

## Options

* `leafsize` (default 25): the number of points at which to stop splitting. A
  small leaf size means more tree traversal, a large one means more distance
  evaluations per visited leaf.
* `reorder` (default `true`): rearrange the points during construction so that
  points in the same leaf are stored next to each other. This speeds up
  queries but makes a copy of the data.
* `parallel` (default `true`): build the tree with multiple
  threads. Start Julia with `julia --threads=N` to make use of it.

```@repl trees
KDTree(data; leafsize = 10, reorder = false, parallel = false)
```

## Which tree to use

Use a `KDTree` if the metric allows it, and a `BallTree` for other metrics.
With the same metric a `KDTree` is nearly always the faster of the two. The
exception is data in a high-dimensional space (tens of dimensions or more)
that lies close to a much lower-dimensional surface not aligned with the
axes, where a `BallTree` can be several times faster. A
`BruteTree` has nothing to build and is the best choice for a small number of
points, and in high dimensions where the trees can no longer rule out much of
the data.

The figure shows the time to find the 10 nearest neighbors of a point among
100 000 uniformly random points with the `Euclidean` metric, on one thread.
Uniform data is the hardest case for the trees. Real data often has more
structure than its number of dimensions suggests, which moves the point where
brute force wins further to the right.

```@example trees
rows = [split(line, ',') for line in readlines(joinpath(@__DIR__, "assets", "tree_timings.csv"))[2:end]] # hide
fig = Figure(size = (820, 340)) # hide
ax1 = Axis(fig[1, 1]; xlabel = "dimension", ylabel = "time per query (μs)", yscale = log10, title = "10 nearest neighbors") # hide
ax2 = Axis(fig[1, 2]; xlabel = "dimension", ylabel = "time (ms)", yscale = log10, title = "building the tree") # hide
for (i, name) in enumerate(("KDTree", "BallTree", "BruteTree")) # hide
    sel = filter(r -> r[1] == name, rows) # hide
    dims = parse.(Int, getindex.(sel, 2)) # hide
    scatterlines!(ax1, dims, parse.(Float64, getindex.(sel, 4)); color = COLORS[i], label = name) # hide
    scatterlines!(ax2, dims, parse.(Float64, getindex.(sel, 3)); color = COLORS[i], label = name) # hide
end # hide
axislegend(ax1; position = :rb) # hide
fig # hide
```

The numbers come from `docs/benchmarks/tree_timings.jl` and depend on the
machine, but the picture is the same elsewhere.

## Rebuilding a tree

When a tree is rebuilt over and over from updated points, for example in every
step of a simulation, the mutating constructors [`KDTree!`](@ref),
[`BallTree!`](@ref) and [`BruteTree!`](@ref) recycle the storage of the
previous tree instead of allocating a new one:

```@example trees
points = [SVector{2}(randn(2)) for _ in 1:1000]
tree = KDTree(points)

points .+= Ref(SVector(0.1, 0.0))   # the points move
tree = KDTree!(tree, points)        # rebuild, reusing the storage of the old tree
nothing # hide
```

The old tree is invalidated by the call and using it afterwards throws an
error. The new points must have the same dimension and element type as those
of the old tree, and must not alias the old tree's internal storage. A vector
of points avoids the copy that a matrix needs.
