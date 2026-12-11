# Periodic boundaries

A `PeriodicTree` wraps a `KDTree`, `BallTree` or `BruteTree` and makes searches
treat the domain as periodic: a point close to one edge of the box is also
close to the points at the opposite edge.

```julia
PeriodicTree(tree, bounds_min, bounds_max)
```

* `tree`: an existing tree built from your data.
* `bounds_min`, `bounds_max`: the corners of the periodic box. Every point in
  the tree must lie inside it. Use `Inf` in `bounds_max` for a dimension that
  is not periodic.

The box can also be given as a [`HyperRectangle`](@ref), as for
[range searches in a box](@ref "Searching in a box"):
`PeriodicTree(tree, HyperRectangle(bounds_min, bounds_max))`.

The wrapped tree supports the same queries as any other tree, except range
searches in a box and `inrange_pairs`.

```@repl periodic
import Random; Random.seed!(3) # hide
using NearestNeighbors
data = rand(2, 150);
ptree = PeriodicTree(KDTree(data), [0.0, 0.0], [1.0, 1.0]);
point = [0.04, 0.95];   # close to the top left corner
idxs = inrange(ptree, point, 0.15)
```

The search disc is cut by two edges of the box, and the parts that fall
outside come back in on the opposite sides, so points in all four corners are
found:

```@example periodic
using CairoMakie, Main.DocFigures # hide
fig = Figure(size = (520, 480)) # hide
ax = Axis(fig[1, 1]; aspect = DataAspect(), limits = (0, 1, 0, 1)) # hide
scatter!(ax, data[1, :], data[2, :]; color = (:gray, 0.7), markersize = 6) # hide
for dx in -1:1, dy in -1:1 # hide
    c = Point2f(point[1] + dx, point[2] + dy) # hide
    poly!(ax, Circle(c, 0.15f0); color = (COLORS[2], 0.12), strokecolor = COLORS[2], strokewidth = 1.5) # hide
end # hide
scatter!(ax, data[1, idxs], data[2, idxs]; color = COLORS[2], markersize = 9, label = "in range") # hide
scatter!(ax, [point[1]], [point[2]]; color = :black, marker = :xcross, markersize = 12, label = "query point") # hide
axislegend(ax; position = :cc) # hide
fig # hide
```

## Mixed periodic and non-periodic dimensions

Here the domain is periodic in x with period 10 and unbounded in y:

```@repl periodic
using StaticArrays
data = [SVector(1.0, 2.0), SVector(9.0, 8.0)];
ptree = PeriodicTree(KDTree(data), [0.0, 0.0], [10.0, Inf]);
idxs, dists = knn(ptree, [9.5, 2.0], 1)
```

The nearest point is `data[1]`, at a wrapped distance of 1.5 in x instead of
8.5.
