# Recipes

Short solutions to problems that come up often.

## Excluding points from a search

A [`FilteredTree`](@ref) restricts a search to the points whose index
satisfies a predicate. It is a view of the tree, so creating one is free.

```@repl recipes
import Random; Random.seed!(8) # hide
using NearestNeighbors
data = rand(2, 100);
tree = KDTree(data);
visited = Set([3, 34, 42]);
knn(FilteredTree(!in(visited), tree), data[:, 3], 2)
```

A common case is finding the neighbors of a point that is itself in the tree.
[`allknn`](@ref) does this for all points at once. For a single point, filter
out its own index:

```@repl recipes
knn(FilteredTree(!=(3), tree), data[:, 3], 2)
```

## Points between two radii

To find the points in a shell around a point, search with the outer radius
and keep the points that are beyond the inner one, using the form of
[`inrange`](@ref) that takes a function:

```@repl recipes
shell = Int[];
inrange(tree, [0.5, 0.5], 0.2) do i, d
    d >= 0.15 && push!(shell, i)
end
shell
```

## Neighbors among the earlier points only

Some algorithms (for example Vecchia approximations of Gaussian processes)
need, for every point `j`, its nearest neighbors among the points `1:j-1`.
Trees are static, but this does not require building one tree per point: build
a single tree and filter out the points that come later.

```@repl recipes
earlier = [knn(FilteredTree(<(j), tree), data[:, j], 3)[1] for j in axes(data, 2)];
earlier[1:5]
```

The first points have fewer than three earlier points, so they get fewer
neighbors.

## Threading queries

Queries only read from the tree, so any number of them can run at the same
time. The functions taking many query points run on a single thread, but it is
easy to split the work up yourself:

```@example recipes
queries = rand(2, 1000)
idxs = Vector{Vector{Int}}(undef, size(queries, 2))
Threads.@threads for i in axes(queries, 2)
    idxs[i] = inrange(tree, view(queries, :, i), 0.1)
end
nothing # hide
```

The same works for the neighbors of the points in the tree, with a
`FilteredTree` to exclude each point from its own result:

```@example recipes
neighbors = Vector{Vector{Int}}(undef, size(data, 2))
Threads.@threads for i in axes(data, 2)
    neighbors[i] = knn(FilteredTree(!=(i), tree), view(data, :, i), 3)[1]
end
nothing # hide
```

## Points in a box

`inrange` searches in a ball. Other shapes can be searched by walking the tree
with the [traversal API](traversal.md) and leaving out the nodes whose region
does not overlap the shape. For an axis-aligned box with corners `lo` and `hi`:

```@example recipes
using AbstractTrees: children

function inbox(tree::KDTree, lo, hi)
    idxs = Int[]
    function visit(node)
        region = treeregion(node)
        # nothing to find below a node that does not overlap the box
        (any(region.maxes .< lo) || any(region.mins .> hi)) && return
        if isempty(children(node))
            for (i, p) in zip(leaf_point_indices(node), leafpoints(node))
                all(lo .<= p .<= hi) && push!(idxs, i)
            end
        else
            foreach(visit, children(node))
        end
    end
    visit(treeroot(tree))
    return idxs
end
nothing # hide
```

```@repl recipes
lo, hi = [0.2, 0.3], [0.7, 0.5];
idxs = inbox(tree, lo, hi);
sort(idxs) == findall(p -> all(lo .<= p .<= hi), eachcol(data))
```

```@example recipes
using CairoMakie, Main.DocFigures # hide
fig = Figure(size = (520, 480)) # hide
ax = Axis(fig[1, 1]; aspect = DataAspect()) # hide
poly!(ax, Rect2f(Point2f(lo), Vec2f(hi .- lo)); color = (COLORS[2], 0.12), strokecolor = COLORS[2], strokewidth = 1.5) # hide
scatter!(ax, data[1, :], data[2, :]; color = (:gray, 0.7), markersize = 6) # hide
scatter!(ax, data[1, idxs], data[2, idxs]; color = COLORS[2], markersize = 9) # hide
fig # hide
```

For a box with equal sides, `inrange` with the `Chebyshev` metric gives the
same result directly.

## Data that does not fit in memory

A tree normally keeps its own, reordered copy of the points. With
`reorder = false` and the points given as a vector, the tree uses that vector
as it is, without copying. The vector can then be memory mapped from a file:

```@repl recipes
using Mmap, StaticArrays
path, io = mktemp();
points = Mmap.mmap(io, Vector{SVector{3, Float32}}, 10^5);
points .= rand(SVector{3, Float32}, 10^5);   # fill in some data
tree = KDTree(points; reorder = false);
nn(tree, [0.5, 0.5, 0.5])
close(io); rm(path) # hide
```

Queries are slower without reordering, since the points of a leaf are then
spread out in memory.
