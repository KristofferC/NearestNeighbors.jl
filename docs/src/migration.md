# Upgrading to 1.0

NearestNeighbors 1.0 reworks the search functions, so code written for 0.4 may
need changes. This page goes through them, roughly from most to least likely
to matter. See the
[changelog](https://github.com/KristofferC/NearestNeighbors.jl/blob/master/CHANGELOG.md)
for everything that is new.

## kNN results are always sorted

`knn`, `knn!` and `allknn` used to take an optional positional `sortres`
argument, which defaulted to `false`. The neighbors are now always sorted by
distance, closest first, and the argument is gone:

```julia
# 0.4
idxs, dists = knn(tree, point, k, true)
# 1.0
idxs, dists = knn(tree, point, k)
```

## Range search results are not sorted

`inrange`, `inrange!` and `inrange_pairs` also lost their `sortres` argument.
They return the result in no particular order, as before by default. Sort it
afterwards if needed:

```julia
# 0.4
idxs = inrange(tree, point, r, true)
# 1.0
idxs = sort!(inrange(tree, point, r))
```

For several query points, `foreach(sort!, idxs)` sorts the result of every
point in place.

## `skip` is replaced by `FilteredTree`

The search functions used to take a `skip` function as the last positional
argument, to leave out the points whose index it returned `true` for. Wrap the
tree in a [`FilteredTree`](@ref) instead. It takes a function that returns
`true` for the points to *keep*, so negate the old `skip` function:

```julia
# 0.4
idxs, dists = knn(tree, point, k, true, i -> i in visited)
n = inrangecount(tree, point, r, i -> i in visited)
# 1.0
idxs, dists = knn(FilteredTree(!in(visited), tree), point, k)
n = inrangecount(FilteredTree(!in(visited), tree), point, r)
```

A `FilteredTree` is a lightweight view, cheap to create for every query.

`allknn` and `allnn` do not support a `FilteredTree`, since it is not clear
what they should return for the points that are filtered out. Call `knn` or
`nn` for each point instead, with a filter that also leaves out the point
itself:

```julia
# 0.4
idxs, dists = allknn(tree, k, true, skip)
# 1.0
results = [knn(FilteredTree(i -> i != j && !skip(i), tree), data[:, j], k) for j in axes(data, 2)]
```

## Results for several query points

`knn`, `allknn` and `inrange` with several query points (the columns of a
matrix or a vector of points) used to return a `Vector` of `Vector`s. They now
return a [`NearestNeighbors.VectorOfVectors`](@ref), which stores the results
of all points in a single array. Indexing and iterating work as before, but the
elements are views, so they cannot be resized (no `push!` or `append!`), and
the result itself cannot be modified (no `idxs[1] = ...` or `sort!(idxs)`). Use
`collect` on an element for a `Vector` of its own, or `collect.(idxs)` for the
old `Vector{Vector{Int}}`.

These queries also run on multiple threads now when Julia has more than one.
Pass `parallel = false` to turn that off, for example when the queries are
already made from several threads.

## `DataFreeTree` is removed

`DataFreeTree`, `injectdata` and the `storedata` and `reorderbuffer` keyword
arguments of the tree constructors are gone. They let a tree be built without
a reference to the data, which was attached again later, for example as a
memory mapped array. Detaching the data is no longer possible, but a `KDTree`
or `BallTree` built from a vector of points with `reorder = false` uses the
vector as it is, without copying, so the vector can be memory mapped (see
[Recipes](@ref "Data that does not fit in memory")).

## Neighbors at an infinite distance

A kNN search used to never return points at an infinite distance from the
query point. They are now returned like any other neighbor, while points at a
`NaN` distance are left out. If fewer than `k` points qualify (or with
`maxdist`), the result is shorter, where it used to contain invalid entries
unless `skip` was given. `knn!` then shrinks its output vectors, and throws an
`ArgumentError` if they cannot be resized. `nn` and `allnn` throw an
`ArgumentError` if no point qualifies.
