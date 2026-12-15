# Changelog

## 1.1.0

### New features

- Points can be given as tuples of numbers, both the data of a tree
  (`KDTree([(0.0, 1.0), (2.0, 3.0)])`) and the query points
  (`knn(tree, (0.5, 0.5), 1)`). They are converted to `SVector`s.

## 1.0.0

Changes to make in code written for 0.4 are described in
[Upgrading to 1.0](https://kristofferc.github.io/NearestNeighbors.jl/stable/migration/).

### Breaking

- The `sortres` argument is removed. `knn`, `knn!` and `allknn` always sort
  the neighbors by distance (it used to default to unsorted). Range searches
  return their result unsorted.
- The `skip` argument is removed, use a `FilteredTree` instead. `allknn` and
  `allnn` do not support a `FilteredTree`.
- `knn`, `allknn` and `inrange` with several query points return a
  `VectorOfVectors`, whose elements are views into a single array, instead of
  a `Vector` of `Vector`s.
- `DataFreeTree`, `injectdata` and the `storedata` and `reorderbuffer` keyword
  arguments of the tree constructors are removed.
- kNN searches return neighbors at an infinite distance. Points at a `NaN`
  distance are left out. If fewer than `k` points qualify, the result is
  shorter instead of containing invalid entries, and `knn!` shrinks its output
  vectors (it used to only do that with `skip`).
- StaticArrays 1 is required.

### New features

- `FilteredTree(keep, tree)` restricts the searches to the points whose index
  satisfies `keep`.
- `inrange(f, tree, point, radius)` calls `f(i, d)` for every point in range
  instead of collecting the indices.
- `inrange`, `inrange!` and `inrangecount` search in an axis-aligned box given
  as a `HyperRectangle`.
- `knn`, `knn!` and `allknn` take a `maxdist` keyword argument to only find
  neighbors closer than it.
- Searches with several query points, `allknn` and `allnn` run on multiple
  threads, controlled by the `parallel` keyword argument.
- A `PeriodicTree` can take its box as a `HyperRectangle`.
- `KDTree!`, `BallTree!` and `BruteTree!` accept the points as a matrix.
- `leafpoints` returns an `AbstractVector`.
- A manual, built with Documenter.

### Improvements and fixes

- Building a `KDTree` is about 3x faster and a `BallTree` about 2x faster.
  kNN and range searches are faster as well.
- The spheres of the inner nodes of a `BallTree` are computed from their
  points. They used to be derived from the spheres of the children, which
  could leave points outside of them due to rounding and give wrong results.
- Better errors for unsupported metrics, point types and tree combinations.
