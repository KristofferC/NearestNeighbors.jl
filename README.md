# NearestNeighbors.jl

[![Docs (stable)](https://img.shields.io/badge/docs-stable-blue.svg)](https://kristofferc.github.io/NearestNeighbors.jl/stable)
[![Docs (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://kristofferc.github.io/NearestNeighbors.jl/dev)
[![Build Status](https://github.com/KristofferC/NearestNeighbors.jl/workflows/CI/badge.svg)](https://github.com/KristofferC/NearestNeighbors.jl/actions?query=workflows/CI)
[![codecov.io](https://codecov.io/github/KristofferC/NearestNeighbors.jl/coverage.svg?branch=master)](https://codecov.io/github/KristofferC/NearestNeighbors.jl?branch=master)
[![DOI](https://zenodo.org/badge/45321556.svg)](https://zenodo.org/badge/latestdoi/45321556)

`NearestNeighbors.jl` is a Julia package for nearest neighbor searches: finding
the `k` points closest to a query point, or all points within a given distance
of it.

## Installation

```julia
using Pkg
Pkg.add("NearestNeighbors")
```

## Quick start

```julia
using NearestNeighbors

data = rand(3, 10^4)                     # 10^4 points in 3D, one point per column
tree = KDTree(data)                      # or BallTree(data), BruteTree(data)

point = rand(3)
idxs, dists = knn(tree, point, 5)        # the 5 nearest neighbors, closest first
idxs = inrange(tree, point, 0.1)         # all points within a distance of 0.1
```

## Features

* `KDTree`, `BallTree` and brute force searches, with metrics from
  [Distances.jl](https://github.com/JuliaStats/Distances.jl) or your own.
* k-nearest neighbor searches (`knn`, `nn`) and range searches (`inrange`,
  `inrangecount`), for one or many query points.
* Searches among the points of the tree itself (`allknn`, `allnn`,
  `inrange_pairs`).
* Periodic boundary conditions with `PeriodicTree`, and searches in a subset of
  the points with `FilteredTree`.
* Multithreaded tree construction.
* An API for walking the nodes of a tree.

See the [documentation](https://kristofferc.github.io/NearestNeighbors.jl/stable)
for the manual and the API reference. Version 1.0 changed the API, see
[Upgrading to 1.0](https://kristofferc.github.io/NearestNeighbors.jl/stable/migration/)
and the [changelog](CHANGELOG.md). The `examples` folder has a Barnes–Hut
simulation built on the tree traversal API.
