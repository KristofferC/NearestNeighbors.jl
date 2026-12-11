# Metrics

Distances are measured with a metric from
[Distances.jl](https://github.com/JuliaStats/Distances.jl), given as the second
argument when building a tree. The default is `Euclidean()`.

```@repl metrics
import Random; Random.seed!(7) # hide
using NearestNeighbors
data = rand(2, 100);
tree = KDTree(data, Chebyshev());
knn(tree, [0.5, 0.5], 3)
```

NearestNeighbors re-exports the most common metrics: `Euclidean`, `Chebyshev`,
`Cityblock`, `Minkowski`, `Hamming` and the weighted `WeightedEuclidean`,
`WeightedCityblock` and `WeightedMinkowski`. For others, load Distances.jl.

| Tree        | Supported metrics                                                              |
|:------------|:-------------------------------------------------------------------------------|
| `KDTree`    | `Euclidean`, `Chebyshev`, `Cityblock`, `Minkowski` and their weighted variants |
| `BallTree`  | any `Metric`                                                                   |
| `BruteTree` | any `PreMetric`                                                                |

## Custom metrics

To use your own distance with a `BallTree` or `BruteTree`, define a subtype of
`Metric` from Distances.jl and make it callable on two points:

```@repl metrics
using Distances: Metric
struct Periodic1D <: Metric   # distance on a circle with circumference 1
end
(::Periodic1D)(a, b) = (d = abs(a[1] - b[1]) % 1; min(d, 1 - d))
tree = BruteTree([0.1 0.5 0.95], Periodic1D());
knn(tree, [0.0], 2)
```

## Requirements of a `BallTree`

A `BallTree` leaves out parts of the tree during a search based on the
triangle inequality, so the metric has to satisfy it for the results to be
correct. That is what distinguishes a `Metric` from a `PreMetric` in
Distances.jl.

The center of each sphere is the mean of the points inside it, which is in
general not one of the data points. The metric must therefore make sense for
such points. `Hamming`, for example, counts the coordinates that differ. With
data that only takes a few discrete values, the mean differs from every point
in almost every coordinate, so the spheres become as large as they can be
and the search has to look at every point. The results are still correct, but
a `BruteTree` is the better choice for such data.
