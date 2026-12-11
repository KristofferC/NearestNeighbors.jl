"""
    HyperSphere{N,T}

Bounding sphere used by `BallTree` nodes to represent their spatial region.

# Fields
- `center::SVector{N,T}`: The center point of the sphere in N-dimensional space
- `r::T`: The radius of the sphere in the same units as the input data

A point `p` is inside the sphere if `distance(p, center) <= r` using the tree's metric.

# Example
```julia
tree = BallTree(data)
root = treeroot(tree)
region = treeregion(root)  # Returns a HyperSphere

# Access center and radius
println("Center: ", region.center)
println("Radius: ", region.r)
println("Dimension: ", length(region.center))
```
"""
struct HyperSphere{N,T}
    center::SVector{N,T}
    r::T
end

HyperSphere(center::SVector{N,T1}, r) where {N, T1} = HyperSphere(center, convert(T1, r))
HyperSphere(center::AbstractVector, r) = HyperSphere(SVector{length(center)}(center), r)

@inline function intersects(m::Metric,
                            s1::HyperSphere{N},
                            s2::HyperSphere{N}) where {N}
    d = evaluate(m, s1.center, s2.center)
    return d, d <= s1.r + s2.r
end

@inline function intersects(m::MinkowskiMetric,
                            s1::HyperSphere{N},
                            s2::HyperSphere{N}) where {N}
    d = evaluate_maybe_end(m, s1.center, s2.center, false)
    return d, d <= eval_pow(m, s1.r + s2.r)
end

@inline function encloses_fast(d, m::Metric,
                          s1::HyperSphere{N},
                          s2::HyperSphere{N}) where {N}
     if s1.r > s2.r
        return false
    else
        return d + s1.r <= s2.r
    end
end

@inline function encloses_fast(d, m::MinkowskiMetric,
                          s1::HyperSphere{N},
                          s2::HyperSphere{N}) where {N}
    if s1.r > s2.r
        return false
    else
        return d <= eval_pow(m, s2.r - s1.r)
    end
end

# Computes a bounding sphere for a set of points
function create_bsphere(data::AbstractVector{V}, metric::Metric, indices::Vector{Int}, range) where {V}
    T = get_T(eltype(V))
    # Compute the center from the finite points only: points at infinity would
    # poison the centroid with NaNs (Inf - Inf) and silently corrupt pruning
    # (issue #78). They still contribute an infinite radius below, which keeps
    # the sphere valid and merely disables pruning for this subtree.
    acc = zero(SVector{length(V), T})
    n_finite = 0
    for i in range
        p = data[indices[i]]
        if all(isfinite, p)
            acc += p
            n_finite += 1
        end
    end
    center = n_finite == 0 ? acc : acc * (one(T) / n_finite)
    # float: metrics like Hamming return integer distances which have no eps
    r = float(max_distance(metric, data, indices, range, center))
    if isfinite(r) # eps(Inf) is NaN
        r += eps(r)
    end
    return HyperSphere(center, r)
end

# Largest distance from `center` to the points in `range`
max_distance(metric::Metric, data, indices, range, center) =
    maximum(evaluate(metric, data[indices[i]], center) for i in range)

# The final step of these metrics (e.g. the square root) is monotonic, so it
# only has to be applied to the largest value.
max_distance(metric::MinkowskiMetric, data, indices, range, center) =
    eval_end(metric, maximum(evaluate_maybe_end(metric, data[indices[i]], center, false) for i in range))

# Smallest possible distance to a point inside `sphere`, given the distance to its center
@inline function distance_to_sphere(center_dist, sphere::HyperSphere)
    dist = center_dist - sphere.r
    return max(zero(eltype(dist)), dist)
end

@inline function get_min_max_distance(m::Metric, s1::HyperSphere, s2::HyperSphere)
    dist = evaluate(m, s1.center, s2.center)
    min_d = max(zero(dist), dist - (s1.r + s2.r))
    max_d = dist + s1.r + s2.r
    return min_d, max_d
end
