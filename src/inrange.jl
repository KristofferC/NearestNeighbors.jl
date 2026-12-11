check_radius(r) = r < zero(r) && throw(ArgumentError("the query radius r must be ≧ 0"))

"""
    inrange(tree::NNTree, points, radius; parallel) -> indices

Find all the points in the tree which are closer than `radius` to `points`.
The indices are returned in no particular order.

# Arguments
- `tree`: The tree instance
- `points`: Query point(s) - can be a vector (single point), matrix (multiple points), or vector of vectors
- `radius`: Search radius
- `parallel`: Run the queries for several points on multiple threads. Default:
  `Threads.nthreads() > 1`

# Returns
- `indices`: Vector of indices of points within the radius

See also: `inrange!`, `inrangecount`, `inrange_pairs`.
"""
@inline inrange(tree::NNTree, points::AbstractVecOrMat, radius::Number; parallel::Bool = default_parallel()) =
    inrange_impl(base_tree(tree), points, radius, false, skip_predicate(tree), parallel)

function inrange_impl(tree::NNTree,
                      points::AbstractVector{T},
                      radius::Number,
                      sortres::Bool,
                      skip::F,
                      parallel::Bool = false) where {T <: AbstractVector, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_radius(radius)

    idxs = Vector{Vector{Int}}(undef, length(points))
    foreach_chunk(length(points), parallel) do range
        buffer = Int[]
        for i in range
            idxs[i] = inrange_point_copy!(buffer, tree, points[i], radius, sortres, skip)
        end
    end
    return idxs
end

# Collect the result for a point in `buffer`, which is reused between the
# points of a batched query, and return a copy of it. This allocates each
# result once at its final size instead of growing it one index at a time.
@inline function inrange_point_copy!(buffer::Vector{Int}, tree, point, radius, sortres, skip::F) where {F}
    empty!(buffer)
    inrange_point!(tree, point, radius, sortres, buffer, skip)
    return copy(buffer)
end

inrange_point!(tree, point, radius, sortres, idx, skip::F) where {F} = _inrange_point!(tree, point, radius, sortres, idx, skip)

function _inrange_point!(tree, point, radius, sortres, idx, skip::F) where {F}
    count = _inrange(tree, point, radius, idx, skip)
    if idx !== nothing
        inner_tree = get_tree(tree)
        if inner_tree.reordered
            @inbounds for j in 1:length(idx)
                idx[j] = inner_tree.indices[idx[j]]
            end
        end
        sortres && sort!(idx)
    end
    return count
end

"""
    inrange(f, tree::NNTree, point, radius)

Call `f(i, d)` for every point in the tree which is closer than `radius` to
`point`, where `i` is the index of the point and `d` its distance to `point`.
The points come in no particular order. Returns `nothing`.

This computes something from the points in range without storing them, and is
convenient with `do` syntax.

# Examples
```julia
# The sum of the weights of the points within 0.1 of `point`
total = Ref(0.0)
inrange(tree, point, 0.1) do i, d
    total[] += weights[i]
end

# The indices and the distances of the points in range
idxs, dists = Int[], Float64[]
inrange(tree, point, 0.1) do i, d
    push!(idxs, i)
    push!(dists, d)
end
```

See also: `inrange!`, `inrangecount`.
"""
function inrange(f::F, tree::NNTree, point::AbstractVector{<:Number}, radius::Number) where {F}
    inner = base_tree(tree)
    check_input(inner, point)
    check_for_nan_in_points(point)
    check_radius(radius)
    sink = IndexCallback(f, get_tree(inner), range_distance(inner, point, radius))
    _inrange(inner, point, radius, sink, skip_predicate(tree))
    return nothing
end

"""
    inrange!(idxs, tree, point, radius)

Same functionality as `inrange` but stores the results in the input vector `idxs`.
Useful to avoid allocations or specify the element type of the output vector.

# Arguments
- `idxs`: Pre-allocated vector to store indices (must be empty)
- `tree`: The tree instance
- `point`: Query point
- `radius`: Search radius

See also: `inrange`, `inrangecount`.
"""
@inline inrange!(idxs::AbstractVector, tree::NNTree, point::AbstractVector{<:Number}, radius::Number) =
    inrange_impl!(idxs, base_tree(tree), point, radius, false, skip_predicate(tree))

function inrange_impl!(idxs::AbstractVector, tree::NNTree{V}, point::AbstractVector{T}, radius::Number, sortres::Bool, skip::F) where {V, T <: Number, F}
    check_input(tree, point)
    check_for_nan_in_points(point)
    check_radius(radius)
    length(idxs) == 0 || throw(ArgumentError("idxs must be empty"))
    inrange_point!(tree, point, radius, sortres, idxs, skip)
    return idxs
end

function inrange_impl(tree::NNTree{V}, point::AbstractVector{T}, radius::Number, sortres::Bool, skip::F,
                      parallel::Bool = false) where {V, T <: Number, F}
    return inrange_impl!(Int[], tree, point, radius, sortres, skip)
end

function inrange_impl(tree::NNTree{V}, points::AbstractMatrix{T}, radius::Number, sortres::Bool, skip::F,
                      parallel::Bool = false) where {V, T <: Number, F}
    dim = size(points, 1)
    inrange_matrix(tree, points, radius, Val(dim), sortres, skip, parallel)
end

function inrange_matrix(tree::NNTree{V}, points::AbstractMatrix{T}, radius::Number, ::Val{dim}, sortres::Bool, skip::F,
                        parallel::Bool) where {V, T <: Number, dim, F}
    # TODO: DRY with inrange for AbstractVector
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_radius(radius)
    n_points = size(points, 2)
    idxs = Vector{Vector{Int}}(undef, n_points)
    foreach_chunk(n_points, parallel) do range
        buffer = Int[]
        for i in range
            point = SVector{dim,T}(ntuple(j -> points[j, i], Val(dim)))
            idxs[i] = inrange_point_copy!(buffer, tree, point, radius, sortres, skip)
        end
    end
    return idxs
end

"""
    inrangecount(tree::NNTree, points, radius; parallel) -> count

Count all the points in the tree which are closer than `radius` to `points`.

# Arguments
- `tree`: The tree instance
- `points`: Query point(s) - can be a vector (single point), matrix (multiple points), or vector of vectors
- `radius`: Search radius
- `parallel`: Run the queries for several points on multiple threads. Default:
  `Threads.nthreads() > 1`

# Returns
- `count`: Number of points within the radius (integer for single point, vector for multiple points)
"""
@inline inrangecount(tree::NNTree, points::AbstractVecOrMat, radius::Number; parallel::Bool = default_parallel()) =
    inrangecount_impl(base_tree(tree), points, radius, skip_predicate(tree), parallel)

function inrangecount_impl(tree::NNTree{V}, point::AbstractVector{T}, radius::Number, skip::F,
                           parallel::Bool = false) where {V, T <: Number, F}
    check_input(tree, point)
    check_for_nan_in_points(point)
    check_radius(radius)
    return inrange_point!(tree, point, radius, false, nothing, skip)
end

function inrangecount_impl(tree::NNTree,
        points::AbstractVector{T},
        radius::Number, skip::F, parallel::Bool = false) where {T <: AbstractVector, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_radius(radius)
    counts = Vector{Int}(undef, length(points))
    foreach_chunk(length(points), parallel) do range
        for i in range
            counts[i] = inrange_point!(tree, points[i], radius, false, nothing, skip)
        end
    end
    return counts
end

function inrangecount_impl(tree::NNTree{V}, points::AbstractMatrix{T}, radius::Number, skip::F,
                           parallel::Bool = false) where {V, T <: Number, F}
    dim = size(points, 1)
    inrangecount_matrix(tree, points, radius, Val(dim), skip, parallel)
end

function inrangecount_matrix(tree::NNTree{V}, points::AbstractMatrix{T}, radius::Number, ::Val{dim}, skip::F,
                             parallel::Bool) where {V, T <: Number, dim, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_radius(radius)
    n_points = size(points, 2)
    counts = Vector{Int}(undef, n_points)

    foreach_chunk(n_points, parallel) do range
        for i in range
            point = SVector{dim,T}(ntuple(j -> points[j, i], Val(dim)))
            counts[i] = inrange_point!(tree, point, radius, false, nothing, skip)
        end
    end
    return counts
end

"""
    inrange_pairs(tree::NNTree, radius) -> pairs

Find all pairs of points in the tree which are closer than `radius` to each
other. Returns a `Vector{Tuple{Int,Int}}` where each tuple `(i, j)` satisfies
`i < j`. Each qualifying pair is reported exactly once.

The pairs are returned in no particular order. With a [`FilteredTree`](@ref),
only pairs of points that the filter keeps are returned.

See also: `inrange`, `inrangecount`.
"""
inrange_pairs(tree::NNTree, radius::Number) =
    inrange_pairs_impl(base_tree(tree), radius, false, skip_predicate(tree))

function inrange_pairs_impl(tree::NNTree, radius::Number, sortres::Bool, skip::F) where {F}
    check_valid(tree)
    check_radius(radius)
    return _inrange_pairs(tree, radius, sortres, skip)
end
