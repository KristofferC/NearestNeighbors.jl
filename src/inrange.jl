check_radius(r) = r < zero(r) && throw(ArgumentError("the query radius r must be ≧ 0"))

"""
    inrange(tree::NNTree, points, radius; skip = Returns(false)) -> indices

Find all the points in the tree which are closer than `radius` to `points`.
The indices are returned in no particular order.

# Arguments
- `tree`: The tree instance
- `points`: Query point(s) - can be a vector (single point), matrix (multiple points), or vector of vectors
- `radius`: Search radius
- `skip`: Predicate taking the index of a point, points for which it returns `true` are skipped (default: skip nothing)

# Returns
- `indices`: Vector of indices of points within the radius

See also: `inrange!`, `inrangecount`, `inrange_pairs`.
"""
@inline inrange(tree::NNTree, points::AbstractVecOrMat, radius::Number; skip = Returns(false)) =
    inrange_impl(tree, points, radius, false, skip)

function inrange_impl(tree::NNTree,
                      points::AbstractVector{T},
                      radius::Number,
                      sortres::Bool,
                      skip::F) where {T <: AbstractVector, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_radius(radius)

    idxs = Vector{Vector{Int}}(undef, length(points))
    buffer = Int[]
    for i in 1:length(points)
        idxs[i] = inrange_point_copy!(buffer, tree, points[i], radius, sortres, skip)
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
    inrange!(idxs, tree, point, radius; skip = Returns(false))

Same functionality as `inrange` but stores the results in the input vector `idxs`.
Useful to avoid allocations or specify the element type of the output vector.

# Arguments
- `idxs`: Pre-allocated vector to store indices (must be empty)
- `tree`: The tree instance
- `point`: Query point
- `radius`: Search radius
- `skip`: Predicate taking the index of a point, points for which it returns `true` are skipped (default: skip nothing)

See also: `inrange`, `inrangecount`.
"""
@inline inrange!(idxs::AbstractVector, tree::NNTree, point::AbstractVector{<:Number}, radius::Number;
                 skip = Returns(false)) =
    inrange_impl!(idxs, tree, point, radius, false, skip)

function inrange_impl!(idxs::AbstractVector, tree::NNTree{V}, point::AbstractVector{T}, radius::Number, sortres::Bool, skip::F) where {V, T <: Number, F}
    check_input(tree, point)
    check_for_nan_in_points(point)
    check_radius(radius)
    length(idxs) == 0 || throw(ArgumentError("idxs must be empty"))
    inrange_point!(tree, point, radius, sortres, idxs, skip)
    return idxs
end

function inrange_impl(tree::NNTree{V}, point::AbstractVector{T}, radius::Number, sortres::Bool, skip::F) where {V, T <: Number, F}
    return inrange_impl!(Int[], tree, point, radius, sortres, skip)
end

function inrange_impl(tree::NNTree{V}, points::AbstractMatrix{T}, radius::Number, sortres::Bool, skip::F) where {V, T <: Number, F}
    dim = size(points, 1)
    inrange_matrix(tree, points, radius, Val(dim), sortres, skip)
end

function inrange_matrix(tree::NNTree{V}, points::AbstractMatrix{T}, radius::Number, ::Val{dim}, sortres::Bool, skip::F) where {V, T <: Number, dim, F}
    # TODO: DRY with inrange for AbstractVector
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_radius(radius)
    n_points = size(points, 2)
    idxs = Vector{Vector{Int}}(undef, n_points)
    buffer = Int[]
    for i in 1:n_points
        point = SVector{dim,T}(ntuple(j -> points[j, i], Val(dim)))
        idxs[i] = inrange_point_copy!(buffer, tree, point, radius, sortres, skip)
    end
    return idxs
end

"""
    inrangecount(tree::NNTree, points, radius; skip = Returns(false)) -> count

Count all the points in the tree which are closer than `radius` to `points`.

# Arguments
- `tree`: The tree instance
- `points`: Query point(s) - can be a vector (single point), matrix (multiple points), or vector of vectors
- `radius`: Search radius
- `skip`: Predicate taking the index of a point, points for which it returns `true` are skipped (default: skip nothing)

# Returns
- `count`: Number of points within the radius (integer for single point, vector for multiple points)
"""
@inline inrangecount(tree::NNTree, points::AbstractVecOrMat, radius::Number; skip = Returns(false)) =
    inrangecount_impl(tree, points, radius, skip)

function inrangecount_impl(tree::NNTree{V}, point::AbstractVector{T}, radius::Number, skip::F) where {V, T <: Number, F}
    check_input(tree, point)
    check_for_nan_in_points(point)
    check_radius(radius)
    return inrange_point!(tree, point, radius, false, nothing, skip)
end

function inrangecount_impl(tree::NNTree,
        points::AbstractVector{T},
        radius::Number, skip::F) where {T <: AbstractVector, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_radius(radius)
    return inrange_point!.(Ref(tree), points, radius, false, nothing, skip)
end

function inrangecount_impl(tree::NNTree{V}, points::AbstractMatrix{T}, radius::Number, skip::F) where {V, T <: Number, F}
    dim = size(points, 1)
    inrangecount_matrix(tree, points, radius, Val(dim), skip)
end

function inrangecount_matrix(tree::NNTree{V}, points::AbstractMatrix{T}, radius::Number, ::Val{dim}, skip::F) where {V, T <: Number, dim, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_radius(radius)
    n_points = size(points, 2)
    counts = Vector{Int}(undef, n_points)

    for i in 1:n_points
        point = SVector{dim,T}(ntuple(j -> points[j, i], Val(dim)))
        counts[i] = inrange_point!(tree, point, radius, false, nothing, skip)
    end
    return counts
end

"""
    inrange_pairs(tree::NNTree, radius; skip = Returns(false)) -> pairs

Find all pairs of points in the tree which are closer than `radius` to each
other. Returns a `Vector{Tuple{Int,Int}}` where each tuple `(i, j)` satisfies
`i < j`. Each qualifying pair is reported exactly once.

The pairs are returned in no particular order. Points for which the predicate
`skip(index)` returns `true` are left out of all pairs.

See also: `inrange`, `inrangecount`.
"""
@inline inrange_pairs(tree::NNTree, radius::Number; skip = Returns(false)) =
    inrange_pairs_impl(tree, radius, false, skip)

function inrange_pairs_impl(tree::NNTree, radius::Number, sortres::Bool, skip::F) where {F}
    check_valid(tree)
    check_radius(radius)
    return _inrange_pairs(tree, radius, sortres, skip)
end
