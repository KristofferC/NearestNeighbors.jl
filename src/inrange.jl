check_radius(r) = r < zero(r) && throw(ArgumentError("the query radius r must be ≧ 0"))

"""
    inrange(tree::NNTree, points, radius; parallel) -> indices

Find the points in `tree` at a distance of at most `radius` from `points`.
The indices are returned in no particular order (use `sort!` if needed).

# Arguments
- `tree`: The tree to search
- `points`: The query point, or several as the columns of a matrix or as a
  vector of points
- `radius`: The search radius

# Keyword Arguments
- `parallel`: Search for several points on multiple threads. Default: `true`
  if Julia runs with more than one thread

# Returns
- `indices`: The indices of the points in range, in the data of the tree. For
  several points, a vector with one entry per point, where the entries are
  views into one contiguous array (a [`NearestNeighbors.VectorOfVectors`](@ref)).

To search among a subset of the points, wrap the tree in a [`FilteredTree`](@ref).

See also: [`inrange!`](@ref), [`inrangecount`](@ref), [`inrange_pairs`](@ref).
"""
@inline inrange(tree::NNTree, points::Union{AbstractVecOrMat, TuplePoint}, radius::Number; parallel::Bool = default_parallel()) =
    inrange_impl(base_tree(tree), as_points(points), radius, skip_predicate(tree), parallel)

function inrange_impl(tree::NNTree, point::AbstractVector{<:Number}, radius::Number, skip::F, parallel::Bool) where {F}
    return inrange_impl!(Int[], tree, point, radius, skip)
end

function inrange_impl(
        tree::NNTree, points::AbstractVector{T}, radius::Number, skip::F,
        parallel::Bool
    ) where {T <: AbstractVector, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_radius(radius)
    return inrange_batch(length(points), parallel) do idxs, i
        inrange_point!(tree, points[i], radius, idxs, skip)
    end
end

function inrange_impl(tree::NNTree, points::AbstractMatrix{<:Number}, radius::Number, skip::F, parallel::Bool) where {F}
    check_input(tree, points)
    return inrange_impl(tree, column_points(points), radius, skip, parallel)
end

# Append the indices of the points in range to `idxs` (if it is not `nothing`)
# and return their number
function inrange_point!(tree, point, radius, idxs, skip::F) where {F}
    start = idxs === nothing ? 0 : length(idxs) + 1
    count = _inrange(tree, point, radius, idxs, skip)
    inner_tree = get_tree(tree)
    if idxs !== nothing && inner_tree.reordered
        @inbounds for j in start:length(idxs)
            idxs[j] = inner_tree.indices[idxs[j]]
        end
    end
    return count
end

"""
    inrange(f, tree::NNTree, point, radius)

Call `f(i, d)` for every point in `tree` at a distance of at most `radius`
from `point`, where `i` is the index of the point and `d` its distance to
`point`. The points come in no particular order. Returns `nothing`.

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

See also: [`inrange!`](@ref), [`inrangecount`](@ref).
"""
inrange(f::F, tree::NNTree, point::TuplePoint, radius::Number) where {F} =
    inrange(f, tree, as_points(point), radius)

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

Like [`inrange`](@ref) for a single point, but store the result in the empty
vector `idxs`. This lets its memory be reused between queries and chooses the
element type of the result.

See also: [`inrange`](@ref), [`inrangecount`](@ref).
"""
@inline inrange!(idxs::AbstractVector, tree::NNTree, point::Union{AbstractVector{<:Number}, TuplePoint}, radius::Number) =
    inrange_impl!(idxs, base_tree(tree), as_points(point), radius, skip_predicate(tree))

function inrange_impl!(idxs::AbstractVector, tree::NNTree, point::AbstractVector{<:Number}, radius::Number, skip::F) where {F}
    check_input(tree, point)
    check_for_nan_in_points(point)
    check_radius(radius)
    length(idxs) == 0 || throw(ArgumentError("idxs must be empty"))
    inrange_point!(tree, point, radius, idxs, skip)
    return idxs
end

"""
    inrangecount(tree::NNTree, points, radius; parallel) -> count

Count the points in `tree` at a distance of at most `radius` from `points`,
without storing their indices. For several points, returns a vector with one
count per point.

The arguments are those of [`inrange`](@ref).
"""
@inline inrangecount(tree::NNTree, points::Union{AbstractVecOrMat, TuplePoint}, radius::Number; parallel::Bool = default_parallel()) =
    inrangecount_impl(base_tree(tree), as_points(points), radius, skip_predicate(tree), parallel)

function inrangecount_impl(tree::NNTree, point::AbstractVector{<:Number}, radius::Number, skip::F, parallel::Bool) where {F}
    check_input(tree, point)
    check_for_nan_in_points(point)
    check_radius(radius)
    return inrange_point!(tree, point, radius, nothing, skip)
end

function inrangecount_impl(
        tree::NNTree, points::AbstractVector{T}, radius::Number, skip::F,
        parallel::Bool
    ) where {T <: AbstractVector, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_radius(radius)
    counts = Vector{Int}(undef, length(points))
    foreach_chunk(length(points), parallel) do range
        for i in range
            counts[i] = inrange_point!(tree, points[i], radius, nothing, skip)
        end
    end
    return counts
end

function inrangecount_impl(tree::NNTree, points::AbstractMatrix{<:Number}, radius::Number, skip::F, parallel::Bool) where {F}
    check_input(tree, points)
    return inrangecount_impl(tree, column_points(points), radius, skip, parallel)
end

"""
    inrange_pairs(tree::NNTree, radius) -> pairs

Find all pairs of points in `tree` at a distance of at most `radius` from each
other. Returns a `Vector{Tuple{Int,Int}}` where each pair `(i, j)` appears
once, with `i < j`. The pairs are returned in no particular order.

With a [`FilteredTree`](@ref), only pairs of points that the filter keeps are
returned. Not supported for a [`PeriodicTree`](@ref).

See also: [`inrange`](@ref), [`allknn`](@ref).
"""
inrange_pairs(tree::NNTree, radius::Number) =
    inrange_pairs_impl(base_tree(tree), radius, skip_predicate(tree))

function inrange_pairs_impl(tree::NNTree, radius::Number, skip::F) where {F}
    check_valid(tree)
    check_radius(radius)
    return _inrange_pairs(tree, radius, skip)
end

inrange_pairs_impl(::PeriodicTree, ::Number, ::F) where {F} =
    throw(ArgumentError("`inrange_pairs` is not supported for a PeriodicTree"))
