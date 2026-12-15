function check_k(tree, k)
    return if k > length(get_tree(tree).data) || k < 0
        throw(ArgumentError("k must be between 0 and the number of points in the tree, got $k"))
    end
end

"""
    knn(tree::NNTree, points, k; maxdist, parallel) -> indices, distances

Find the `k` nearest neighbors of `points` among the points in `tree`, sorted
by distance with the closest first.

Neighbors at an infinite distance are included, points at a `NaN` distance
are not. If fewer than `k` points qualify, fewer are returned.

# Arguments
- `tree`: The tree to search
- `points`: The query point, or several as the columns of a matrix or as a
  vector of points
- `k`: The number of neighbors, between zero and the number of points in the tree

# Keyword Arguments
- `maxdist`: Only return neighbors at a distance smaller than `maxdist`. This
  also makes the search faster. Default: no limit
- `parallel`: Search for several points on multiple threads. Default: `true`
  if Julia runs with more than one thread

# Returns
- `indices`: The indices of the neighbors in the data of the tree
- `distances`: The distances to the neighbors

For several points, both are vectors with one entry per point. The entries are
views into one contiguous array (a [`NearestNeighbors.VectorOfVectors`](@ref)).

To search among a subset of the points, wrap the tree in a [`FilteredTree`](@ref).

See also: [`knn!`](@ref), [`nn`](@ref), [`allknn`](@ref).
"""
@inline knn(tree::NNTree, points::Union{AbstractVecOrMat, TuplePoint}, k::Integer; maxdist = nothing, parallel::Bool = default_parallel()) =
    knn_impl(base_tree(tree), as_points(points), Int(k), skip_predicate(tree), maxdist, parallel)

function knn_impl(
        tree::NNTree{V}, point::AbstractVector{T}, k::Int, skip::F,
        maxdist, parallel::Bool
    ) where {V, T <: Number, F}
    idx = Vector{Int}(undef, k)
    dist = Vector{get_T(eltype(V))}(undef, k)
    return knn_impl!(idx, dist, tree, point, k, skip, maxdist)
end

function knn_impl(
        tree::NNTree{V}, points::AbstractVector{T}, k::Int, skip::F,
        maxdist, parallel::Bool
    ) where {V, T <: AbstractVector, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_k(tree, k)
    check_maxdist(maxdist)
    return knn_batch(get_T(eltype(V)), length(points), k, parallel) do idxs, dists, i
        knn_point!(tree, points[i], dists, idxs, skip, 0, maxdist)
        i
    end
end

function knn_impl(
        tree::NNTree, points::AbstractMatrix{<:Number}, k::Int, skip::F,
        maxdist, parallel::Bool
    ) where {F}
    check_input(tree, points)
    return knn_impl(tree, column_points(points), k, skip, maxdist, parallel)
end

"""
    knn!(idxs, dists, tree, point, k; maxdist)

Like [`knn`](@ref) for a single point, but store the result in `idxs` and
`dists`, which must have length `k`. This avoids allocating in a loop and
chooses the element types of the result (e.g. `Float32` distances for a
`Float64` tree).

If fewer than `k` neighbors are found, both vectors are shrunk to the number
found, so they must support `resize!` in that case.

See also: [`knn`](@ref).
"""
@inline knn!(
    idxs::AbstractVector{<:Integer}, dists::AbstractVector, tree::NNTree,
    point::Union{AbstractVector{<:Number}, TuplePoint}, k::Integer;
    maxdist = nothing
) =
    knn_impl!(idxs, dists, base_tree(tree), as_points(point), Int(k), skip_predicate(tree), maxdist)

function knn_impl!(
        idxs::AbstractVector{<:Integer}, dists::AbstractVector, tree::NNTree, point::AbstractVector{<:Number},
        k::Int, skip::F, maxdist
    ) where {F}
    check_maxdist(maxdist)
    check_input(tree, point)
    check_for_nan_in_points(point)
    check_k(tree, k)
    Base.require_one_based_indexing(idxs, dists)
    length(idxs) == k || throw(ArgumentError("idxs must be of length k"))
    length(dists) == k || throw(ArgumentError("dists must be of length k"))
    knn_point!(tree, point, dists, idxs, skip, 0, maxdist)
    return idxs, dists
end

"""
    nn(tree::NNTree, points; parallel) -> index, distance

Find the nearest neighbor of `points` among the points in `tree`. This is
[`knn`](@ref) with `k = 1`, but returns the index and the distance directly
instead of in vectors. For several points, it returns a vector of indices and
one of distances.

Neighbors at an infinite distance are included, points at a `NaN` distance
are not. Throws an `ArgumentError` if no point qualifies.

See also: [`knn`](@ref), [`allnn`](@ref).
"""
@inline nn(tree::NNTree, points::Union{AbstractVecOrMat, TuplePoint}; parallel::Bool = default_parallel()) =
    nn_impl(base_tree(tree), as_points(points), skip_predicate(tree), parallel)

function nn_impl(tree::NNTree, point::AbstractVector{<:Number}, skip::F, parallel::Bool) where {F}
    check_input(tree, point)
    check_for_nan_in_points(point)
    check_k(tree, 1)
    return nn_point(tree, point, skip)
end

function nn_impl(tree::NNTree{V}, points::AbstractVector{T}, skip::F, parallel::Bool) where {V, T <: AbstractVector, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_k(tree, 1)
    idxs = Vector{Int}(undef, length(points))
    dists = Vector{get_T(eltype(V))}(undef, length(points))
    foreach_chunk(length(points), parallel) do range
        for i in range
            idxs[i], dists[i] = nn_point(tree, points[i], skip)
        end
    end
    return idxs, dists
end

function nn_impl(tree::NNTree, points::AbstractMatrix{<:Number}, skip::F, parallel::Bool) where {F}
    check_input(tree, points)
    return nn_impl(tree, column_points(points), skip, parallel)
end

# Single-neighbor search shared by `nn` and `allnn`. Returns the index into the
# tree's data (-1 if there is no eligible neighbor) and the distance.
@inline function nn_search(tree::NNTree, point, skip::F, self_idx::Int) where {F}
    best_idx, best_dist = _knn(tree, point, -1, dist_typemax(get_tree(tree)), nothing, skip, self_idx)
    if best_idx == -1
        # `best_dist` is still infinite, the distance of such a neighbor
        best_idx = next_infinite_neighbor(tree, point, skip, self_idx, 1)
    end
    return best_idx, best_dist
end

function nn_point(tree::NNTree, point, skip::F) where {F}
    best_idx, best_dist = nn_search(tree, point, skip, 0)
    best_idx == -1 && throw(ArgumentError("no neighbor found: every point is filtered out or at a NaN distance"))
    inner_tree = get_tree(tree)
    final_idx = inner_tree.reordered ? inner_tree.indices[best_idx] : best_idx
    return final_idx, best_dist
end

"""
    allknn(tree::NNTree, k; maxdist, parallel) -> indices, distances

Find the `k` nearest neighbors of every point in `tree` among the other points
in it. Returns one entry per point, in the order of the data of the tree, as
for several points with [`knn`](@ref). The keyword arguments are also those of
`knn`.

Not supported for a [`FilteredTree`](@ref).

See also: [`allnn`](@ref), [`inrange_pairs`](@ref).
"""
allknn(tree::NNTree, k::Integer; maxdist = nothing, parallel::Bool = default_parallel()) =
    allknn_impl(tree, Int(k), maxdist, parallel)

function allknn_impl(tree::NNTree{V}, k::Int, maxdist, parallel::Bool) where {V}
    check_maxdist(maxdist)
    check_valid(tree)
    inner_tree = get_tree(tree)
    n_points = length(inner_tree.data)
    n_points == 0 && return VectorOfVectors(Int[], [1]), VectorOfVectors(get_T(eltype(V))[], [1])
    0 <= k <= n_points - 1 || throw(ArgumentError("k must be between 0 and the number of points in the tree minus one, got $k"))

    return knn_batch(get_T(eltype(V)), n_points, k, parallel) do idxs, dists, i
        orig_idx = inner_tree.reordered ? inner_tree.indices[i] : i
        knn_point!(tree, inner_tree.data[i], dists, idxs, Returns(false), orig_idx, maxdist)
        orig_idx
    end
end

"""
    allnn(tree::NNTree; parallel) -> indices, distances

Find the nearest neighbor of every point in `tree` among the other points in
it. Returns a vector of indices and one of distances, with one entry per
point, in the order of the data of the tree.

Throws an `ArgumentError` if a point has no neighbor (as when the tree holds a
single point).

Not supported for a [`FilteredTree`](@ref).

See also: [`allknn`](@ref), [`nn`](@ref).
"""
allnn(tree::NNTree; parallel::Bool = default_parallel()) = allnn_impl(tree, parallel)

function allnn_impl(tree::NNTree{V}, parallel::Bool) where {V}
    check_valid(tree)
    inner_tree = get_tree(tree)
    n_points = length(inner_tree.data)
    n_points == 0 && return Vector{Int}(), Vector{get_T(eltype(V))}()
    n_points == 1 && throw(ArgumentError("allnn requires at least 2 points"))

    idxs = Vector{Int}(undef, n_points)
    dists = Vector{get_T(eltype(V))}(undef, n_points)

    foreach_chunk(n_points, parallel) do range
        for i in range
            orig_idx = inner_tree.reordered ? inner_tree.indices[i] : i
            best_idx, best_dist = nn_search(tree, inner_tree.data[i], Returns(false), orig_idx)
            best_idx == -1 && throw(ArgumentError("no neighbor found for point $orig_idx: every other point is at a NaN distance"))
            idxs[orig_idx] = inner_tree.reordered ? inner_tree.indices[best_idx] : best_idx
            dists[orig_idx] = best_dist
        end
    end

    return idxs, dists
end

@noinline check_maxdist(maxdist) =
    maxdist === nothing || maxdist >= zero(maxdist) || throw(ArgumentError("maxdist must be ≧ 0"))

# `maxdist` in the form that the tree compares distances in during a search
internal_distance(tree::NNTree, maxdist) = maxdist
internal_distance(tree::KDTree, maxdist) = eval_pow(tree.metric, maxdist)

# Find the neighbors of a single point, writing them to `idx` and `dist_final`
# (of length `k`), which are shrunk if fewer are found. `self_idx` is excluded
# from the result (for `allknn`).
function knn_point!(tree::NNTree{V}, point::AbstractVector{T}, dist_final, idx, skip::F, self_idx::Int = 0, maxdist = nothing) where {V, T <: Number, F}
    isempty(idx) && return # k == 0
    fill!(idx, -1)
    inner_tree = get_tree(tree)

    T_internal = dist_type_internal(inner_tree)
    T_final = eltype(dist_final)
    if T_internal === T_final
        dist_internal = dist_final
    else
        dist_internal = Vector{T_internal}(undef, length(dist_final))
    end
    # Candidates are only recorded if they are closer than the initial bound
    fill!(dist_internal, maxdist === nothing ? dist_typemax(inner_tree) : internal_distance(inner_tree, maxdist))

    _, ret_dists = _knn(tree, point, idx, dist_internal, dist_final, skip, self_idx)
    # Unfilled heap entries have infinite distance and remain at the root.
    # Remember this before they are filled or sorting moves them.
    has_unfilled = first(idx) == -1
    # Trees that finalize distances themselves (KDTree) return `dist_final`;
    # for the others convert the internal distances into the output vector.
    if ret_dists !== dist_final
        copyto!(dist_final, ret_dists)
    end

    # Unfilled entries already hold an infinite distance, so neighbors at
    # infinite distance only need their index recorded.
    has_unfilled && maxdist === nothing && fill_infinite_neighbors!(idx, tree, point, skip, self_idx)

    # Removing unfilled entries changes the heap topology. Sort while the
    # heap is still intact, then compact the sorted result.
    heap_sort_inplace!(dist_final, idx)
    if has_unfilled
        # Remove unfilled entries before translating through the index permutation,
        # whether candidates were skipped or had NaN distances.
        j = 0
        @inbounds for t in eachindex(idx)
            if idx[t] != -1
                j += 1
                idx[j] = idx[t]
                dist_final[j] = dist_final[t]
            end
        end
        if j < length(idx)
            # Check both buffers before shrinking either, so that a fixed-size
            # buffer cannot leave them with different lengths.
            applicable(resize!, idx, j) && applicable(resize!, dist_final, j) ||
                throw_not_resizable(j, length(idx))
            resize!(idx, j)
            resize!(dist_final, j)
        end
    end
    if inner_tree.reordered
        for j in eachindex(idx)
            @inbounds idx[j] = inner_tree.indices[idx[j]]
        end
    end
    return
end

# Cold path of the kNN searches. The search kernels only record a candidate
# whose distance is below the current bound, which starts out infinite, so a
# candidate at infinite distance is never recorded. That keeps the kernels
# free of extra comparisons, and it only matters when a search ends with fewer
# neighbors than requested: the candidates at infinite distance are then the
# remaining eligible ones, all tied, and a linear scan finds them.
#
# Returns the index into the tree's data of the first such candidate at or
# after `start`, or -1 if there is none. Candidates with a NaN distance
# (e.g. Inf - Inf) are not eligible.
@noinline function next_infinite_neighbor(tree::NNTree, point, skip::F, self_idx::Int, start::Int) where {F}
    inner_tree = get_tree(tree)
    for i in start:length(inner_tree.data)
        orig_idx = inner_tree.reordered ? inner_tree.indices[i] : i
        (orig_idx == self_idx || skip(orig_idx)) && continue
        has_infinite_distance(tree, inner_tree.data[i], point) && return i
    end
    return -1
end

has_infinite_distance(tree::NNTree, x, point) =
    isinf(evaluate_maybe_end(tree.metric, x, point, false))

# Record neighbors at infinite distance in the unfilled entries of `idx`.
function fill_infinite_neighbors!(idx::AbstractVector{<:Integer}, tree::NNTree, point, skip::F, self_idx::Int) where {F}
    slot = findfirst(==(-1), idx)
    candidate = 0
    while slot !== nothing
        candidate = next_infinite_neighbor(tree, point, skip, self_idx, candidate + 1)
        candidate == -1 && return
        # Already a neighbor through a periodic image at finite distance
        candidate in idx && continue
        idx[slot] = candidate
        slot = findnext(==(-1), idx, slot + 1)
    end
    return
end

@noinline throw_not_resizable(n_found, k) = throw(
    ArgumentError(
        "found only $n_found of the $k requested neighbors; `idxs` and `dists` must support `resize!` to hold a partial result"
    )
)
