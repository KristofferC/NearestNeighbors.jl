function check_k(tree, k)
    if k > length(get_tree(tree).data) || k < 0
        throw(ArgumentError("k > number of points in tree or < 0"))
    end
end

"""
    allnn(tree::NNTree; parallel) -> indices, distances

Compute the nearest neighbor for every point stored in `tree`, excluding each
point itself. Returns two vectors of length `npoints` containing the neighbor
index and distance for each point.
Infinite distances are allowed; candidates with `NaN` distances are excluded.
Throws `ArgumentError` if any point has no eligible neighbor.
The search uses multiple threads if `parallel` is `true` (default:
`Threads.nthreads() > 1`).

Not supported for a [`FilteredTree`](@ref).
"""
allnn(tree::NNTree; parallel::Bool = default_parallel()) = allnn_impl(tree, Returns(false), parallel)

function allnn_impl(tree::NNTree{V}, skip::F, parallel::Bool = false) where {V, F}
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
            best_idx, best_dist = nn_search(tree, inner_tree.data[i], skip, orig_idx)
            best_idx == -1 && throw(ArgumentError("no neighbor found for point $orig_idx after excluding skipped candidates and NaN distances"))
            idxs[orig_idx] = inner_tree.reordered ? inner_tree.indices[best_idx] : best_idx
            dists[orig_idx] = best_dist
        end
    end

    return idxs, dists
end

"""
    allknn(tree::NNTree, k; maxdist, parallel) -> indices, distances

Compute up to `k` nearest neighbors for every point stored in `tree`, excluding
each point itself. Returns two vectors of length `npoints`, each containing a
vector of at most `k` neighbor indices and distances, respectively. Infinite
distances are allowed; skipped candidates and `NaN` distances are excluded. The
neighbors are sorted by distance, closest first.

The keyword arguments `maxdist` and `parallel` work as for [`knn`](@ref).

Not supported for a [`FilteredTree`](@ref).
"""
allknn(tree::NNTree, k::Int; maxdist = nothing, parallel::Bool = default_parallel()) =
    allknn_impl(tree, k, true, Returns(false), maxdist, parallel)

function allknn_impl(tree::NNTree{V}, k::Int, sortres::Bool, skip::F, maxdist = nothing, parallel::Bool = false) where {V, F}
    check_maxdist(maxdist)
    check_valid(tree)
    inner_tree = get_tree(tree)
    n_points = length(inner_tree.data)
    n_points == 0 && return Vector{Vector{Int}}(), Vector{Vector{get_T(eltype(V))}}()
    k < 0 && throw(ArgumentError("k < 0"))
    k <= n_points - 1 || throw(ArgumentError("k must be <= number of points - 1 for allknn"))

    dists = [Vector{get_T(eltype(V))}(undef, k) for _ in 1:n_points]
    idxs = [Vector{Int}(undef, k) for _ in 1:n_points]

    foreach_chunk(n_points, parallel) do range
        for i in range
            orig_idx = inner_tree.reordered ? inner_tree.indices[i] : i
            knn_point!(tree, inner_tree.data[i], sortres, dists[orig_idx], idxs[orig_idx], skip, orig_idx, maxdist)
        end
    end

    return idxs, dists
end

"""
    knn(tree::NNTree, points, k; maxdist, parallel) -> indices, distances

Performs a lookup of the `k` nearest neighbors to the `points` from the data
in the `tree`. The neighbors are sorted by distance, closest first.

Returns at most `k` neighbors that were not skipped and whose distances are not
`NaN`. Infinite distances are allowed.
If fewer than `k` such neighbors exist, the result vectors are shorter; if none
exist, both vectors are empty.

# Arguments
- `tree`: The tree instance
- `points`: Query point(s) - can be a vector (single point), matrix (multiple points), or vector of vectors
- `k`: Maximum number of nearest neighbors to find (between zero and the number of stored points)

# Keyword Arguments
- `maxdist`: Only return neighbors that are closer than `maxdist`. This also
  makes the search faster. Default: no limit
- `parallel`: Run the queries for several points on multiple threads. Default:
  `Threads.nthreads() > 1`

# Returns
- `indices`: Indices of the k nearest neighbors
- `distances`: Distances to the k nearest neighbors

To search among a subset of the points, wrap the tree in a [`FilteredTree`](@ref).

See also: `knn!`, `nn`.
"""
@inline knn(tree::NNTree, points::AbstractVecOrMat, k::Int; maxdist = nothing, parallel::Bool = default_parallel()) =
    knn_impl(base_tree(tree), points, k, true, skip_predicate(tree), maxdist, parallel)

function knn_impl(tree::NNTree{V}, points::AbstractVector{T}, k::Int, sortres::Bool, skip::F,
                  maxdist = nothing, parallel::Bool = false) where {V, T <: AbstractVector, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_k(tree, k)
    check_maxdist(maxdist)
    n_points = length(points)
    dists = [Vector{get_T(eltype(V))}(undef, k) for _ in 1:n_points]
    idxs = [Vector{Int}(undef, k) for _ in 1:n_points]
    foreach_chunk(n_points, parallel) do range
        for i in range
            knn_point!(tree, points[i], sortres, dists[i], idxs[i], skip, 0, maxdist)
        end
    end
    return idxs, dists
end

knn_point!(tree::NNTree{V}, point::AbstractVector{T}, sortres, dist, idx, skip::F, self_idx::Int=0, maxdist=nothing) where {V, T <: Number, F} =
    _knn_point!(tree, point, sortres, dist, idx, skip, self_idx, maxdist)

@noinline check_maxdist(maxdist) =
    maxdist === nothing || maxdist >= zero(maxdist) || throw(ArgumentError("maxdist must be ≧ 0"))

# `maxdist` in the form that the tree compares distances in during a search
internal_distance(tree::NNTree, maxdist) = maxdist
internal_distance(tree::KDTree, maxdist) = eval_pow(tree.metric, maxdist)

function _knn_point!(tree::NNTree{V}, point::AbstractVector{T}, sortres, dist_final, idx, skip::F, self_idx::Int, maxdist=nothing) where {V, T <: Number, F}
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
    sortres && heap_sort_inplace!(dist_final, idx)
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

@noinline throw_not_resizable(n_found, k) = throw(ArgumentError(
    "found only $n_found of the $k requested neighbors; `idxs` and `dists` must support `resize!` to hold a partial result"))

"""
    knn!(idxs, dists, tree, point, k; maxdist)

Same functionality as `knn` but stores the results in the input vectors `idxs` and `dists`.
Useful to avoid allocations or specify the element type of the output vectors.
If fewer than `k` neighbors are found, both buffers are resized to the number
found; they must support `resize!` in that case.

# Arguments
- `idxs`: Pre-allocated vector to store indices (must be of length `k`)
- `dists`: Pre-allocated vector to store distances (must be of length `k`); the
  element type must be able to represent the computed distances (e.g. `Float32`
  works for a `Float64` tree)
- `tree`: The tree instance
- `point`: Query point
- `k`: Number of nearest neighbors to find
- `maxdist`: Only return neighbors that are closer than `maxdist`

See also: `knn`, `nn`.
"""
@inline knn!(idxs::AbstractVector{<:Integer}, dists::AbstractVector, tree::NNTree, point::AbstractVector{<:Number}, k::Int;
             maxdist = nothing) =
    knn_impl!(idxs, dists, base_tree(tree), point, k, true, skip_predicate(tree), maxdist)

function knn_impl!(idxs::AbstractVector{<:Integer}, dists::AbstractVector, tree::NNTree{V}, point::AbstractVector{T}, k::Int, sortres::Bool, skip::F, maxdist = nothing) where {V, T <: Number, F}
    check_maxdist(maxdist)
    check_input(tree, point)
    check_for_nan_in_points(point)
    check_k(tree, k)
    Base.require_one_based_indexing(idxs, dists)
    length(idxs) == k || throw(ArgumentError("idxs must be of length k"))
    length(dists) == k || throw(ArgumentError("dists must be of length k"))
    knn_point!(tree, point, sortres, dists, idxs, skip, 0, maxdist)
    return idxs, dists
end

function knn_impl(tree::NNTree{V}, point::AbstractVector{T}, k::Int, sortres::Bool, skip::F,
                  maxdist = nothing, parallel::Bool = false) where {V, T <: Number, F}
    idx = Vector{Int}(undef, k)
    dist = Vector{get_T(eltype(V))}(undef, k)
    return knn_impl!(idx, dist, tree, point, k, sortres, skip, maxdist)
end

function knn_impl(tree::NNTree{V}, points::AbstractMatrix{T}, k::Int, sortres::Bool, skip::F,
                  maxdist = nothing, parallel::Bool = false) where {V, T <: Number, F}
    dim = size(points, 1)
    knn_matrix(tree, points, k, Val(dim), sortres, skip, maxdist, parallel)
end

function knn_matrix(tree::NNTree{V}, points::AbstractMatrix{T}, k::Int, ::Val{dim}, sortres::Bool, skip::F,
                    maxdist, parallel::Bool) where {V, T <: Number, dim, F}
    # TODO: DRY with knn for AbstractVector
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_k(tree, k)
    check_maxdist(maxdist)
    n_points = size(points, 2)
    dists = [Vector{get_T(eltype(V))}(undef, k) for _ in 1:n_points]
    idxs = [Vector{Int}(undef, k) for _ in 1:n_points]

    foreach_chunk(n_points, parallel) do range
        for i in range
            point = SVector{dim,T}(ntuple(j -> points[j, i], Val(dim)))
            knn_point!(tree, point, sortres, dists[i], idxs[i], skip, 0, maxdist)
        end
    end
    return idxs, dists
end

"""
    nn(tree::NNTree, point) -> index, distance
    nn(tree::NNTree, points; parallel) -> indices, distances

Performs a lookup of the single nearest neighbor to the `point(s)` from the data.
Infinite distances are allowed; candidates with `NaN` distances are excluded.
Throws `ArgumentError` if a query has no eligible neighbor.

# Arguments
- `tree`: The tree instance
- `point(s)`: Query point(s) - can be a vector (single point), matrix (multiple points), or vector of vectors
- `parallel`: Run the queries for several points on multiple threads. Default:
  `Threads.nthreads() > 1`

# Returns
- For single point: `index` and `distance` of the nearest neighbor
- For multiple points: vectors of `indices` and `distances` of the nearest neighbors

See also: `knn`.
"""
@inline nn(tree::NNTree, points::AbstractVecOrMat; parallel::Bool = default_parallel()) =
    nn_impl(base_tree(tree), points, skip_predicate(tree), parallel)

function nn_impl(tree::NNTree{V}, point::AbstractVector{T}, skip::F, parallel::Bool = false) where {V, T <: Number, F}
    check_input(tree, point)
    check_for_nan_in_points(point)
    check_k(tree, 1)
    return nn_point(tree, point, skip)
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
    best_idx == -1 && throw(ArgumentError("no neighbor found after excluding skipped candidates and NaN distances"))
    inner_tree = get_tree(tree)
    final_idx = inner_tree.reordered ? inner_tree.indices[best_idx] : best_idx
    return final_idx, best_dist
end

function nn_impl(tree::NNTree{V}, points::AbstractVector{T}, skip::F, parallel::Bool = false) where {V, T <: AbstractVector, F}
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

function nn_impl(tree::NNTree, points::AbstractMatrix{<:Number}, skip::F, parallel::Bool = false) where {F}
    return nn_matrix(tree, points, Val(size(points, 1)), skip, parallel)
end

function nn_matrix(tree::NNTree{V}, points::AbstractMatrix{T}, ::Val{dim}, skip::F, parallel::Bool) where {V, T, dim, F}
    check_input(tree, points)
    check_for_nan_in_points(points)
    check_k(tree, 1)
    n_points = size(points, 2)
    idxs = Vector{Int}(undef, n_points)
    dists = Vector{get_T(eltype(V))}(undef, n_points)
    foreach_chunk(n_points, parallel) do range
        for i in range
            point = SVector{dim,T}(ntuple(j -> points[j, i], Val(dim)))
            idxs[i], dists[i] = nn_point(tree, point, skip)
        end
    end
    return idxs, dists
end
