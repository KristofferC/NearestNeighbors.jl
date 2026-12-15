struct BruteTree{V <: AbstractVector, M <: PreMetric} <: NNTree{V, M}
    data::Vector{V}
    metric::M
    reordered::Bool
    valid::Base.RefValue{Bool} # set to false when the storage is taken over by BruteTree!
end

@inline check_valid(tree::BruteTree) = tree.valid[] ? nothing : throw_consumed(tree)

"""
    BruteTree(data, metric = Euclidean())::BruteTree

Create a `BruteTree` from the points in `data`. It is not a tree at all: every
search checks the distance to every point. Useful as a baseline and for small
data sets.

# Arguments
- `data`: The points, as a matrix of size `nd × np` with one point per column,
  or as a vector of points (vectors or tuples)
- `metric`: The metric, any `PreMetric` from Distances.jl or a custom one. Default: `Euclidean()`

The keyword arguments of the other trees (`leafsize`, `reorder`, `parallel`)
are accepted and ignored, so that code can switch between the tree types.

See also: [`BruteTree!`](@ref), [`KDTree`](@ref), [`BallTree`](@ref).
"""
function BruteTree(
        data::AbstractVector{V}, metric::PreMetric = Euclidean();
        reorder::Bool = false, leafsize::Int = 0, parallel::Bool = false
    ) where {V <: AbstractVector}
    check_for_nan(data)
    check_metric_dimension(metric, V)

    return BruteTree(Vector(data), metric, false, Ref(true))
end

"""
    BruteTree!(old_tree::BruteTree, data, metric = old_tree.metric)::BruteTree

Like [`BruteTree`](@ref) but takes ownership of the internal storage of
`old_tree` and reuses it, avoiding allocations when a tree is rebuilt
repeatedly. `old_tree` is invalidated by this call and trying to use it
afterwards throws an error.

See also: [`KDTree!`](@ref), [`BallTree!`](@ref).
"""
BruteTree!(old_tree::BruteTree, data::AbstractMatrix{<:Number}, args...; kwargs...) =
    BruteTree!(old_tree, matrix_to_points(old_tree, data), args...; kwargs...)
BruteTree!(old_tree::BruteTree, data::AbstractVector{<:TuplePoint}, args...; kwargs...) =
    BruteTree!(old_tree, as_points(data), args...; kwargs...)

function BruteTree!(
        old_tree::BruteTree{V}, data::AbstractVector{V},
        metric::PreMetric = old_tree.metric;
        reorder::Bool = false, leafsize::Int = 0, parallel::Bool = false
    ) where {V <: AbstractVector}
    check_valid(old_tree)
    old_tree.valid[] = false
    check_for_nan(data)
    check_metric_dimension(metric, V)

    buffer = old_tree.data
    resize!(buffer, length(data))
    buffer === data || copyto!(buffer, data)
    return BruteTree(buffer, metric, false, Ref(true))
end

BruteTree(data::AbstractVector{<:TuplePoint}, metric::PreMetric = Euclidean(); kwargs...) =
    BruteTree(as_points(data), metric; kwargs...)

function BruteTree(data::AbstractVecOrMat{T}, metric::PreMetric = Euclidean(); kwargs...) where {T}
    return BruteTree(copy_svec(T, data, Val(size(data, 1))), metric; kwargs...)
end

function _knn(
        tree::BruteTree{V},
        point::AbstractVector,
        best_idxs::Union{Integer, AbstractVector{<:Integer}},
        best_dists::Union{Number, AbstractVector},
        ::Union{Nothing, AbstractVector},
        skip::F,
        self_idx::Int = 0
    ) where {V, F}

    return knn_kernel!(tree, point, best_idxs, best_dists, skip, false, self_idx)
end

function knn_kernel!(
        tree::BruteTree{V},
        point::AbstractVector,
        best_idxs::Union{Integer, AbstractVector{<:Integer}},
        best_dists::Union{Number, AbstractVector},
        skip::F,
        dedup::Bool,
        self_idx::Int = 0
    ) where {V, F}
    best_dist_1 = first(best_dists)
    for i in 1:length(tree.data)
        if i == self_idx || skip(i)
            continue
        end

        dist_d = evaluate(tree.metric, tree.data[i], point)
        if dist_d < best_dist_1
            best_idxs, best_dists = add_neighbor!(best_idxs, best_dists, i, dist_d, dedup)
            best_dist_1 = first(best_dists)
        end
    end
    return best_idxs, best_dists
end

function _inrange(
        tree::BruteTree,
        point::AbstractVector,
        radius::Number,
        idx_in_ball::IndexSink,
        skip::F,
    ) where {F}
    return inrange_kernel!(tree, point, radius, idx_in_ball, skip, nothing)
end


function inrange_kernel!(
        tree::BruteTree,
        point::AbstractVector,
        r::Number,
        idx_in_ball::IndexSink,
        skip::F,
        dedup::MaybeBitSet
    ) where {F}
    count = 0
    has_set = dedup !== nothing
    for i in 1:length(tree.data)
        if skip(i)
            continue
        end
        d = evaluate(tree.metric, tree.data[i], point)
        if d <= r
            if has_set && i in dedup
                continue
            end
            has_set && push!(dedup, i)
            count += 1
            idx_in_ball !== nothing && push!(idx_in_ball, i)
        end
    end
    return count
end

function _inrange_pairs(tree::BruteTree{V}, radius::Number, skip::F) where {V, F}
    pairs = NTuple{2, Int}[]
    for i in 1:length(tree.data)
        skip(i) && continue
        for j in (i + 1):length(tree.data)
            skip(j) && continue
            d = evaluate(tree.metric, tree.data[i], tree.data[j])
            if d <= radius
                push!(pairs, (i, j))
            end
        end
    end
    return pairs
end
