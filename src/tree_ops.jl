const MaybeBitSet = Union{Nothing, BitSet}

# Where a range search puts the points it finds: nowhere (they are only
# counted), in a vector, or to a function that is called for every point.
# `dist` maps a stored point to its distance, which is then passed to the
# function as well. It is `nothing` if the function only takes the index.
struct IndexCallback{F, T <: NNTree, D}
    f::F
    tree::T
    dist::D
end
IndexCallback(f, tree) = IndexCallback(f, tree, nothing)
const IndexSink = Union{Nothing, Vector{<:Integer}, IndexCallback}

# The searches produce indices into the data of the tree, which the callback
# gets as indices into the original data.
@inline function Base.push!(sink::IndexCallback, i::Integer)
    tree = sink.tree
    orig_idx = tree.reordered ? tree.indices[i] : Int(i)
    if sink.dist === nothing
        sink.f(orig_idx)
    else
        sink.f(orig_idx, sink.dist(@inbounds tree.data[i]))
    end
    return sink
end

# The distance from a stored point to the query point of a range search
struct PointDistance{M, P}
    metric::M
    point::P
end
@inline (d::PointDistance)(x) = evaluate(d.metric, x, d.point)

range_distance(tree::NNTree, point, radius) = PointDistance(tree.metric, point)

@inline function Base.append!(sink::IndexCallback, idxs)
    for i in idxs
        push!(sink, i)
    end
    return sink
end

# Helper functions to get node numbers and points
@inline getleft(i::Int) = 2i
@inline getright(i::Int) = 2i + 1
@inline getparent(i::Int) = div(i, 2)
@inline isleaf(n_internal_nodes::Int, idx::Int) = idx > n_internal_nodes

function Base.show(io::IO, tree::NNTree{V}) where {V}
    println(io, nameof(typeof(tree)))
    if hasfield(typeof(tree), :valid) && !tree.valid[]
        print(io, "  (invalid: storage was taken over by ", nameof(typeof(tree)), "!)")
        return
    end
    println(io, "  Number of points: ", length(tree.data))
    println(io, "  Dimensions: ", something(tree_dimension(tree), "unknown"))
    println(io, "  Element type: ", eltype(V))
    println(io, "  Metric: ", tree.metric)
    print(io,   "  Reordered: ", tree.reordered)
end

"""
    find_split(low, leafsize, n_p)

Return the index of the point that becomes the root of the current subtree.
The split follows two deterministic rules:

1. One of the child subtrees must contain an exact power-of-two number of
   leaves (so its structure is a perfect binary tree).
2. The left subtree receives at least as many points as the right subtree.

Because every leaf except the last contains `leafsize` points, these rules can
be satisfied with integer arithmetic alone.  The helper below derives the
number of leaves that must stay on the left, converts that to a point count,
and compensates for the single partially filled leaf if the left subtree owns
it.  `low` is the first index in the active range, i.e. the call site splits
`low:(low + n_p - 1)` at the position returned here.

Example: `leafsize = 4`, `n_p = 10`.  Then `n_leafs = 3`, `pow = 2`,
`half_pow = 1`, `left_leaves = clamp(3 - 1, 1, 2) = 2`, so `left_points = 8`.
Since the right subtree hosts the perfect half-row and the final leaf is only
two points large, we subtract `leafsize - last_node_size = 2` and end up with
`left_points = 6`, i.e. the left subtree receives indices `low:low+5` as
expected.
"""
function find_split(low, leafsize, n_p)

    # Number of leaves that cover the current range of points.
    n_leafs = ceil(Int, n_p / leafsize)

    # Largest power-of-two subtree that fits in `n_leafs`.
    k = floor(Integer, log2(n_leafs))
    pow = 2^k
    half_pow = max(1, pow >>> 1)

    # Keep as many leaves on the left as possible while ensuring at least a
    # `half_pow` block stays on the right.  The clamp captures both scenarios:
    #   - When `rest > half_pow`, it saturates at `pow` (Rule 1 satisfied by the
    #     left subtree).
    #   - When `rest ≤ half_pow`, it returns `n_leafs - half_pow` so the right
    #     subtree receives the perfect `half_pow` block.
    left_leaves = clamp(n_leafs - half_pow, half_pow, pow)
    left_points = left_leaves * leafsize

    # If the data does not fill the last leaf completely, the deficit is
    # `leafsize - last_node_size`.  That deficit belongs to the left subtree
    # exactly when we fall in the `rest ∈ (0, half_pow]` scenario (i.e. the
    # right subtree hosts the perfect block).
    rest = n_leafs - pow
    last_node_size = n_p % leafsize
    if last_node_size == 0
        last_node_size = leafsize
    end
    if rest != 0 && rest <= half_pow && last_node_size != leafsize
        left_points -= leafsize - last_node_size
    end

    return low + left_points
end

# Gets number of points in a leaf node, this is equal to leafsize for every node
# except the last node.
@inline function n_ps(idx::Int, td::TreeData)
    if idx != td.last_full_node
        return td.leafsize
    else
        return td.last_node_size
    end
end

# Returns the index for the first point for a given leaf node.
@inline function point_index(idx::Int, td::TreeData)
    if idx >= td.cross_node
        return td.offset_cross + idx * td.leafsize
    else
        return td.offset + idx * td.leafsize
    end
end

# Returns a range over the points in a leaf node with a given index
@inline function get_leaf_range(td::TreeData, index)
    p_index = point_index(index, td)
    n_p = n_ps(index, td)
    return p_index:p_index + n_p - 1
end

# Store all the points in a leaf node continuously in memory in data_reordered to improve cache locality.
# Also stores the mapping to get the index into the original data from the reordered data.
function reorder_data!(data_reordered::Vector{V}, data::AbstractVector{V}, index::Int,
                         indices::Vector{Int}, indices_reordered::Vector{Int}, tree_data::TreeData) where {V}

    for i in get_leaf_range(tree_data, index)
        idx = indices[i]
        data_reordered[i] = data[idx]
        # Saves the inverse n
        indices_reordered[i] = idx
    end
end

# Checks the distance function and add those points that are among the k best.
# Uses a heap for fast insertion.
#
# `dedup` is set by searches that can come across the same point more than once
# (the periodic images of a `PeriodicTree`), see `add_neighbor!`.
@inline function add_points_knn!(best_dists::Union{Number, AbstractVector},
                                 best_idxs::Union{Integer, AbstractVector{<:Integer}},
                                 tree::NNTree, index::Int, point::AbstractVector,
                                 do_end::Bool, skip::F,
                                 dedup::Bool, self_idx::Int=0) where {F}
    metric = tree.metric
    # Only take the square root of the distances that make it into the result
    defer_end = do_end && has_exact_eval_pow(metric)
    best_dist_1 = first(best_dists)
    threshold = defer_end ? eval_pow(metric, best_dist_1) : best_dist_1
    for z in get_leaf_range(tree.tree_data, index)
        orig_idx = tree.indices[z]
        if orig_idx == self_idx || skip(orig_idx)
            continue
        end
        idx = tree.reordered ? z : orig_idx
        dist_d = evaluate_maybe_end(metric, tree.data[idx], point, do_end && !defer_end)
        if dist_d < threshold
            if defer_end
                dist_end = eval_end(metric, dist_d)
                # Rounding in `eval_pow` can let a tie through
                dist_end < best_dist_1 || continue
                best_idxs, best_dists = add_neighbor!(best_idxs, best_dists, idx, dist_end, dedup)
            else
                best_idxs, best_dists = add_neighbor!(best_idxs, best_dists, idx, dist_d, dedup)
            end
            best_dist_1 = first(best_dists)
            threshold = defer_end ? eval_pow(metric, best_dist_1) : best_dist_1
        end
    end
    return best_idxs, best_dists
end

# Metrics for which `x < y` implies `eval_pow(x) <= eval_pow(y)` and
# `eval_pow(x) < eval_pow(y)` implies `eval_end(eval_pow(x)) <= y` in floating
# point arithmetic, such that distances can be compared before `eval_end`
# without missing a neighbor. Squaring and the square root are correctly
# rounded, general powers are not.
has_exact_eval_pow(::Metric) = false
has_exact_eval_pow(::Union{Euclidean, WeightedEuclidean}) = true

# Record the point `idx` at distance `dist`, which is closer than the current
# worst neighbor (the root of the heap).
@inline add_neighbor!(::Integer, ::Number, idx::Int, dist, ::Bool) = idx, dist

@inline function add_neighbor!(best_idxs::AbstractVector{<:Integer}, best_dists::AbstractVector,
                               idx::Int, dist, dedup::Bool)
    if dedup
        # The point might already be a neighbor through another periodic
        # image. Keep the smallest of its distances instead of adding it twice.
        pos = findfirst(==(idx), best_idxs)
        if pos !== nothing
            if dist < best_dists[pos]
                percolate_down!(best_dists, best_idxs, dist, idx, pos, length(best_dists))
            end
            return best_idxs, best_dists
        end
    end
    percolate_down!(best_dists, best_idxs, dist, idx)
    return best_idxs, best_dists
end

# Add those points in the leaf node that are within range.
# TODO: If we have a distance function that is incrementally increased
# as we sum over the dimensions (like the Minkowski norms) then we could
# stop computing the distance function as soon as we reach the desired radius.
# This will probably prevent SIMD and other optimizations so some care is needed
# to evaluate if it is worth it.
@inline function add_points_inrange!(idx_in_ball::Union{AbstractVector{<:Integer}, IndexSink}, tree::NNTree,
                                     index::Int, point::AbstractVector, r::Number, skip::F,
                                     dedup::MaybeBitSet) where {F}
    leaf_range = get_leaf_range(tree.tree_data, index)
    if idx_in_ball isa AbstractVector && dedup === nothing && length(leaf_range) <= 64
        return add_points_inrange_branchless!(idx_in_ball, tree, leaf_range, point, r, skip)
    end
    count = 0
    has_set = dedup !== nothing
    for z in leaf_range
        if skip(tree.indices[z])
            continue
        end
        idx = tree.reordered ? z : tree.indices[z]
        if check_in_range(tree.metric, tree.data[idx], point, r)
            if has_set && idx in dedup
                continue
            end
            has_set && push!(dedup, idx)
            count += 1
            idx_in_ball !== nothing && push!(idx_in_ball, idx)
        end
    end
    return count
end

# Whether a point is in range is close to a coin flip in the leaves at the
# boundary of the search region, which makes a branch on it expensive, while in
# the other leaves that are visited usually no point at all is in range.
# Handle both well by first recording the outcome of the range checks in a
# bitmask, which needs no branch per point. If any point is in range, a second
# pass stores every index but only advances the write position past those in
# range, again without branching.
@inline function add_points_inrange_branchless!(idx_in_ball::AbstractVector{<:Integer}, tree::NNTree,
                                                leaf_range::UnitRange{Int}, point::AbstractVector,
                                                r::Number, skip::F) where {F}
    mask = zero(UInt64)
    bit = one(UInt64)
    for z in leaf_range
        idx = tree.reordered ? z : tree.indices[z]
        in_range = !skip(tree.indices[z]) && check_in_range(tree.metric, tree.data[idx], point, r)
        mask |= ifelse(in_range, bit, zero(UInt64))
        bit <<= 1
    end
    mask == 0 && return 0
    count = count_ones(mask)
    n = length(idx_in_ball)
    resize!(idx_in_ball, n + length(leaf_range))
    for z in leaf_range
        @inbounds idx_in_ball[n + 1] = tree.reordered ? z : tree.indices[z]
        n += (mask & 1) % Int
        mask >>= 1
    end
    resize!(idx_in_ball, n)
    return count
end

function check_in_range(metric::Metric, x1, x2, r)
    evaluate(metric, x1, x2) <= r
end

function check_in_range(metric::MinkowskiMetric, x1, x2, r)
    evaluate_maybe_end(metric, x1, x2, false) <= r
end


# Add all points in this subtree since we have determined
# they are all within the desired range
function addall(tree::NNTree, index::Int, idx_in_ball::IndexSink, skip::F,
                dedup::MaybeBitSet) where {F}
    range = subtree_range(tree.tree_data, index)
    if skip === Returns(false) && dedup === nothing
        if idx_in_ball !== nothing
            append!(idx_in_ball, tree.reordered ? range : view(tree.indices, range))
        end
        return length(range)
    end
    count = 0
    has_set = dedup !== nothing
    for z in range
        if skip(tree.indices[z])
            continue
        end
        idx = tree.reordered ? z : tree.indices[z]
        if has_set && idx in dedup
            continue
        end
        has_set && push!(dedup, idx)
        count += 1
        idx_in_ball !== nothing && push!(idx_in_ball, idx)
    end
    return count
end
