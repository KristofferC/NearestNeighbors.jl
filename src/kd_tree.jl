struct KDTree{V <: AbstractVector, M <: MinkowskiMetric, T, TH} <: NNTree{V,M}
    data::Vector{V}
    hyper_rec::HyperRectangle{TH}
    indices::Vector{Int}
    metric::M
    split_vals::Vector{T}
    split_dims::Vector{UInt16}
    tree_data::TreeData
    reordered::Bool
    valid::Base.RefValue{Bool} # set to false when the storage is taken over by KDTree!
end

@inline check_valid(tree::KDTree) = tree.valid[] ? nothing : throw_consumed(tree)


"""
    KDTree(data [, metric = Euclidean(); leafsize = 25, reorder = true]) -> kdtree

Creates a `KDTree` from the data using the given `metric` and `leafsize`.

# Arguments
- `data`: Point data as a matrix of size `nd × np` or vector of vectors
- `metric`: Distance metric to use (must be a `MinkowskiMetric` like `Euclidean`, `Chebyshev`, `Minkowski`, or `Cityblock`). Default: `Euclidean()`
- `leafsize`: Number of points at which to stop splitting the tree. Default: `25`
- `reorder`: If `true`, reorder data to improve cache locality. Default: `true`

# Returns
- `kdtree`: A `KDTree` instance

KDTree works best for low-dimensional data with axis-aligned metrics.
"""
function KDTree(data::AbstractVector{V},
                metric::M = Euclidean();
                leafsize::Int = 25,
                storedata::Bool = true,
                reorder::Bool = true,
                reorderbuffer::Vector{V} = Vector{V}(),
                parallel::Bool = Threads.nthreads() > 1) where {V <: AbstractArray, M <: MinkowskiMetric}
    reorder = !isempty(reorderbuffer) || (storedata ? reorder : false)
    _kdtree_rebuild(data, metric, Vector{Int}(), Vector{eltype(V)}(), Vector{UInt16}(),
                    reorderbuffer, leafsize, storedata, reorder, parallel)
end

"""
    KDTree!(old_tree::KDTree, data [, metric = old_tree.metric; leafsize, reorder, parallel]) -> kdtree

Like [`KDTree`](@ref) but takes ownership of the internal storage of `old_tree`
and reuses it to build the new tree, avoiding most allocations when a tree is
rebuilt repeatedly, e.g. every step of a simulation. `old_tree` is invalidated
by this call and trying to use it afterwards throws an error.

`data` must be an array independent of `old_tree`'s storage; in particular,
passing `old_tree.data` is an error.

See also: [`BallTree!`](@ref), [`BruteTree!`](@ref).
"""
function KDTree!(old_tree::KDTree{V},
                 data::AbstractVector{V},
                 metric::M = old_tree.metric;
                 leafsize::Int = old_tree.tree_data.leafsize < 1 ? 25 : old_tree.tree_data.leafsize,
                 reorder::Bool = old_tree.reordered,
                 parallel::Bool = Threads.nthreads() > 1) where {V <: AbstractArray, M <: MinkowskiMetric}
    check_valid(old_tree)
    old_tree.valid[] = false
    reorderbuffer = harvest_reorderbuffer(old_tree, data, reorder)
    _kdtree_rebuild(data, metric, old_tree.indices, old_tree.split_vals, old_tree.split_dims,
                    reorderbuffer, leafsize, true, reorder, parallel)
end

# Shared build core for `KDTree` and `KDTree!`: the caller provides the storage
# (freshly allocated or recycled from an old tree), the core (re)sizes and
# initializes it, builds the tree and assembles the final object.
function _kdtree_rebuild(data::AbstractVector{V}, metric::MinkowskiMetric,
                         indices::Vector{Int}, split_vals::Vector, split_dims::Vector{UInt16},
                         reorderbuffer::Vector{V}, leafsize::Int, storedata::Bool,
                         reorder::Bool, parallel::Bool) where {V}
    # Reject data containing NaNs early to avoid undefined behaviour later on.
    # (Points at infinity are allowed: they only disable pruning of the
    # subtrees that contain them.)
    check_for_nan(data)
    check_metric_dimension(metric, V)

    tree_data = TreeData(data, leafsize)
    n_p = length(data)

    resize!(indices, n_p)
    indices .= 1:n_p
    resize!(split_vals, tree_data.n_internal_nodes)
    resize!(split_dims, tree_data.n_internal_nodes)

    if reorder
        data_reordered = resize!(reorderbuffer, n_p)
        # The reordered indices can alias the working `indices`: during the
        # build each leaf range is written exactly once with `indices[i]` at
        # the same position `i` and is never touched again afterwards.
        indices_reordered = indices
    else
        # Dummy variables
        data_reordered = Vector{V}()
        indices_reordered = Vector{Int}()
    end

    # Create first bounding hyper rectangle that bounds all the input points
    hyper_rec = compute_bbox(data)

    # Scratch space for the coordinates that the nodes are split along
    keys = Vector{eltype(V)}(undef, n_p)

    # Call the recursive KDTree builder
    build_KDTree(1, data, data_reordered, hyper_rec, split_vals, split_dims, indices, indices_reordered,
                 keys, 1:n_p, tree_data, reorder, parallel)
    if reorder
        data = data_reordered
    end

    KDTree(storedata ? data : similar(data, 0), hyper_rec, indices, metric, split_vals, split_dims, tree_data, reorder, Ref(true))
end

function KDTree(data::AbstractVecOrMat{T},
                 metric::M = Euclidean();
                 leafsize::Int = 25,
                 storedata::Bool = true,
                 reorder::Bool = true,
                 reorderbuffer::Matrix{T} = Matrix{T}(undef, 0, 0),
                 parallel::Bool = Threads.nthreads() > 1) where {T <: Number, M <: MinkowskiMetric}
    dim = size(data, 1)
    points = copy_svec(T, data, Val(dim))
    if isempty(reorderbuffer)
        reorderbuffer_points = Vector{SVector{dim,T}}()
    else
        size(reorderbuffer) == (dim, size(data, 2)) ||
            throw(DimensionMismatch("reorderbuffer must have the same size as data"))
        reorderbuffer_points = Vector{SVector{dim,T}}(undef, size(data, 2))
    end
    tree = KDTree(points, metric; leafsize, storedata, reorder,
           reorderbuffer = reorderbuffer_points, parallel)
    if !isempty(reorderbuffer)
        for j in axes(reorderbuffer, 2), i in axes(reorderbuffer, 1)
            reorderbuffer[i, j] = reorderbuffer_points[j][i]
        end
    end
    return tree
end

function build_KDTree(index::Int,
                      data::AbstractVector{V},
                      data_reordered::Vector{V},
                      hyper_rec::HyperRectangle,
                      split_vals::Vector{T},
                      split_dims::Vector{UInt16},
                      indices::Vector{Int},
                      indices_reordered::Vector{Int},
                      keys::Vector,
                      range,
                      tree_data::TreeData,
                      reorder::Bool,
                      parallel::Bool) where {V <: AbstractVector, T}
    n_p = length(range) # Points left
    if n_p <= tree_data.leafsize
        if reorder
            reorder_data!(data_reordered, data, index, indices, indices_reordered, tree_data)
        end
        return
    end

    mid_idx = find_split(first(range), tree_data.leafsize, n_p)

    split_dim = argmax(d -> hyper_rec.maxes[d] - hyper_rec.mins[d], 1:length(V))

    gather_keys!(keys, data, indices, range, split_dim)
    select_keys!(keys, indices, mid_idx, first(range), last(range))

    split_val = keys[mid_idx]

    split_vals[index] = split_val
    split_dims[index] = split_dim

    hyper_rec_left, hyper_rec_right = split_hyperrectangle(hyper_rec, split_dim, split_val)

    parallel_threshold = 10 * tree_data.leafsize

    if parallel && Threads.nthreads() > 1 && n_p > parallel_threshold
        left_task = Threads.@spawn build_KDTree(getleft(index), data, data_reordered, hyper_rec_left, split_vals, split_dims,
                                                indices, indices_reordered, keys, first(range):mid_idx - 1, tree_data, reorder, parallel)

        build_KDTree(getright(index), data, data_reordered, hyper_rec_right, split_vals, split_dims,
                    indices, indices_reordered, keys, mid_idx:last(range), tree_data, reorder, parallel)

        fetch(left_task)
    else
        build_KDTree(getleft(index), data, data_reordered, hyper_rec_left, split_vals, split_dims,
                    indices, indices_reordered, keys, first(range):mid_idx - 1, tree_data, reorder, parallel)

        build_KDTree(getright(index), data, data_reordered, hyper_rec_right, split_vals, split_dims,
                    indices, indices_reordered, keys, mid_idx:last(range), tree_data, reorder, parallel)
    end
end


function _knn(tree::KDTree,
              point::AbstractVector,
              best_idxs::Union{Integer, AbstractVector{<:Integer}},
              best_dists::Union{Number, AbstractVector},
              best_dists_final::Union{Nothing, AbstractVector},
              skip::F,
              self_idx::Int=0) where {F}
    init_min = get_min_distance_no_end(tree.metric, tree.hyper_rec, point)
    best_idxs, best_dists = knn_kernel!(tree, point, best_idxs, best_dists, init_min, skip, false, self_idx)
    best_dists isa Number && return best_idxs, eval_end(tree.metric, best_dists)
    @simd for i in eachindex(best_dists)
        @inbounds best_dists_final[i] = eval_end(tree.metric, best_dists[i])
    end
    return best_idxs, best_dists_final
end

# Search the whole tree, `init_min` being the distance from `point` to the
# bounding box of the tree.
@inline function knn_kernel!(tree::KDTree, point::AbstractVector,
                             best_idxs::Union{Integer, AbstractVector{<:Integer}},
                             best_dists::Union{Number, AbstractVector},
                             init_min, skip::F, dedup::Bool, self_idx::Int) where {F}
    side_dists = get_min_distance_contributions(tree.metric, tree.hyper_rec, point)
    return knn_kernel!(tree, 1, point, best_idxs, best_dists, init_min, side_dists, skip, dedup, self_idx)
end

# `min_dist` is the smallest possible distance from `point` to the region of
# the node `index` and `side_dists` what each dimension contributes to it. A
# child region differs from that of its parent only along the split dimension,
# which makes that all that is needed to update `min_dist` on the way down,
# without keeping track of the region itself.
function knn_kernel!(tree::KDTree{V},
                        index::Int,
                        point::AbstractVector,
                        best_idxs::Union{Integer, AbstractVector{<:Integer}},
                        best_dists::Union{Number, AbstractVector},
                        min_dist,
                        side_dists::SVector,
                        skip::F,
                        dedup::Bool,
                        self_idx::Int=0) where {V, F}
    # At a leaf node. Go through all points in node and add those in range
    if isleaf(tree.tree_data.n_internal_nodes, index)
        return add_points_knn!(best_dists, best_idxs, tree, index, point, false, skip, dedup, self_idx)
    end

    split_dim = Int(tree.split_dims[index]) # Int: setindex on SVector requires Int on older StaticArrays
    split_diff = point[split_dim] - tree.split_vals[index]
    # Point is to the right of the split value
    if split_diff > zero(split_diff)
        close = getright(index)
        far = getleft(index)
    else
        close = getleft(index)
        far = getright(index)
    end
    # Always call closer sub tree, its region is as close to the point as this one
    best_idxs, best_dists = knn_kernel!(tree, close, point, best_idxs, best_dists, min_dist, side_dists, skip, dedup, self_idx)

    # The far region starts at the split plane
    M = tree.metric
    split_diff_pow = eval_pow(M, split_diff)
    if M isa Chebyshev
        new_min = max(min_dist, split_diff_pow)
    else
        new_min = min_dist + eval_diff(M, split_diff_pow, side_dists[split_dim], split_dim)
    end

    best_dist_1 = first(best_dists)
    # Written as `!(a >= b)` instead of `a < b` so that a NaN bound never prunes
    if !(new_min >= best_dist_1)
        side_dists_far = setindex(side_dists, split_diff_pow, split_dim)
        best_idxs, best_dists = knn_kernel!(tree, far, point, best_idxs, best_dists, new_min, side_dists_far, skip, dedup, self_idx)
    end
    return best_idxs, best_dists
end

function _inrange(
        tree::KDTree,
        point::AbstractVector,
        radius::Number,
        idx_in_ball::Union{Nothing, Vector{<:Integer}},
        skip::F) where {F}
    init_min = get_min_distance_no_end(tree.metric, tree.hyper_rec, point)
    init_max_contribs = get_max_distance_contributions(tree.metric, tree.hyper_rec, point)
    init_max = tree.metric isa Chebyshev ? maximum(init_max_contribs) : sum(init_max_contribs)
    return inrange_kernel!(
        tree, 1, point, eval_pow(tree.metric, radius), idx_in_ball,
        tree.hyper_rec, init_min, init_max_contribs, init_max, skip, nothing)
end


# Explicitly check the distance between leaf node and point while traversing
function inrange_kernel!(
        tree::KDTree,
        index::Int,
        point::AbstractVector,
        r::Number,
        idx_in_ball::Union{Nothing, Vector{<:Integer}},
        hyper_rec::HyperRectangle,
        min_dist,
        max_dist_contribs::SVector,
        max_dist,
        skip::F,
        dedup::MaybeBitSet) where {F}
    # Point is outside hyper rectangle, skip the whole sub tree
    if min_dist > r
        return 0
    end

    if max_dist < r
        return addall(tree, index, idx_in_ball, skip, dedup)
    end

    # At a leaf node. Go through all points in node and add those in range
    if isleaf(tree.tree_data.n_internal_nodes, index)
        return add_points_inrange!(idx_in_ball, tree, index, point, r, skip, dedup)
    end

    split_val = tree.split_vals[index]
    split_dim = Int(tree.split_dims[index]) # Int: setindex on SVector requires Int on older StaticArrays
    p_dim = point[split_dim]
    split_diff = p_dim - split_val

    count = 0

    left_region, right_region = split_hyperrectangle(hyper_rec, split_dim, split_val)
    left_idx = getleft(index)
    right_idx = getright(index)
    if split_diff > zero(split_diff) # Point is to the right of the split value
        close = right_idx
        far = left_idx
        hyper_rec_far = left_region
        hyper_rec_close = right_region
    else # Point is to the left of the split value
        close = left_idx
        far = right_idx
        hyper_rec_far = right_region
        hyper_rec_close = left_region
    end
    # Compute contributions for both close and far subtrees
    M = tree.metric
    old_contrib = max_dist_contribs[split_dim]
    if split_diff > zero(split_diff)
        # Point is to the right
        # Close subtree: split_val as new min, far subtree: split_val as new max
        new_contrib_close = get_max_distance_contribution_single(M, point[split_dim], split_val, hyper_rec.maxes[split_dim], split_dim)
        new_contrib_far = get_max_distance_contribution_single(M, point[split_dim], hyper_rec.mins[split_dim], split_val, split_dim)
    else
        # Point is to the left
        # Close subtree: split_val as new max, far subtree: split_val as new min
        new_contrib_close = get_max_distance_contribution_single(M, point[split_dim], hyper_rec.mins[split_dim], split_val, split_dim)
        new_contrib_far = get_max_distance_contribution_single(M, point[split_dim], split_val, hyper_rec.maxes[split_dim], split_dim)
    end

    # Update contributions and distances for close subtree
    new_max_contribs_close = setindex(max_dist_contribs, new_contrib_close, split_dim)
    new_max_dist_close = M isa Chebyshev ? maximum(new_max_contribs_close) : max_dist - old_contrib + new_contrib_close

    # Call closer sub tree
    count += inrange_kernel!(tree, close, point, r, idx_in_ball, hyper_rec_close, min_dist, new_max_contribs_close, new_max_dist_close, skip, dedup)

    # Compute new min distance for far subtree
    new_min = M isa Chebyshev ? get_min_distance_no_end(M, hyper_rec_far, point) : update_new_min(M, min_dist, hyper_rec, p_dim, split_dim, split_val)

    # Update contributions and distances for far subtree
    new_max_contribs_far = setindex(max_dist_contribs, new_contrib_far, split_dim)
    new_max_dist_far = M isa Chebyshev ? maximum(new_max_contribs_far) : max_dist - old_contrib + new_contrib_far

    # Call further sub tree
    count += inrange_kernel!(tree, far, point, r, idx_in_ball, hyper_rec_far, new_min, new_max_contribs_far, new_max_dist_far, skip, dedup)
    return count
end
# Self-query functions for finding all pairs within a tree


@inline function _order_pair(idx1::Int, rect1::HyperRectangle, idx2::Int, rect2::HyperRectangle)
    if idx1 <= idx2
        return idx1, rect1, idx2, rect2
    else
        return idx2, rect2, idx1, rect1
    end
end

function _inrange_kdtree_self!(results,
        tree::KDTree,
        idx::Int,
        rect::HyperRectangle,
        other_idx::Int,
        other_rect::HyperRectangle,
        r::Number,
        skip::F) where {F}
    idx, rect, other_idx, other_rect = _order_pair(idx, rect, other_idx, other_rect)

    min_dist, max_dist = get_min_max_distance(tree.metric, rect, other_rect)
    if min_dist > r
        return
    elseif max_dist < r
        _addall_kdtree_self!(results, tree, idx, other_idx, skip)
        return
    end

    leaf_here = isleaf(tree.tree_data.n_internal_nodes, idx)
    leaf_other = isleaf(tree.tree_data.n_internal_nodes, other_idx)
    if leaf_here
        if leaf_other
            _add_kdtree_self_leaf_pairs!(results, tree, idx, other_idx, r, skip)
        else
            left_other, right_other = split_hyperrectangle(other_rect, Int(tree.split_dims[other_idx]), tree.split_vals[other_idx])
            _inrange_kdtree_self!(results, tree, idx, rect, getleft(other_idx), left_other, r, skip)
            _inrange_kdtree_self!(results, tree, idx, rect, getright(other_idx), right_other, r, skip)
        end
    else
        left_rect, right_rect = split_hyperrectangle(rect, Int(tree.split_dims[idx]), tree.split_vals[idx])
        if leaf_other
            _inrange_kdtree_self!(results, tree, getleft(idx), left_rect, other_idx, other_rect, r, skip)
            _inrange_kdtree_self!(results, tree, getright(idx), right_rect, other_idx, other_rect, r, skip)
        else
            left_other, right_other = split_hyperrectangle(other_rect, Int(tree.split_dims[other_idx]), tree.split_vals[other_idx])
            if idx == other_idx
                _inrange_kdtree_self!(results, tree, getleft(idx), left_rect, getleft(other_idx), left_other, r, skip)
                _inrange_kdtree_self!(results, tree, getleft(idx), left_rect, getright(other_idx), right_other, r, skip)
                _inrange_kdtree_self!(results, tree, getright(idx), right_rect, getright(other_idx), right_other, r, skip)
            else
                _inrange_kdtree_self!(results, tree, getleft(idx), left_rect, getleft(other_idx), left_other, r, skip)
                _inrange_kdtree_self!(results, tree, getleft(idx), left_rect, getright(other_idx), right_other, r, skip)
                _inrange_kdtree_self!(results, tree, getright(idx), right_rect, getleft(other_idx), left_other, r, skip)
                _inrange_kdtree_self!(results, tree, getright(idx), right_rect, getright(other_idx), right_other, r, skip)
            end
        end
    end
    return
end

# Add all pairs between two leaves when their rectangles are fully enclosed by the search radius
function _addall_kdtree_self_leaf_pairs!(results, tree::KDTree, leaf_idx::Int, other_leaf_idx::Int, skip)
    point_range = get_leaf_range(tree.tree_data, leaf_idx)
    if leaf_idx == other_leaf_idx
        @inbounds for i in point_range
            idx_i = tree.indices[i]
            skip(idx_i) && continue
            for j in (i + 1):last(point_range)
                idx_j = tree.indices[j]
                if skip(idx_j)
                    continue
                end
                a, b = idx_i < idx_j ? (idx_i, idx_j) : (idx_j, idx_i)
                push!(results, (a, b))
            end
        end
    else
        query_range = get_leaf_range(tree.tree_data, other_leaf_idx)
        @inbounds for i in point_range
            idx_i = tree.indices[i]
            skip(idx_i) && continue
            for j in query_range
                idx_j = tree.indices[j]
                if skip(idx_j)
                    continue
                end
                a, b = idx_i < idx_j ? (idx_i, idx_j) : (idx_j, idx_i)
                push!(results, (a, b))
            end
        end
    end
    return
end

# Add only those pairs between two leaves that are within the radius when bounds intersect but aren’t fully enclosed
function _add_kdtree_self_leaf_pairs!(results, tree::KDTree, leaf_idx::Int, other_leaf_idx::Int, r::Number, skip)
    point_range = get_leaf_range(tree.tree_data, leaf_idx)
    if leaf_idx == other_leaf_idx
        @inbounds for i in point_range
            idx_i = tree.indices[i]
            skip(idx_i) && continue
            point_i = tree.data[tree.reordered ? i : tree.indices[i]]
            for j in (i + 1):last(point_range)
                idx_j = tree.indices[j]
                if skip(idx_j)
                    continue
                end
                if evaluate_maybe_end(tree.metric, point_i, tree.data[tree.reordered ? j : tree.indices[j]], false) <= r
                    a, b = idx_i < idx_j ? (idx_i, idx_j) : (idx_j, idx_i)
                    push!(results, (a, b))
                end
            end
        end
    else
        query_range = get_leaf_range(tree.tree_data, other_leaf_idx)
        @inbounds for i in point_range
            idx_i = tree.indices[i]
            skip(idx_i) && continue
            point_i = tree.data[tree.reordered ? i : tree.indices[i]]
            for j in query_range
                idx_j = tree.indices[j]
                if skip(idx_j)
                    continue
                end
                if evaluate_maybe_end(tree.metric, point_i, tree.data[tree.reordered ? j : tree.indices[j]], false) <= r
                    a, b = idx_i < idx_j ? (idx_i, idx_j) : (idx_j, idx_i)
                    push!(results, (a, b))
                end
            end
        end
    end
    return
end

# Add all pairs from two subtrees without distance checks once both rectangles are fully inside the radius
function _addall_kdtree_self!(results, tree::KDTree, idx::Int, other_idx::Int, skip::F) where {F}
    leaf_here = isleaf(tree.tree_data.n_internal_nodes, idx)
    leaf_other = isleaf(tree.tree_data.n_internal_nodes, other_idx)
    if leaf_here
        if leaf_other
            _addall_kdtree_self_leaf_pairs!(results, tree, idx, other_idx, skip)
        else
            _addall_kdtree_self!(results, tree, idx, getleft(other_idx), skip)
            _addall_kdtree_self!(results, tree, idx, getright(other_idx), skip)
        end
    else
        if leaf_other
            _addall_kdtree_self!(results, tree, getleft(idx), other_idx, skip)
            _addall_kdtree_self!(results, tree, getright(idx), other_idx, skip)
        else
            _addall_kdtree_self!(results, tree, getleft(idx), getleft(other_idx), skip)
            _addall_kdtree_self!(results, tree, getleft(idx), getright(other_idx), skip)
            if idx == other_idx
                _addall_kdtree_self!(results, tree, getright(idx), getright(other_idx), skip)
            else
                _addall_kdtree_self!(results, tree, getright(idx), getleft(other_idx), skip)
                _addall_kdtree_self!(results, tree, getright(idx), getright(other_idx), skip)
            end
        end
    end
    return
end

function _inrange_pairs(tree::KDTree{V}, radius::Number, sortres, skip::F) where {V, F}
    isempty(tree.data) && return NTuple{2,Int}[]
    pairs = NTuple{2,Int}[]
    root_rect = tree.hyper_rec
    _inrange_kdtree_self!(pairs, tree, 1, root_rect, 1, root_rect, eval_pow(tree.metric, radius), skip)
    sortres && sort!(pairs)
    return pairs
end
