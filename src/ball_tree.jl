# A BallTree (also called Metric tree) is a tree that is created
# from successively splitting points into surrounding hyper spheres
# whose radii are determined from the given metric.
# The tree uses the triangle inequality to prune the search space
# when finding the neighbors to a point.
struct BallTree{V <: AbstractVector,N,T,M <: Metric} <: NNTree{V,M}
    data::Vector{V}
    hyper_spheres::Vector{HyperSphere{N,T}} # Each hyper sphere bounds its children
    indices::Vector{Int}                  # Translates from tree index -> point index
    metric::M                             # Metric used for tree
    tree_data::TreeData                   # Some constants needed
    reordered::Bool                       # If the data has been reordered
    valid::Base.RefValue{Bool}            # Set to false when the storage is taken over by BallTree!
end

@inline check_valid(tree::BallTree) = tree.valid[] ? nothing : throw_consumed(tree)


"""
    BallTree(data [, metric = Euclidean(); leafsize = 25, reorder = true])::BallTree

Creates a `BallTree` from the data using the given `metric` and `leafsize`.

# Arguments
- `data`: Point data as a matrix of size `nd × np` or vector of vectors
- `metric`: Distance metric to use (can be any `Metric` from Distances.jl). Default: `Euclidean()`
- `leafsize`: Number of points at which to stop splitting the tree. Default: `25`
- `reorder`: If `true`, reorder data to improve cache locality. Default: `true`

# Returns
- `balltree`: A `BallTree` instance

BallTree works with any metric. For the metrics that a `KDTree` supports, the
`KDTree` is usually faster.
"""
function BallTree(data::AbstractVector{V},
                  metric::Metric = Euclidean();
                  leafsize::Int = 25,
                  reorder::Bool = true,
                  storedata::Bool = true,
                  reorderbuffer::Vector{V} = Vector{V}(),
                  parallel::Bool = Threads.nthreads() > 1) where {V <: AbstractArray}
    reorder = !isempty(reorderbuffer) || (storedata ? reorder : false)
    # Bottom up creation of hyper spheres so need spheres even for leafs.
    # Use the float type since sphere centers are centroids (non-integer even for integer data)
    hyper_spheres = Vector{HyperSphere{length(V),get_T(eltype(V))}}()
    _balltree_rebuild(data, metric, hyper_spheres, Vector{Int}(),
                      reorderbuffer, leafsize, storedata, reorder, parallel)
end

"""
    BallTree!(old_tree::BallTree, data [, metric = old_tree.metric; leafsize, reorder, parallel]) -> balltree

Like [`BallTree`](@ref) but takes ownership of the internal storage of `old_tree`
and reuses it to build the new tree, avoiding most allocations when a tree is
rebuilt repeatedly, e.g. every step of a simulation. `old_tree` is invalidated
by this call and trying to use it afterwards throws an error.

`data` must be an array independent of `old_tree`'s storage; in particular,
passing `old_tree.data` is an error.

See also: [`KDTree!`](@ref), [`BruteTree!`](@ref).
"""
BallTree!(old_tree::BallTree, data::AbstractMatrix{<:Number}, args...; kwargs...) =
    BallTree!(old_tree, matrix_to_points(old_tree, data), args...; kwargs...)

function BallTree!(old_tree::BallTree{V},
                   data::AbstractVector{V},
                   metric::Metric = old_tree.metric;
                   leafsize::Int = old_tree.tree_data.leafsize < 1 ? 25 : old_tree.tree_data.leafsize,
                   reorder::Bool = old_tree.reordered,
                   parallel::Bool = Threads.nthreads() > 1) where {V <: AbstractArray}
    check_valid(old_tree)
    old_tree.valid[] = false
    reorderbuffer = harvest_reorderbuffer(old_tree, data, reorder)
    _balltree_rebuild(data, metric, old_tree.hyper_spheres, old_tree.indices,
                      reorderbuffer, leafsize, true, reorder, parallel)
end

# Shared build core for `BallTree` and `BallTree!`: the caller provides the
# storage (freshly allocated or recycled from an old tree), the core (re)sizes
# and initializes it, builds the tree and assembles the final object.
function _balltree_rebuild(data::AbstractVector{V}, metric::Metric,
                           hyper_spheres::Vector{<:HyperSphere}, indices::Vector{Int},
                           reorderbuffer::Vector{V}, leafsize::Int, storedata::Bool,
                           reorder::Bool, parallel::Bool) where {V}
    # Reject data containing NaNs early to avoid undefined behaviour later on.
    # (Points at infinity are allowed: they only disable pruning of the
    # subtrees that contain them, see create_bsphere.)
    check_for_nan(data)
    check_metric_dimension(metric, V)

    tree_data = TreeData(data, leafsize)
    n_p = length(data)

    resize!(indices, n_p)
    indices .= 1:n_p
    resize!(hyper_spheres, tree_data.n_internal_nodes + tree_data.n_leafs)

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

    if n_p > 0
        # Scratch space for the coordinates that the nodes are split along
        keys = Vector{eltype(V)}(undef, n_p)

        # Call the recursive BallTree builder
        build_BallTree(1, data, data_reordered, hyper_spheres, metric, indices, indices_reordered,
                       keys, 1:n_p, tree_data, reorder, parallel)
    end

    if reorder
        data = data_reordered
    end

    BallTree(storedata ? data : similar(data, 0), hyper_spheres, indices, metric, tree_data, reorder, Ref(true))
end

function BallTree(data::AbstractVecOrMat{T},
                  metric::Metric = Euclidean();
                  leafsize::Int = 25,
                  storedata::Bool = true,
                  reorder::Bool = true,
                  reorderbuffer::Matrix{T} = Matrix{T}(undef, 0, 0),
                  parallel::Bool = Threads.nthreads() > 1) where {T <: Number}
    dim = size(data, 1)
    points = copy_svec(T, data, Val(dim))
    if isempty(reorderbuffer)
        reorderbuffer_points = Vector{SVector{dim,T}}()
    else
        size(reorderbuffer) == (dim, size(data, 2)) ||
            throw(DimensionMismatch("reorderbuffer must have the same size as data"))
        reorderbuffer_points = Vector{SVector{dim,T}}(undef, size(data, 2))
    end
    tree = BallTree(points, metric; leafsize, storedata, reorder,
            reorderbuffer = reorderbuffer_points, parallel)
    if !isempty(reorderbuffer)
        for j in axes(reorderbuffer, 2), i in axes(reorderbuffer, 1)
            reorderbuffer[i, j] = reorderbuffer_points[j][i]
        end
    end
    return tree
end

# Recursive function to build the tree.
function build_BallTree(index::Int,
                        data::AbstractVector{V},
                        data_reordered::Vector{V},
                        hyper_spheres::Vector{HyperSphere{N,T}},
                        metric::Metric,
                        indices::Vector{Int},
                        indices_reordered::Vector{Int},
                        keys::Vector,
                        range::UnitRange{Int},
                        tree_data::TreeData,
                        reorder::Bool,
                        parallel::Bool) where {V <: AbstractVector, N, T}

    n_points = length(range) # Points left
    if n_points <= tree_data.leafsize
        if reorder
            reorder_data!(data_reordered, data, index, indices, indices_reordered, tree_data)
        end
        # Create bounding sphere of points in leaf node by brute force
        hyper_spheres[index] = create_bsphere(data, metric, indices, range)
        return
    end

    # Find split such that one of the sub trees has 2^p points
    # and the left sub tree has more points
    mid_idx = find_split(first(range), tree_data.leafsize, n_points)

    # Brute force to find the dimension with the largest spread
    split_dim = find_largest_spread(data, indices, range)

    # Sort the data at the mid_idx boundary using the split_dim
    # to compare
    gather_keys!(keys, data, indices, range, split_dim)
    select_keys!(keys, indices, mid_idx, first(range), last(range))

    parallel_threshold = 10 * tree_data.leafsize

    if parallel && Threads.nthreads() > 1 && n_points > parallel_threshold
        left_task = Threads.@spawn build_BallTree(getleft(index), data, data_reordered, hyper_spheres, metric,
                                                  indices, indices_reordered, keys, first(range):mid_idx - 1,
                                                  tree_data, reorder, parallel)

        build_BallTree(getright(index), data, data_reordered, hyper_spheres, metric,
                      indices, indices_reordered, keys, mid_idx:last(range),
                      tree_data, reorder, parallel)

        wait(left_task)
    else
        build_BallTree(getleft(index), data, data_reordered, hyper_spheres, metric,
                       indices, indices_reordered, keys, first(range):mid_idx - 1,
                       tree_data, reorder, parallel)

        build_BallTree(getright(index), data, data_reordered, hyper_spheres, metric,
                      indices, indices_reordered, keys, mid_idx:last(range),
                      tree_data, reorder, parallel)
    end

    # Finally create the bounding hyper sphere from the points of the node.
    # The smallest sphere around the spheres of the two children would be
    # cheaper to compute, but it is considerably larger, which makes the
    # searches prune less. It is also not robust: rounding in its center can
    # leave points outside of it by more than its radius when the points are
    # far away from the origin compared to the distances between them.
    hyper_spheres[index] = create_bsphere(data, metric, indices, range)
end

function _knn(tree::BallTree,
              point::AbstractVector,
              best_idxs::Union{Integer, AbstractVector{<:Integer}},
              best_dists::Union{Number, AbstractVector},
              ::Union{Nothing, AbstractVector},
              skip::F,
              self_idx::Int=0) where {F}
    return knn_kernel!(tree, 1, point, best_idxs, best_dists, skip, false, self_idx)
end


function knn_kernel!(tree::BallTree{V},
                     index::Int,
                     point::AbstractArray,
                     best_idxs::Union{Integer, AbstractVector{<:Integer}},
                     best_dists::Union{Number, AbstractVector},
                     skip::F,
                     dedup::Bool,
                     self_idx::Int=0) where {V, F}
    if isleaf(tree.tree_data.n_internal_nodes, index)
        return add_points_knn!(best_dists, best_idxs, tree, index, point, true, skip, dedup, self_idx)
    end

    left_sphere = tree.hyper_spheres[getleft(index)]
    right_sphere = tree.hyper_spheres[getright(index)]

    left_center_dist = evaluate(tree.metric, point, left_sphere.center)
    right_center_dist = evaluate(tree.metric, point, right_sphere.center)
    left_dist = distance_to_sphere(left_center_dist, left_sphere)
    right_dist = distance_to_sphere(right_center_dist, right_sphere)

    best_dist_1 = first(best_dists)
    # Written as `!(a > b)` instead of `a <= b` so that a NaN bound (e.g. from
    # a sphere whose center overflowed) never prunes a subtree.
    if !(left_dist > best_dist_1) || !(right_dist > best_dist_1)
        # Search the closer sphere first. The spheres of the two children
        # overlap, and a point inside both is at distance zero from either. The
        # sphere whose center is closer is then the one more likely to hold the
        # nearest neighbors, which lets more of the other one be pruned.
        left_first = left_dist < right_dist ||
            (left_dist == right_dist && left_center_dist < right_center_dist)
        if left_first
            best_idxs, best_dists = knn_kernel!(tree, getleft(index), point, best_idxs, best_dists, skip, dedup, self_idx)
            best_dist_1 = first(best_dists)
            if !(right_dist > best_dist_1)
                best_idxs, best_dists = knn_kernel!(tree, getright(index), point, best_idxs, best_dists, skip, dedup, self_idx)
            end
        else
            best_idxs, best_dists = knn_kernel!(tree, getright(index), point, best_idxs, best_dists, skip, dedup, self_idx)
            best_dist_1 = first(best_dists)
            if !(left_dist > best_dist_1)
                best_idxs, best_dists = knn_kernel!(tree, getleft(index), point, best_idxs, best_dists, skip, dedup, self_idx)
            end
        end
    end
    return best_idxs, best_dists
end

function _inrange(tree::BallTree{V},
                  point::AbstractVector,
                  radius::Number,
                  idx_in_ball::IndexSink,
                  skip::F) where {V, F}
    T = promote_type(eltype(V), eltype(point), typeof(radius))
    ball = HyperSphere(SVector{length(V), T}(point), convert(T, radius)) # The "query ball"
    return inrange_kernel!(tree, 1, point, ball, idx_in_ball, skip, nothing) # Call the recursive range finder
end

function inrange_kernel!(tree::BallTree,
                         index::Int,
                         point::AbstractVector,
                         query_ball::HyperSphere,
                         idx_in_ball::IndexSink,
                         skip::F,
                         dedup::MaybeBitSet) where {F}

    if index > length(tree.hyper_spheres)
        return 0
    end

    sphere = tree.hyper_spheres[index]

    # If the query ball and the bounding sphere for the current sub tree
    # do not intersect we can discard the whole subtree
    dist, do_intersect = intersects(tree.metric, sphere, query_ball)
    if !do_intersect
        return 0
    end

    # At a leaf node, check all points in the leaf node
    if isleaf(tree.tree_data.n_internal_nodes, index)
        r = tree.metric isa MinkowskiMetric ? eval_pow(tree.metric, query_ball.r) : query_ball.r
        return add_points_inrange!(idx_in_ball, tree, index, point, r, skip, dedup)
    end

    # The query ball encloses the sub tree bounding sphere. Add all points in the
    # sub tree without checking the distance function.
    if encloses_fast(dist, tree.metric, sphere, query_ball)
        return addall(tree, index, idx_in_ball, skip, dedup)
    else
        # Recursively call the left and right sub tree.
        return inrange_kernel!(tree,  getleft(index), point, query_ball, idx_in_ball, skip, dedup) +
               inrange_kernel!(tree, getright(index), point, query_ball, idx_in_ball, skip, dedup)
    end
end

# Add every pair from two subtrees without distance checks once their bounds are fully inside the radius
function _addall_balltree_self!(results::Vector{NTuple{2,Int}}, tree::BallTree, idx::Int, other_idx::Int, skip::F) where {F}
    leaf_here = isleaf(tree.tree_data.n_internal_nodes, idx)
    leaf_other = isleaf(tree.tree_data.n_internal_nodes, other_idx)
    if leaf_here
        if leaf_other
            _addall_balltree_self_leaf_pairs!(results, tree, idx, other_idx, skip)
        else
            _addall_balltree_self!(results, tree, idx, getleft(other_idx), skip)
            _addall_balltree_self!(results, tree, idx, getright(other_idx), skip)
        end
    else
        if leaf_other
            _addall_balltree_self!(results, tree, getleft(idx), other_idx, skip)
            _addall_balltree_self!(results, tree, getright(idx), other_idx, skip)
        else
            _addall_balltree_self!(results, tree, getleft(idx), getleft(other_idx), skip)
            _addall_balltree_self!(results, tree, getleft(idx), getright(other_idx), skip)
            if idx == other_idx
                _addall_balltree_self!(results, tree, getright(idx), getright(other_idx), skip)
            else
                _addall_balltree_self!(results, tree, getright(idx), getleft(other_idx), skip)
                _addall_balltree_self!(results, tree, getright(idx), getright(other_idx), skip)
            end
        end
    end
    return
end

# Add all pairs between two leaf nodes when every combination is known to be within the radius
function _addall_balltree_self_leaf_pairs!(results::Vector{NTuple{2,Int}}, tree::BallTree, leaf_idx::Int, other_leaf_idx::Int, skip)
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

# Add only the leaf pairs that satisfy the radius when bounds overlap but are not fully enclosed
function _add_balltree_self_leaf_pairs!(results::Vector{NTuple{2,Int}}, tree::BallTree, leaf_idx::Int, other_leaf_idx::Int, r::Number, skip)
    point_range = get_leaf_range(tree.tree_data, leaf_idx)
    is_minkowski = tree.metric isa MinkowskiMetric
    r_cmp = is_minkowski ? eval_pow(tree.metric, r) : r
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
                if evaluate_maybe_end(tree.metric, point_i, tree.data[tree.reordered ? j : tree.indices[j]], !is_minkowski) <= r_cmp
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
                if evaluate_maybe_end(tree.metric, point_i, tree.data[tree.reordered ? j : tree.indices[j]], !is_minkowski) <= r_cmp
                    a, b = idx_i < idx_j ? (idx_i, idx_j) : (idx_j, idx_i)
                    push!(results, (a, b))
                end
            end
        end
    end
    return
end

function _inrange_balltree_self!(results::Vector{NTuple{2,Int}},
        tree::BallTree,
        idx::Int,
        other_idx::Int,
        r::Number,
        skip::F) where {F}
    if idx > other_idx
        idx, other_idx = other_idx, idx
    end

    sphere = tree.hyper_spheres[idx]
    other_sphere = tree.hyper_spheres[other_idx]
    min_d, max_d = get_min_max_distance(tree.metric, sphere, other_sphere)
    if min_d > r
        return
    elseif max_d < r
        _addall_balltree_self!(results, tree, idx, other_idx, skip)
        return
    end

    leaf_here = isleaf(tree.tree_data.n_internal_nodes, idx)
    leaf_other = isleaf(tree.tree_data.n_internal_nodes, other_idx)
    if leaf_here
        if leaf_other
            _add_balltree_self_leaf_pairs!(results, tree, idx, other_idx, r, skip)
        else
            _inrange_balltree_self!(results, tree, idx, getleft(other_idx), r, skip)
            _inrange_balltree_self!(results, tree, idx, getright(other_idx), r, skip)
        end
    else
        if leaf_other
            _inrange_balltree_self!(results, tree, getleft(idx), other_idx, r, skip)
            _inrange_balltree_self!(results, tree, getright(idx), other_idx, r, skip)
        else
            _inrange_balltree_self!(results, tree, getleft(idx), getleft(other_idx), r, skip)
            _inrange_balltree_self!(results, tree, getleft(idx), getright(other_idx), r, skip)
            if idx == other_idx
                _inrange_balltree_self!(results, tree, getright(idx), getright(other_idx), r, skip)
            else
                _inrange_balltree_self!(results, tree, getright(idx), getleft(other_idx), r, skip)
                _inrange_balltree_self!(results, tree, getright(idx), getright(other_idx), r, skip)
            end
        end
    end
    return
end

function _inrange_pairs(tree::BallTree{V}, radius::Number, sortres, skip::F) where {V, F}
    isempty(tree.data) && return NTuple{2,Int}[]
    pairs = NTuple{2,Int}[]
    _inrange_balltree_self!(pairs, tree, 1, 1, radius, skip)
    sortres && sort!(pairs)
    return pairs
end
