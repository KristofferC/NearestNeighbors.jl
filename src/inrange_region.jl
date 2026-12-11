# Range searches where the search region is an axis-aligned box

# The corners of the box that is searched
struct Box{A, B}
    mins::A
    maxes::B
end

"""
    inrange(tree::NNTree, bounds_min, bounds_max) -> indices
    inrange(f, tree::NNTree, bounds_min, bounds_max)

Find all the points in the tree that are inside the axis-aligned box with the
corners `bounds_min` and `bounds_max`, i.e. the points `p` with
`bounds_min[i] <= p[i] <= bounds_max[i]` in every dimension `i`. The indices
are returned in no particular order. With a function `f` as the first
argument, `f(i)` is called for every index instead.

This does not depend on the metric of the tree. It is not supported for a
`PeriodicTree`.

# Example
```julia
tree = KDTree(rand(2, 100))
inrange(tree, [0.2, 0.3], [0.7, 0.5])
```
"""
inrange(tree::NNTree, bounds_min::AbstractVector{<:Number}, bounds_max::AbstractVector{<:Number}) =
    inrange_region!(Int[], tree, Box(bounds_min, bounds_max))

function inrange(f::F, tree::NNTree, bounds_min::AbstractVector{<:Number}, bounds_max::AbstractVector{<:Number}) where {F}
    inner = base_tree(tree)
    inrange_region(IndexCallback(f, get_tree(inner)), inner, Box(bounds_min, bounds_max), skip_predicate(tree))
    return nothing
end

"""
    inrange!(idxs, tree, bounds_min, bounds_max)

Same as `inrange` with the corners of a box but stores the results in the
(empty) input vector `idxs`.
"""
function inrange!(idxs::AbstractVector, tree::NNTree, bounds_min::AbstractVector{<:Number}, bounds_max::AbstractVector{<:Number})
    length(idxs) == 0 || throw(ArgumentError("idxs must be empty"))
    return inrange_region!(idxs, tree, Box(bounds_min, bounds_max))
end

"""
    inrangecount(tree::NNTree, bounds_min, bounds_max) -> count

Count the points in the tree that are inside the axis-aligned box with the
corners `bounds_min` and `bounds_max`.
"""
inrangecount(tree::NNTree, bounds_min::AbstractVector{<:Number}, bounds_max::AbstractVector{<:Number}) =
    inrange_region(nothing, base_tree(tree), Box(bounds_min, bounds_max), skip_predicate(tree))

function inrange_region!(idxs, tree::NNTree, region::Box)
    inner = base_tree(tree)
    inrange_region(idxs, inner, region, skip_predicate(tree))
    if inner.reordered
        @inbounds for j in eachindex(idxs)
            idxs[j] = inner.indices[idxs[j]]
        end
    end
    return idxs
end

# Returns the number of points in the box. The indices into the data of the tree
# (before translating through the index permutation) are pushed to `idxs`.
function inrange_region(idxs, tree::NNTree{V}, region::Box, skip::F) where {V, F}
    check_valid(tree)
    dim = length(V)
    length(region.mins) == dim && length(region.maxes) == dim || throw(ArgumentError(
        "dimension of the bounds: $(length(region.mins)), $(length(region.maxes)) and tree data: $dim must agree"))
    (any(isnan, region.mins) || any(isnan, region.maxes)) &&
        throw(ArgumentError("the bounds cannot contain NaN values"))
    isempty(tree.data) && return 0
    return _inrange_region(tree, SVector{dim}(region.mins), SVector{dim}(region.maxes), idxs, skip)
end

inrange_region(idxs, ::PeriodicTree, ::Box, skip::F) where {F} =
    throw(ArgumentError("range searches in a box are not supported for a PeriodicTree"))

@inline function in_box(p, mins, maxes)
    inside = true
    @inbounds for i in eachindex(mins)
        inside &= (mins[i] <= p[i]) & (p[i] <= maxes[i])
    end
    return inside
end

# The box contains the region of a node
contains_box(mins, maxes, rec::HyperRectangle) = all(mins .<= rec.mins) && all(rec.maxes .<= maxes)
# The box and the region of a node have no point in common
disjoint_box(mins, maxes, rec::HyperRectangle) = any(rec.maxes .< mins) || any(maxes .< rec.mins)

@inline function add_point_in_box!(idxs, tree, i::Int, orig_idx::Int, mins, maxes, skip::F) where {F}
    (skip(orig_idx) || !in_box(@inbounds(tree.data[i]), mins, maxes)) && return 0
    idxs !== nothing && push!(idxs, i)
    return 1
end

function add_points_in_box!(idxs, tree::NNTree, range, mins, maxes, skip::F) where {F}
    count = 0
    for z in range
        i = tree.reordered ? z : tree.indices[z]
        count += add_point_in_box!(idxs, tree, i, tree.indices[z], mins, maxes, skip)
    end
    return count
end

function _inrange_region(tree::BruteTree, mins, maxes, idxs, skip::F) where {F}
    count = 0
    for i in eachindex(tree.data)
        count += add_point_in_box!(idxs, tree, i, i, mins, maxes, skip)
    end
    return count
end

function _inrange_region(tree::KDTree, mins, maxes, idxs, skip::F) where {F}
    return inrange_region_node!(tree, 1, tree.hyper_rec, mins, maxes, idxs, skip)
end

# Dispatch on how the box relates to the region `hyper_rec` of the node `index`
function inrange_region_node!(tree::KDTree, index::Int, hyper_rec::HyperRectangle, mins, maxes, idxs, skip::F) where {F}
    disjoint_box(mins, maxes, hyper_rec) && return 0
    contains_box(mins, maxes, hyper_rec) && return addall(tree, index, idxs, skip, nothing)
    if isleaf(tree.tree_data.n_internal_nodes, index)
        return add_points_in_box!(idxs, tree, get_leaf_range(tree.tree_data, index), mins, maxes, skip)
    end
    split_val = tree.split_vals[index]
    split_dim = Int(tree.split_dims[index])
    left_region, right_region = split_hyperrectangle(hyper_rec, split_dim, split_val)
    return inrange_region_node!(tree, getleft(index), left_region, mins, maxes, idxs, skip) +
           inrange_region_node!(tree, getright(index), right_region, mins, maxes, idxs, skip)
end

# The spheres of a `BallTree` can only rule out a box for metrics where the
# point of the box closest to the center is the center clamped to the box.
# Other metrics get a linear scan.
function _inrange_region(tree::BallTree, mins, maxes, idxs, skip::F) where {F}
    if tree.metric isa MinkowskiMetric
        return inrange_region_node!(tree, 1, mins, maxes, idxs, skip)
    else
        return add_points_in_box!(idxs, tree, eachindex(tree.data), mins, maxes, skip)
    end
end

function inrange_region_node!(tree::BallTree, index::Int, mins, maxes, idxs, skip::F) where {F}
    sphere = tree.hyper_spheres[index]
    closest = clamp.(sphere.center, mins, maxes)
    # A NaN distance never prunes
    evaluate(tree.metric, sphere.center, closest) > sphere.r && return 0
    if isleaf(tree.tree_data.n_internal_nodes, index)
        return add_points_in_box!(idxs, tree, get_leaf_range(tree.tree_data, index), mins, maxes, skip)
    end
    return inrange_region_node!(tree, getleft(index), mins, maxes, idxs, skip) +
           inrange_region_node!(tree, getright(index), mins, maxes, idxs, skip)
end
