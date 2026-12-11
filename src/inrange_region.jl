# Range searches where the search region is an axis-aligned box

"""
    inrange(tree::NNTree, box::HyperRectangle) -> indices
    inrange(f, tree::NNTree, box::HyperRectangle)

Find all the points in the tree that are inside the axis-aligned `box`, i.e.
the points `p` with `box.mins[i] <= p[i] <= box.maxes[i]` in every dimension
`i`. The indices are returned in no particular order. With a function `f` as
the first argument, `f(i)` is called with the index of every point in the box
instead (there is no distance to pass, unlike for a search around a point).

This does not depend on the metric of the tree. It is not supported for a
[`PeriodicTree`](@ref).

# Example
```julia
tree = KDTree(rand(2, 100))
inrange(tree, HyperRectangle([0.2, 0.3], [0.7, 0.5]))
```
"""
inrange(tree::NNTree, box::HyperRectangle) = inrange_region!(Int[], tree, box)

function inrange(f::F, tree::NNTree, box::HyperRectangle) where {F}
    inner = base_tree(tree)
    inrange_region(IndexCallback(f, get_tree(inner)), inner, box, skip_predicate(tree))
    return nothing
end

"""
    inrange!(idxs, tree, box::HyperRectangle)

Like [`inrange`](@ref) with a `HyperRectangle`, but store the result in the
empty vector `idxs`.
"""
function inrange!(idxs::AbstractVector, tree::NNTree, box::HyperRectangle)
    length(idxs) == 0 || throw(ArgumentError("idxs must be empty"))
    return inrange_region!(idxs, tree, box)
end

"""
    inrangecount(tree::NNTree, box::HyperRectangle) -> count

Count the points in `tree` that are inside the axis-aligned `box`, see
[`inrange`](@ref).
"""
inrangecount(tree::NNTree, box::HyperRectangle) =
    inrange_region(nothing, base_tree(tree), box, skip_predicate(tree))

function inrange_region!(idxs, tree::NNTree, region::HyperRectangle)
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
function inrange_region(idxs, tree::NNTree{V}, region::HyperRectangle, skip::F) where {V, F}
    check_valid(tree)
    dim = tree_dimension(tree)
    dim === nothing || length(region.mins) == dim || throw(
        ArgumentError(
            "dimension of the box: $(length(region.mins)) and tree data: $dim must agree"
        )
    )
    (any(isnan, region.mins) || any(isnan, region.maxes)) &&
        throw(ArgumentError("the box cannot contain NaN values"))
    isempty(tree.data) && return 0
    return _inrange_region(tree, as_point(V, region.mins), as_point(V, region.maxes), idxs, skip)
end

# The corners of a box in the same form as the points of the tree
as_point(::Type{V}, x) where {V <: StaticArrays.StaticArray} = SVector{length(V)}(x)
as_point(::Type, x) = x

inrange_region(idxs, ::PeriodicTree, ::HyperRectangle, skip::F) where {F} =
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
