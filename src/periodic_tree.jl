"""
    PeriodicTree(tree::NNTree, bounds_min, bounds_max)::PeriodicTree
    PeriodicTree(tree::NNTree, box::HyperRectangle)::PeriodicTree

Wrap a `KDTree`, `BallTree` or `BruteTree` for searches with periodic
boundary conditions. Range searches in a box and [`inrange_pairs`](@ref) are
not supported.

# Arguments
- `tree::NNTree`: The underlying tree structure (KDTree, BallTree, or BruteTree)
- `bounds_min`: Vector of minimum bounds for each dimension
- `bounds_max`: Vector of maximum bounds for each dimension
- `box`: The periodic box as a [`HyperRectangle`](@ref), instead of the two bounds

# Requirements
- All data points in the tree must be within the specified periodic box bounds
- Box dimensions must be positive and finite (except for non-periodic dimensions)

# Returns
- `PeriodicTree`: A tree that performs nearest neighbor searches with periodic boundary conditions

# Algorithm
The periodic tree works by creating "mirror images" of the query point by shifting it by multiples
of the box dimensions. For each periodic image, it searches the underlying tree and combines results
while ensuring no duplicates are returned.

# Performance Notes
- For best performance, ensure search radii are ≤ half the smallest box dimension
- Larger radii will still work correctly but may perform redundant searches
- Dimensions with infinite bounds are treated as non-periodic

# Examples
```julia
using NearestNeighbors, StaticArrays

# Create some 2D data
data = [SVector(1.0, 2.0), SVector(3.0, 4.0), SVector(7.0, 8.0)]
bounds_min = [0.0, 0.0]
bounds_max = [10.0, 10.0]

# Create periodic tree
kdtree = KDTree(data)
ptree = PeriodicTree(kdtree, bounds_min, bounds_max)

# Search near boundary - finds points through periodic wrapping
query_point = [9.0, 1.0]
idxs, dists = knn(ptree, query_point, 2)
```
"""
struct PeriodicTree{V <: AbstractVector, M, Tree <: NNTree{V, M}, D, W} <: NNTree{V, M}
    tree::Tree
    bbox::HyperRectangle{SVector{D, W}}
    combos::Vector{SVector{D, Int}}
    box_widths::SVector{D, W}
end

PeriodicTree(tree::NNTree, box::HyperRectangle) = PeriodicTree(tree, box.mins, box.maxes)

PeriodicTree(::PeriodicTree, bounds_min, bounds_max) =
    throw(ArgumentError("a PeriodicTree cannot wrap another PeriodicTree"))

function PeriodicTree(tree::NNTree{V, M}, bounds_min, bounds_max) where {V, M}
    check_valid(tree)
    dim = length(V)
    if length(bounds_min) != dim || length(bounds_max) != dim
        throw(ArgumentError("Bounding box dimensions do not match data dimensions"))
    end

    mins_vec, maxs_vec = promote(SVector{dim}(bounds_min), SVector{dim}(bounds_max))

    # Store finite box widths, use zero width for non-periodic dimensions to avoid Inf * 0 = NaN
    raw_widths = maxs_vec .- mins_vec
    width_type = eltype(raw_widths)
    box_widths = SVector{dim, width_type}(
        ntuple(Val(dim)) do i
            width = raw_widths[i]
            isfinite(width) ? width : zero(width_type)
        end
    )

    # Check for valid box dimensions (finite dimensions must be positive)
    for i in 1:dim
        actual_width = maxs_vec[i] - mins_vec[i]
        if isfinite(actual_width) && actual_width <= zero(actual_width)
            throw(ArgumentError("Box width in dimension $i must be positive, got $actual_width"))
        end
    end

    # Validate that all data points are within the periodic box bounds
    # This is important for correct periodic behavior
    for (idx, point) in enumerate(tree.data)
        for i in 1:dim
            if point[i] < mins_vec[i] || point[i] > maxs_vec[i]
                throw(ArgumentError("Data point $idx has coordinate $(point[i]) in dimension $i, which is outside the periodic box bounds [$(mins_vec[i]), $(maxs_vec[i])]"))
            end
        end
    end

    # Find periodic dimensions (those with non-zero box widths)
    periodic_dims = findall(w -> w > zero(w), box_widths)
    n_periodic = length(periodic_dims)

    # Generate combinations only for periodic dimensions
    if n_periodic == 0
        # No periodic dimensions - only search original box
        combos_reordered = [zero(SVector{dim, Int})]
    else
        # Generate all combinations of [-1, 0, 1] for periodic dimensions only
        periodic_ranges = ntuple(i -> -1:1, Val(n_periodic))
        periodic_combos = collect(Iterators.product(periodic_ranges...))

        # Convert to full-dimension combo vectors
        combos = Vector{SVector{dim, Int}}()
        for combo_vals in periodic_combos
            full_combo = zeros(Int, dim)
            for (i, dim_idx) in enumerate(periodic_dims)
                full_combo[dim_idx] = combo_vals[i]
            end
            push!(combos, SVector{dim, Int}(full_combo))
        end

        # Put the (0, 0, 0, ...) combo first to search the original box first
        # This is important for performance as the original box often contains the closest points
        zero_combo = zero(SVector{dim, Int})
        filtered_combos = filter(x -> x != zero_combo, combos)
        combos_reordered = pushfirst!(filtered_combos, zero_combo)
    end

    return PeriodicTree{V, M, typeof(tree), dim, width_type}(
        tree,
        HyperRectangle{SVector{dim, width_type}}(mins_vec, maxs_vec),
        combos_reordered,
        box_widths
    )
end

get_tree(tree::PeriodicTree) = tree.tree

@inline check_valid(tree::PeriodicTree) = check_valid(tree.tree)


@inline function canonicalize_point(tree::PeriodicTree{V, M, Tree, D, W}, point::AbstractVector{T}) where {V, M, Tree, D, W, T}
    mins = tree.bbox.mins
    widths = tree.box_widths
    Tcoord = promote_type(T, eltype(mins))
    return SVector{D, Tcoord}(
        ntuple(Val(D)) do dim
            width = Tcoord(widths[dim])
            coord = Tcoord(point[dim])
            if iszero(width)
                coord
            else
                minv = Tcoord(mins[dim])
                minv + mod(coord - minv, width)
            end
        end
    )
end

function Base.show(io::IO, tree::PeriodicTree{V}) where {V}
    println(io, "PeriodicTree wrapping a ", nameof(typeof(tree.tree)))

    # Show periodic and non-periodic dimensions clearly
    periodic_dims = findall(>(0), tree.box_widths)
    non_periodic_dims = findall(==(0), tree.box_widths)

    println(io, "  Dimensions: ", length(V))
    if !isempty(periodic_dims)
        println(io, "    Periodic ($(length(periodic_dims))): ", periodic_dims)
        for dim in periodic_dims
            println(io, "      Dim $dim: [$(tree.bbox.mins[dim]), $(tree.bbox.maxes[dim])] (width: $(tree.box_widths[dim]))")
        end
    end
    if !isempty(non_periodic_dims)
        println(io, "    Non-periodic ($(length(non_periodic_dims))): ", non_periodic_dims)
    end

    println(io, "  Number of points: ", length(tree.tree.data))
    println(io, "  Metric: ", tree.tree.metric)
    return print(io, "  Reordered: ", tree.tree.reordered)
end

# A point is at infinite distance if any of its periodic images is
function has_infinite_distance(tree::PeriodicTree, x, point)
    canonical_point = canonicalize_point(tree, point)
    for combo in tree.combos
        point_shifted = canonical_point + tree.box_widths .* combo
        isinf(evaluate_maybe_end(tree.tree.metric, x, point_shifted, false)) && return true
    end
    return false
end

function _knn(
        tree::PeriodicTree{V, M},
        point::AbstractVector,
        best_idxs::Union{Integer, AbstractVector{<:Integer}},
        best_dists::Union{Number, AbstractVector},
        best_dists_final::Union{Nothing, AbstractVector},
        skip::F,
        self_idx::Int = 0
    ) where {V, M, F}

    inner_tree = tree.tree
    metric = inner_tree.metric
    # Search all periodic mirror boxes
    # Each combo represents a different "image" of the periodic box
    # e.g., (0,0) = original, (1,0) = shifted right by box_width, (-1,1) = shifted left and up
    canonical_point = canonicalize_point(tree, point)
    for (i, combo) in enumerate(tree.combos)
        # Create the shift vector: multiply box dimensions by the combo coefficients
        shift_vector = tree.box_widths .* combo
        # Create a "mirror image" of the query point in this periodic box
        point_shifted = canonical_point + shift_vector
        # A point of the tree is only come across once per image
        dedup = i > 1

        # Optimization: Skip mirror boxes that can't improve current results.
        # If the smallest possible distance from the shifted point to any point
        # of the tree is >= current k-th nearest distance, skip this mirror box.
        # Distances are compared in the same metric domain as the underlying tree.
        if inner_tree isa KDTree
            min_dist = get_min_distance_no_end(metric, inner_tree.hyper_rec, point_shifted)
            min_dist >= first(best_dists) && continue
            best_idxs, best_dists = knn_kernel!(inner_tree, point_shifted, best_idxs, best_dists, min_dist, skip, dedup, self_idx)
        else
            min_dist = eval_end(metric, get_min_distance_no_end(metric, tree.bbox, point_shifted))
            min_dist >= first(best_dists) && continue
            if inner_tree isa BallTree
                best_idxs, best_dists = knn_kernel!(inner_tree, 1, point_shifted, best_idxs, best_dists, skip, dedup, self_idx)
            else
                @assert inner_tree isa BruteTree
                best_idxs, best_dists = knn_kernel!(inner_tree, point_shifted, best_idxs, best_dists, skip, dedup, self_idx)
            end
        end
    end

    # For KDTree, we need to finalize the distance calculations
    # This is because KDTree uses squared distances internally for efficiency
    if inner_tree isa KDTree
        if best_dists isa Number
            best_dists = eval_end(metric, best_dists)
        else
            @simd for i in eachindex(best_dists)
                @inbounds best_dists_final[i] = eval_end(metric, best_dists[i])
            end
            return best_idxs, best_dists_final
        end
    end
    return best_idxs, best_dists
end

# Whether a point of the tree can be within `radius` of more than one periodic
# image of a query point, in which case a range search has to keep track of the
# points it has found.
#
# Two images are at least one box width apart along some periodic dimension, so
# for the norm induced metrics their distance is at least that of the closest
# pair of images along a single dimension. By the triangle inequality a point
# can only be within `radius` of both if that distance is at most twice the
# radius (the margin makes up for rounding in the distance computations).
function periodic_images_overlap(tree::PeriodicTree, radius::Number)
    metric = tree.tree.metric
    metric isa MinkowskiMetric || return true
    # Not a norm, the triangle inequality does not hold
    metric isa Union{Minkowski, WeightedMinkowski} && metric.p < 1 && return true
    widths = tree.box_widths
    origin = zero(widths)
    for dim in eachindex(widths)
        iszero(widths[dim]) && continue # not periodic
        image_dist = evaluate(metric, setindex(origin, widths[dim], dim), origin)
        if !(2 * radius < 0.99 * image_dist)
            return true
        end
    end
    return false
end

# The distance from a stored point to the closest periodic image of the query
# point. If the images cannot overlap, the first one in range is the only one.
struct PeriodicDistance{T <: PeriodicTree, P, R}
    tree::T
    canonical_point::P
    radius::R
    overlap::Bool
end

function (d::PeriodicDistance)(x)
    tree = d.tree
    metric = tree.tree.metric
    best = evaluate(metric, x, d.canonical_point)
    for combo in tree.combos
        dist = evaluate(metric, x, d.canonical_point + tree.box_widths .* combo)
        !d.overlap && dist <= d.radius && return dist
        best = min(best, dist)
    end
    return best
end

range_distance(tree::PeriodicTree, point, radius) =
    PeriodicDistance(tree, canonicalize_point(tree, point), radius, periodic_images_overlap(tree, radius))

function _inrange(
        tree::PeriodicTree{V},
        point::AbstractVector,
        radius::Number,
        idx_in_ball::IndexSink,
        skip::F
    ) where {V, F}

    inner_tree = tree.tree
    metric = inner_tree.metric
    dedup_state = periodic_images_overlap(tree, radius) ? BitSet() : nothing
    total = 0
    # Search all periodic mirror boxes for points within the given radius
    canonical_point = canonicalize_point(tree, point)
    for combo in tree.combos
        # Create the shift vector for this mirror box
        shift_vector = tree.box_widths .* combo
        # Create a "mirror image" of the query point
        point_shifted = canonical_point + shift_vector

        if inner_tree isa KDTree
            # Skips the mirror box if it is too far away from the points in the tree
            total += _inrange(inner_tree, point_shifted, radius, idx_in_ball, skip, dedup_state)
            continue
        end

        # Performance optimization: skip mirror boxes that are too far away
        # If the closest possible point in the original box is farther than radius,
        # then no points in this mirror box can be within radius
        min_dist_to_bbox = get_min_distance_no_end(metric, tree.bbox, point_shifted)
        if eval_end(metric, min_dist_to_bbox) > radius
            continue
        end

        # Search the underlying tree with the shifted query point
        if inner_tree isa BallTree
            # BallTree uses a hypersphere for range queries
            T = promote_type(eltype(V), eltype(point_shifted), typeof(radius))
            ball = HyperSphere(SVector{length(V), T}(point_shifted), convert(T, radius))
            total += inrange_kernel!(inner_tree, 1, point_shifted, ball, idx_in_ball, skip, dedup_state)
        else
            @assert inner_tree isa BruteTree
            # BruteTree has the simplest interface
            total += inrange_kernel!(inner_tree, point_shifted, radius, idx_in_ball, skip, dedup_state)
        end
    end

    return total
end
