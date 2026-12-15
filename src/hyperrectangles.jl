"""
    HyperRectangle{V}

Axis-aligned bounding box used by `KDTree` nodes to represent their spatial region.

# Fields
- `mins::V`: Minimum coordinates for each dimension
- `maxes::V`: Maximum coordinates for each dimension

A point `p` is inside the rectangle if `mins[i] <= p[i] <= maxes[i]` for all dimensions `i`.

A `HyperRectangle(mins, maxes)` can be passed to [`inrange`](@ref) and
[`inrangecount`](@ref) to find the points of a tree inside it, and to
[`PeriodicTree`](@ref) as the periodic box. `mins` and `maxes` must have the
same length.

# Example
```julia
tree = KDTree(data)
root = treeroot(tree)
region = treeregion(root)  # Returns a HyperRectangle

# Access bounds
println("X range: [", region.mins[1], ", ", region.maxes[1], "]")
println("Y range: [", region.mins[2], ", ", region.maxes[2], "]")
```
"""
struct HyperRectangle{V <: AbstractVector}
    mins::V
    maxes::V
    function HyperRectangle{V}(mins, maxes) where {V <: AbstractVector}
        length(mins) == length(maxes) || throw(
            DimensionMismatch(
                "the corners of a HyperRectangle must have the same length, got $(length(mins)) and $(length(maxes))"
            )
        )
        return new{V}(mins, maxes)
    end
end

HyperRectangle(mins::V, maxes::V) where {V <: AbstractVector} = HyperRectangle{V}(mins, maxes)
HyperRectangle(mins::AbstractVector, maxes::AbstractVector) = HyperRectangle(promote(mins, maxes)...)
HyperRectangle(mins::NTuple{N, Number}, maxes::NTuple{N, Number}) where {N} =
    HyperRectangle(SVector(mins), SVector(maxes))

"""Split `hyper_rec` along `split_dim` at `split_val`, returning the left and right child rectangles."""
@inline function split_hyperrectangle(hyper_rec::HyperRectangle, split_dim::Integer, split_val)
    left_maxes = @inbounds setindex(hyper_rec.maxes, split_val, split_dim)
    right_mins = @inbounds setindex(hyper_rec.mins, split_val, split_dim)
    left = HyperRectangle(hyper_rec.mins, left_maxes)
    right = HyperRectangle(right_mins, hyper_rec.maxes)
    return left, right
end

function compute_bbox(data::AbstractVector{V}) where {V <: AbstractVector}
    T = eltype(V)
    n_dim = length(V)
    mins = fill(typemax(T), SVector{n_dim, T})
    maxes = fill(typemin(T), SVector{n_dim, T})
    @inbounds for k in eachindex(data)
        p = SVector{n_dim, T}(data[k])
        mins = min.(mins, p)
        maxes = max.(maxes, p)
    end
    return HyperRectangle(mins, maxes)
end

@inline distance_function_max(vald, maxd, mind) = max(abs(maxd - vald), abs(vald - mind))
@inline distance_function_min(vald, maxd, mind) = max(zero(eltype(vald)), max(mind - vald, vald - maxd))

function get_min_max_distance_no_end(f::Function, m::Metric, rec::HyperRectangle, point::AbstractVector{T}) where {T}
    p = Distances.parameters(m)
    s = p === nothing ? eval_op(m, zero(T), zero(T)) : eval_op(m, zero(T), zero(T), p[1])
    @inbounds @simd for dim in eachindex(point)
        v = f(point[dim], rec.maxes[dim], rec.mins[dim])
        v_op = p === nothing ? eval_op(m, v, zero(T)) : eval_op(m, v, zero(T), p[dim])
        s = eval_reduce(m, s, v_op)
    end
    return s
end

get_max_distance_no_end(m, rec, point) =
    get_min_max_distance_no_end(distance_function_max, m, rec, point)

get_min_distance_no_end(m, rec, point) =
    get_min_max_distance_no_end(distance_function_min, m, rec, point)

# What each dimension contributes to the smallest possible distance (before
# weighting, see `eval_diff`) between `point` and `rec`
@inline function get_min_distance_contributions(m::Metric, rec::HyperRectangle{V}, point::AbstractVector) where {V}
    return SVector(
        ntuple(Val(length(V))) do dim
            @inbounds eval_pow(m, distance_function_min(point[dim], rec.maxes[dim], rec.mins[dim]))
        end
    )
end

@inline function update_new_min(M::Metric, old_min, hyper_rec, p_dim, split_dim, split_val)
    @inbounds begin
        lo = hyper_rec.mins[split_dim]
        hi = hyper_rec.maxes[split_dim]
    end
    ddiff = distance_function_min(p_dim, hi, lo)
    split_diff = abs(p_dim - split_val)
    split_diff_pow = eval_pow(M, split_diff)
    ddiff_pow = eval_pow(M, ddiff)
    diff_tot = eval_diff(M, split_diff_pow, ddiff_pow, split_dim)
    return old_min + diff_tot
end

# Compute min and max possible distances between two hyper rectangles
function get_min_max_distance(m::Metric, r1::HyperRectangle{V}, r2::HyperRectangle{V}) where {V}
    p = Distances.parameters(m)
    T = eltype(V)
    zero_op = p === nothing ? eval_op(m, zero(T), zero(T)) : eval_op(m, zero(T), zero(T), p[1])
    min_acc = zero_op
    max_acc = zero_op
    @inbounds for dim in eachindex(r1.mins)
        lo1 = r1.mins[dim]; hi1 = r1.maxes[dim]
        lo2 = r2.mins[dim]; hi2 = r2.maxes[dim]
        min_raw = if hi1 < lo2
            lo2 - hi1
        elseif hi2 < lo1
            lo1 - hi2
        else
            zero(T)
        end
        max_raw = max(abs(hi1 - lo2), abs(hi2 - lo1))
        min_op = p === nothing ? eval_op(m, min_raw, zero(T)) : eval_op(m, min_raw, zero(T), p[dim])
        max_op = p === nothing ? eval_op(m, max_raw, zero(T)) : eval_op(m, max_raw, zero(T), p[dim])
        min_acc = eval_reduce(m, min_acc, min_op)
        max_acc = eval_reduce(m, max_acc, max_op)
    end
    return min_acc, max_acc
end

# Compute single dimension contribution for max distance
function get_max_distance_contribution_single(m::Metric, point_dim, min_bound::T, max_bound::T, dim::Integer) where {T}
    v = distance_function_max(point_dim, max_bound, min_bound)
    p = Distances.parameters(m)
    return p === nothing ? eval_op(m, v, zero(T)) : eval_op(m, v, zero(T), p[dim])
end
