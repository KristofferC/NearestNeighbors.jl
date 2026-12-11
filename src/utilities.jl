# Find the dimension with the largest spread.
function find_largest_spread(data::AbstractVector{V}, indices, range) where {V}
    T = eltype(V)
    n_dim = length(V)
    mins = fill(typemax(T), SVector{n_dim, T})
    maxes = fill(typemin(T), SVector{n_dim, T})
    @inbounds for i in range
        p = SVector{n_dim, T}(data[indices[i]])
        mins = min.(mins, p)
        maxes = max.(maxes, p)
    end
    split_dim = 1
    max_spread = zero(T)
    @inbounds for dim in 1:n_dim
        spread = maxes[dim] - mins[dim]
        if spread > max_spread # Found new max_spread, update split dimension
            max_spread = spread
            split_dim = dim
        end
    end
    return split_dim
end

# Copy coordinate `dim` of the points in `range` into `keys`, so that the
# selection below can work on contiguous memory instead of chasing `indices`
# into `data` for every comparison.
@inline function gather_keys!(keys::Vector, data::AbstractVector, indices::Vector{Int}, range, dim::Int)
    @inbounds for i in range
        keys[i] = data[indices[i]][dim]
    end
    return
end

# Partially sort `keys[lo:hi]`, permuting `v[lo:hi]` along with it, such that
# `keys[k]` holds the value it would have in sorted order, preceded by no
# larger and followed by no smaller keys.
#
# Quickselect with a median-of-three pivot. The partition loop has no data
# dependent branch (the comparison only advances the write position), which
# makes it much faster than a Hoare partition on unpredictable input.
function select_keys!(keys::Vector, v::Vector{Int}, k::Int, lo::Int, hi::Int)
    lo <= k <= hi || error("select index $k is out of range $lo:$hi")
    checkbounds(keys, lo:hi)
    checkbounds(v, lo:hi)
    @inbounds while hi - lo > 16
        a, b, c = keys[lo], keys[(lo + hi) >>> 1], keys[hi]
        pivot = max(min(a, b), min(max(a, b), c))
        # keys[lo:j-1] < pivot <= keys[j:hi]
        j = lo
        for i in lo:hi
            ki, vi = keys[i], v[i]
            keys[i], v[i] = keys[j], v[j]
            keys[j], v[j] = ki, vi
            j += ki < pivot
        end
        if k < j
            hi = j - 1
        elseif j > lo
            lo = j
        else
            # The pivot is the smallest key so the range did not shrink.
            # Gather the keys equal to it at the front: keys[lo:j-1] == pivot
            for i in lo:hi
                ki, vi = keys[i], v[i]
                keys[i], v[i] = keys[j], v[j]
                keys[j], v[j] = ki, vi
                j += !(pivot < ki)
            end
            k < j && return
            lo = j
        end
    end
    # Insertion sort the remaining small range
    @inbounds for i in (lo + 1):hi
        ki, vi = keys[i], v[i]
        j = i - 1
        while j >= lo && ki < keys[j]
            keys[j + 1], v[j + 1] = keys[j], v[j]
            j -= 1
        end
        keys[j + 1], v[j + 1] = ki, vi
    end
    return
end

# In place heap sort
@inline function heap_sort_inplace!(xs, xis)
    @inbounds for i in length(xs):-1:2
        xs[i], xs[1] = xs[1], xs[i]
        xis[i], xis[1] = xis[1], xis[i]
        percolate_down!(xs, xis, xs[1], xis[1], 1, i - 1)
    end
    return
end

# Binary max-heap percolate down.
@inline function percolate_down!(
        xs::AbstractArray,
        xis::AbstractArray,
        dist::Number,
        index::Integer,
        offset::Integer = 1,
        len::Integer = length(xs)
    )
    i = offset
    @inbounds while (l = getleft(i)) <= len
        # Without a right child, compare the left child with itself instead of
        # branching on that case.
        r = min(getright(i), len)
        xl = xs[l]
        xr = xs[r]
        right_larger = xr > xl
        j = ifelse(right_larger, r, l)
        xj = ifelse(right_larger, xr, xl)
        if xj > dist
            xs[i] = xj
            xis[i] = xis[j]
            i = j
        else
            break
        end
    end
    @inbounds xs[i] = dist
    @inbounds xis[i] = index
    return
end

# The columns of a matrix of query points as a vector of `SVector`s, without copying
struct ColumnPoints{dim, T, M <: AbstractMatrix{T}} <: AbstractVector{SVector{dim, T}}
    data::M
end
column_points(m::AbstractMatrix{T}) where {T} = ColumnPoints{size(m, 1), T, typeof(m)}(m)
Base.size(c::ColumnPoints) = (size(c.data, 2),)
Base.@propagate_inbounds Base.getindex(c::ColumnPoints{dim, T}, i::Int) where {dim, T} =
    SVector{dim, T}(ntuple(j -> c.data[j, i], Val(dim)))

# Instead of ReinterpretArray wrapper, copy an array, interpreting it as a vector of SVectors
copy_svec(::Type{T}, data, ::Val{dim}) where {T, dim} =
    [SVector{dim, T}(ntuple(i -> data[n + i], Val(dim))) for n in 0:dim:(length(data) - 1)]::Vector{SVector{dim, T}}

# Check that a metric with per-dimension parameters (e.g. weights) matches the
# data dimension
function check_metric_dimension(metric, ::Type{V}) where {V}
    if metric isa Distances.UnionMetrics
        p = parameters(metric)
        dim = static_length(V)
        if p !== nothing && dim !== nothing && length(p) != dim
            throw(
                ArgumentError(
                    "dimension of input points:$(dim) and metric parameter:$(length(p)) must agree"
                )
            )
        end
    end
    return
end

# Take the data vector of a tree being consumed by a mutating constructor
# (KDTree!/BallTree!) for use as the reorder buffer. It is only reusable when
# it is an internal copy (i.e. the old tree was reordered), and it must not
# alias the new input data.
function harvest_reorderbuffer(old_tree, data::AbstractVector{V}, reorder::Bool) where {V}
    reorderbuffer = old_tree.reordered ? old_tree.data : Vector{V}()
    if reorder && data === reorderbuffer
        throw(
            ArgumentError(
                "`data` aliases the storage of `old_tree`; pass an independent array"
            )
        )
    end
    return reorderbuffer
end

# Check for NaN values in data; throw if any are present
function check_for_nan(data)
    @inbounds for p in data
        if any(isnan, p)
            throw(ArgumentError("Tree cannot be constructed from data containing NaN values"))
        end
    end
    return
end

# Check for NaN values in input points; throw if any are present
function check_for_nan_in_points(points::Union{AbstractVector, AbstractMatrix})
    if any(isnan, points)
        throw(ArgumentError("Tree cannot be queried with points containing NaN values"))
    end
    return
end

function check_for_nan_in_points(points::AbstractVector{<:AbstractVector})
    for p in points
        check_for_nan_in_points(p)
    end
    return
end

# Queries with many points run on several threads when there is enough work to
# pay for it.
const MIN_POINTS_PER_TASK = 128

default_parallel() = Threads.nthreads() > 1

# The ranges that a query with `n` points is split into
function chunk_ranges(n::Int, parallel::Bool)
    nchunks = parallel ? min(4 * Threads.nthreads(), n ÷ MIN_POINTS_PER_TASK) : 1
    nchunks <= 1 && return [1:n]
    return [(1 + (c - 1) * n ÷ nchunks):(c * n ÷ nchunks) for c in 1:nchunks]
end

# Call `f(c, range)` for every range, on several threads if there are several
# ranges. An exception thrown by `f` is rethrown as it is.
function foreach_chunk(f::F, ranges::Vector{UnitRange{Int}}) where {F}
    if length(ranges) == 1
        f(1, only(ranges))
        return
    end
    tasks = map(eachindex(ranges)) do c
        Threads.@spawn f(c, ranges[c])
    end
    for task in tasks
        try
            wait(task)
        catch err
            err isa TaskFailedException ? throw(err.task.exception) : rethrow()
        end
    end
    return
end
foreach_chunk(f::F, n::Int, parallel::Bool) where {F} = foreach_chunk((c, range) -> f(range), chunk_ranges(n, parallel))

# The results of a query with several points are stored one after the other in
# a single vector, and element `i` is a view of the part that belongs to point `i`.

# kNN searches: `kernel!(idxs, dists, i)` fills the two buffers of length `k`
# for query `i`, shrinking them if fewer neighbors are found, and returns the
# position of that query in the result.
function knn_batch(kernel!::F, ::Type{T}, n::Int, k::Int, parallel::Bool) where {F, T}
    idx_data = Vector{Int}(undef, n * k)
    dist_data = Vector{T}(undef, n * k)
    counts = Vector{Int}(undef, n)
    foreach_chunk(n, parallel) do range
        idxs = Vector{Int}(undef, k)
        dists = Vector{T}(undef, k)
        for i in range
            resize!(idxs, k)
            resize!(dists, k)
            pos = kernel!(idxs, dists, i)
            m = length(idxs)
            counts[pos] = m
            offset = (pos - 1) * k + 1
            copyto!(idx_data, offset, idxs, 1, m)
            copyto!(dist_data, offset, dists, 1, m)
        end
    end
    elem_ptr = Vector{Int}(undef, n + 1)
    elem_ptr[1] = 1
    if all(==(k), counts)
        for i in 1:n
            elem_ptr[i + 1] = i * k + 1
        end
    else
        # Some queries found fewer than `k` neighbors, close the gaps
        for i in 1:n
            src, dst, m = (i - 1) * k + 1, elem_ptr[i], counts[i]
            copyto!(idx_data, dst, idx_data, src, m)
            copyto!(dist_data, dst, dist_data, src, m)
            elem_ptr[i + 1] = dst + m
        end
        resize!(idx_data, elem_ptr[end] - 1)
        resize!(dist_data, elem_ptr[end] - 1)
    end
    return VectorOfVectors(idx_data, elem_ptr), VectorOfVectors(dist_data, copy(elem_ptr))
end

# Range searches: `kernel!(idxs, i)` appends the result of query `i` to `idxs`.
function inrange_batch(kernel!::F, n::Int, parallel::Bool) where {F}
    ranges = chunk_ranges(n, parallel)
    parts = Vector{Vector{Int}}(undef, length(ranges))
    elem_ptr = Vector{Int}(undef, n + 1)
    foreach_chunk(ranges) do c, range
        idxs = Int[]
        for i in range
            kernel!(idxs, i)
            elem_ptr[i + 1] = length(idxs) # Within the chunk for now
        end
        parts[c] = idxs
    end
    elem_ptr[1] = 1
    offset = 0
    for (c, range) in enumerate(ranges)
        for i in range
            elem_ptr[i + 1] += offset + 1
        end
        offset += length(parts[c])
    end
    length(parts) == 1 && return VectorOfVectors(only(parts), elem_ptr)
    data = Vector{Int}(undef, offset)
    foreach_chunk(ranges) do c, range
        copyto!(data, elem_ptr[first(range)], parts[c], 1, length(parts[c]))
    end
    return VectorOfVectors(data, elem_ptr)
end

# The mutating constructors also take the points as the columns of a matrix
function matrix_to_points(::NNTree{V}, data::AbstractMatrix{T}) where {V, T}
    size(data, 1) == length(V) || throw(
        ArgumentError(
            "dimension of input points:$(size(data, 1)) and tree data:$(length(V)) must agree"
        )
    )
    return copy_svec(T, data, Val(length(V)))
end
