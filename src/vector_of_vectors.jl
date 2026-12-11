"""
    VectorOfVectors{T} <: AbstractVector{<:AbstractVector{T}}

A vector of vectors that are stored one after the other in a single vector.
Queries with several points return their results like this, which avoids
allocating a vector for every point.

Indexing gives a view of the stored data, so an element can be modified but
not resized, and elements cannot be replaced. Use `collect` on an element for
a `Vector` of its own, or `collect.(v)` for a `Vector` of `Vector`s.
"""
struct VectorOfVectors{T} <: AbstractVector{SubArray{T, 1, Vector{T}, Tuple{UnitRange{Int}}, true}}
    data::Vector{T}
    # Element `i` is `data[offsets[i]:(offsets[i + 1] - 1)]`
    offsets::Vector{Int}
end

Base.size(v::VectorOfVectors) = (length(v.offsets) - 1,)
Base.IndexStyle(::Type{<:VectorOfVectors}) = IndexLinear()

Base.@propagate_inbounds function Base.getindex(v::VectorOfVectors, i::Int)
    @boundscheck checkbounds(v, i)
    return @inbounds view(v.data, v.offsets[i]:(v.offsets[i + 1] - 1))
end

Base.showarg(io::IO, ::VectorOfVectors{T}, toplevel) where {T} = print(io, "VectorOfVectors{", T, "}")
