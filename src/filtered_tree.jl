"""
    FilteredTree(keep, tree::NNTree)::FilteredTree

A view of `tree` restricted to the points whose index `i` (in the data that
`tree` was built from) satisfies `keep(i)`. Searches in the returned tree only
find those points.

Nothing is copied or rebuilt, so this is cheap enough to create for every
query.

# Examples
```julia
tree = KDTree(data)

# The nearest neighbors of point 5, not counting the point itself
knn(FilteredTree(!=(5), tree), data[:, 5], 3)

# Search among the points that have not been visited
visited = Set{Int}()
knn(FilteredTree(!in(visited), tree), point, 3)
```
"""
struct FilteredTree{V <: AbstractVector, M, Tree <: NNTree{V, M}, F} <: NNTree{V, M}
    keep::F
    tree::Tree
    FilteredTree(keep::F, tree::Tree) where {F, V, M, Tree <: NNTree{V, M}} = new{V, M, Tree, F}(keep, tree)
end

# Filtering a filtered tree keeps the points that pass both filters
FilteredTree(keep::F, tree::FilteredTree) where {F} = FilteredTree(BothKeep(tree.keep, keep), tree.tree)

struct BothKeep{F, G}
    f::F
    g::G
end
@inline (b::BothKeep)(i) = b.f(i) && b.g(i)

# The searches are written in terms of a predicate for the points to skip
struct NotKept{F}
    keep::F
end
@inline (s::NotKept)(i) = !s.keep(i)

# The tree to search in and the predicate for the points to skip in it
@inline base_tree(tree::NNTree) = tree
@inline base_tree(tree::FilteredTree) = tree.tree
@inline skip_predicate(::NNTree) = Returns(false)
@inline skip_predicate(tree::FilteredTree) = NotKept(tree.keep)

get_tree(tree::FilteredTree) = get_tree(tree.tree)
check_valid(tree::FilteredTree) = check_valid(tree.tree)

function Base.show(io::IO, tree::FilteredTree)
    println(io, "FilteredTree wrapping a")
    return show(io, tree.tree)
end

PeriodicTree(::FilteredTree, bounds_min, bounds_max) =
    throw(ArgumentError("a FilteredTree cannot be made periodic, filter the PeriodicTree instead"))

# It is not clear what the result for the points that are filtered out should
# be, or how the result should be indexed without them.
not_filterable(f, alt) = throw(
    ArgumentError(
        "`$f` is not supported for a FilteredTree, call `$alt` for each point of interest instead"
    )
)
allknn(::FilteredTree, ::Integer; kwargs...) = not_filterable(:allknn, :knn)
allnn(::FilteredTree; kwargs...) = not_filterable(:allnn, :nn)
