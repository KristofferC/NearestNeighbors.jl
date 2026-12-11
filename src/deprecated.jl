# Deprecated in 0.4, to be removed in 1.0

# `sortres` and `skip` used to be optional positional arguments. Both are gone:
# kNN searches always sort their result by distance, range searches never sort
# (that is a `sort!` of the result), and a `FilteredTree` restricts a search to
# a subset of the points.
# Every arity is its own method (no default arguments) so that the warning
# points at the caller.
const KNN_SEARCHES = (:knn, :knn!, :allknn)
for (f, impl, args, has_sortres) in (
        (:knn,           :knn_impl,           (:(tree::NNTree), :(points::AbstractVecOrMat), :(k::Int)), true),
        (:knn!,          :knn_impl!,          (:(idxs::AbstractVector{<:Integer}), :(dists::AbstractVector), :(tree::NNTree),
                                               :(point::AbstractVector{<:Number}), :(k::Int)), true),
        (:nn,            :nn_impl,            (:(tree::NNTree), :(points::AbstractVecOrMat)), false),
        (:allknn,        :allknn_impl,        (:(tree::NNTree), :(k::Int)), true),
        (:allnn,         :allnn_impl,         (:(tree::NNTree),), false),
        (:inrange,       :inrange_impl,       (:(tree::NNTree), :(points::AbstractVecOrMat), :(radius::Number)), true),
        (:inrange!,      :inrange_impl!,      (:(idxs::AbstractVector), :(tree::NNTree), :(point::AbstractVector{<:Number}),
                                               :(radius::Number)), true),
        (:inrangecount,  :inrangecount_impl,  (:(tree::NNTree), :(points::AbstractVecOrMat), :(radius::Number)), false),
        (:inrange_pairs, :inrange_pairs_impl, (:(tree::NNTree), :(radius::Number)), true),
    )
    names = [a.args[1] for a in args]
    filtered = "use a `FilteredTree` to restrict the search to a subset of the points: " *
               "`$f($(join(replace(names, :tree => "FilteredTree(!skip, tree)"), ", ")))`"
    msg_sortres = if f in KNN_SEARCHES
        "the `sortres` argument of `$f` is deprecated, the result is now always sorted by distance"
    else
        "the `sortres` argument of `$f` is deprecated, sort the result instead"
    end
    msg_skip = if f in (:allknn, :allnn)
        "the `skip` argument of `$f` is deprecated, call `$(f === :allknn ? "knn" : "nn")` " *
        "with a `FilteredTree` for each point instead"
    else
        "the `skip` argument of `$f` is deprecated, $filtered"
    end
    # kNN searches sort even if `sortres = false` was passed
    sortres = f in KNN_SEARCHES ? true : :sortres
    if has_sortres
        @eval function $f($(args...), sortres::Bool)
            Base.depwarn($msg_sortres, $(QuoteNode(f)))
            return $impl($(names...), $sortres, Returns(false))
        end
        @eval function $f($(args...), sortres::Bool, skip::F) where {F}
            Base.depwarn($msg_sortres * ". Also, " * $msg_skip, $(QuoteNode(f)))
            return $impl($(names...), $sortres, skip)
        end
    else
        @eval function $f($(args...), skip::F) where {F}
            Base.depwarn($msg_skip, $(QuoteNode(f)))
            return $impl($(names...), skip)
        end
    end
end
