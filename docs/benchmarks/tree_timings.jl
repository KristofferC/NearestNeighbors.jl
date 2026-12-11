# Generates docs/src/assets/tree_timings.csv, the data behind the figure in
# the "Which tree to use" section of the manual. Run with
#
#     julia --project=docs --threads=1 docs/benchmarks/tree_timings.jl
#
# and commit the updated file.
using NearestNeighbors
using Random

const NPOINTS = 100_000
const NQUERIES = 1_000
const K = 10
const DIMS = (2, 3, 4, 6, 8, 12, 16)

# Minimum time in seconds over a few runs
function mintime(f; runs = 5)
    f() # compile
    return minimum(@elapsed(f()) for _ in 1:runs)
end

# Build on a single thread (`BruteTree` has nothing to build in parallel)
build(Tree, data) = Tree === BruteTree ? Tree(data) : Tree(data; parallel = false)

rng = Xoshiro(1)
open(joinpath(@__DIR__, "..", "src", "assets", "tree_timings.csv"), "w") do io
    println(io, "tree,dim,build_ms,knn_us_per_query")
    for dim in DIMS
        data = rand(rng, dim, NPOINTS)
        queries = rand(rng, dim, NQUERIES)
        for Tree in (KDTree, BallTree, BruteTree)
            build_time = mintime(() -> build(Tree, data))
            tree = build(Tree, data)
            query = mintime(() -> knn(tree, queries, K); runs = Tree === BruteTree ? 2 : 5)
            println(
                io, nameof(Tree), ",", dim, ",", round(build_time * 1.0e3; sigdigits = 3), ",",
                round(query / NQUERIES * 1.0e6; sigdigits = 3)
            )
            @info "done" Tree dim
        end
    end
end
