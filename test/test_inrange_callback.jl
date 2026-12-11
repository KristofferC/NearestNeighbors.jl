module TestInrangeCallback
using NearestNeighbors
using StaticArrays
using Test

@testset "inrange with a function" begin
    data = rand(2, 300)
    q = [0.9, 0.1]
    for reorder in (true, false), Tree in (KDTree, BallTree, BruteTree), r in (0.05, 0.3, 0.8, 2.0)
        tree = Tree(data; reorder, leafsize = 5)
        periodic = PeriodicTree(tree, zeros(2), ones(2))
        for t in (tree, periodic, FilteredTree(isodd, tree), FilteredTree(isodd, periodic))
            idxs, dists = Int[], Float64[]
            @test inrange((i, d) -> (push!(idxs, i); push!(dists, d)), t, q, r) === nothing
            @test sort(idxs) == sort!(inrange(t, q, r))
            # The distances are those that a kNN search reports
            all_idxs, all_dists = knn(t, q, t isa FilteredTree ? 150 : 300)
            expected = Dict(zip(all_idxs, all_dists))
            @test all(i -> dists[i] ≈ expected[idxs[i]], eachindex(idxs))
            @test all(<=(r), dists)
        end
    end
    tree = KDTree(data)
    @test_throws ArgumentError inrange((i, d) -> nothing, tree, [0.5], 0.1)
    @test_throws ArgumentError inrange((i, d) -> nothing, tree, [NaN, 0.5], 0.1)
    @test_throws ArgumentError inrange((i, d) -> nothing, tree, q, -1.0)

    # A reduction over the points in range allocates at most the closure,
    # however many points are in range
    weights = rand(300)
    function total_weight!(total, tree, weights, p, r)
        total[] = 0.0
        inrange(tree, p, r) do i, d
            total[] += weights[i] * d
        end
        return total[]
    end
    p = SVector(0.5, 0.5)
    total = Ref(0.0)
    for t in (tree, BallTree(data), FilteredTree(isodd, tree))
        @test total_weight!(total, t, weights, p, 0.2) ≈
            sum(i -> weights[i] * sqrt(sum(abs2, data[:, i] - p)), inrange(t, p, 0.2))
        @test (@allocated total_weight!(total, t, weights, p, 0.2)) <= 32
    end
end

end # module
