module TestInrangeCallback
using NearestNeighbors
using StaticArrays
using Test

@testset "inrange with a function" begin
    data = rand(2, 300)
    q = [0.9, 0.1]
    for reorder in (true, false), Tree in (KDTree, BallTree, BruteTree), r in (0.05, 0.3, 2.0)
        tree = Tree(data; reorder, leafsize = 5)
        for t in (tree, PeriodicTree(tree, zeros(2), ones(2)), FilteredTree(isodd, tree))
            idxs = Int[]
            @test inrange(i -> push!(idxs, i), t, q, r) === nothing
            @test sort!(idxs) == sort!(inrange(t, q, r))
        end
    end
    tree = KDTree(data)
    @test_throws ArgumentError inrange(identity, tree, [0.5], 0.1)
    @test_throws ArgumentError inrange(identity, tree, [NaN, 0.5], 0.1)
    @test_throws ArgumentError inrange(identity, tree, q, -1.0)

    # A reduction over the points in range allocates at most the closure,
    # however many points are in range
    weights = rand(300)
    function total_weight!(total, tree, weights, p, r)
        total[] = 0.0
        inrange(tree, p, r) do i
            total[] += weights[i]
        end
        return total[]
    end
    p = SVector(0.5, 0.5)
    total = Ref(0.0)
    for t in (tree, BallTree(data), FilteredTree(isodd, tree))
        @test total_weight!(total, t, weights, p, 0.2) ≈ sum(weights[inrange(t, p, 0.2)])
        @test (@allocated total_weight!(total, t, weights, p, 0.2)) <= 32
    end
end

end # module
