module TestInrange
# Does not test leafsize
isdefined(Main, :TestSetup) || @eval Main include(joinpath(@__DIR__, "TestSetup.jl"))
using ..Main.TestSetup: sorted
using ..Main.TestSetup: trees_with_brute
using NearestNeighbors
using StaticArrays
using Test
using Distances: Euclidean

@testset "inrange" begin
    @testset "metric" for metric in [Euclidean()]
        @testset "tree type" for TreeType in trees_with_brute
            function test(data)
                tree = TreeType(data, metric; leafsize=2)
                dosort = true

                idxs = sorted(inrange(tree, [1.1, 1.1, 1.1], 0.2))
                @test idxs == [8] # Only corner 8 at least 0.2 distance away from [1.1, 1.1, 1.1]
                counts = inrangecount(tree, [1.1, 1.1, 1.1], 0.2)
                @test counts == 1

                idxs = sorted(inrange(tree, [0.0, 0.0, 0.5], 0.6))
                @test idxs == [1, 2] # Corner 1 and 2 at least 0.6 distance away from [0.0, 0.0, 0.5]
                counts = inrangecount(tree, [0.0, 0.0, 0.5], 0.6)
                @test counts == 2

                idxs = sorted(inrange(tree, [0, 0, 0], 0.6))
                @test idxs == [1]
                counts = inrangecount(tree, [0, 0, 0], 0.6)
                @test counts == 1

                X = [0.0 0.0; 0.0 0.0; 0.5 0.0]
                idxs1 = sorted(inrange(tree, X, 0.6))
                idxs2 = sorted(inrange(tree, view(X,:,1:2), 0.6))
                @test idxs1 == idxs2
                @test idxs1[1] == [1,2]
                @test idxs1[2] == [1]
                counts1 = inrangecount(tree, X, 0.6)
                counts2 = inrangecount(tree, view(X,:,1:2), 0.6)
                @test counts1 == counts2
                @test counts1 == [2, 1]

                idxs = sorted(inrange(tree, [SVector{3,Float64}(0.0, 0.0, 0.5), SVector{3,Float64}(0.0, 0.0, 0.0)], 0.6))
                @test idxs[1] == [1,2]
                @test idxs[2] == [1]
                counts = inrangecount(tree, [SVector{3,Float64}(0.0, 0.0, 0.5), SVector{3,Float64}(0.0, 0.0, 0.0)], 0.6)
                @test counts == [2, 1]

                idxs = sorted(inrange(tree, [0.33333333333, 0.33333333333, 0.33333333333], 1))
                @test idxs == [1, 2, 3, 5]
                counts = inrangecount(tree, [0.33333333333, 0.33333333333, 0.33333333333], 1)
                @test counts == 4

                idxs = sorted(inrange(tree, [0.5, 0.5, 0.5], 0.2))
                @test idxs == []
                counts = inrangecount(tree, [0.5, 0.5, 0.5], 0.2)
                @test counts == 0

                idxs = sorted(inrange(tree, [0.5, 0.5, 0.5], 1.0))
                @test idxs == [1, 2, 3, 4, 5, 6, 7, 8]
                counts = inrangecount(tree, [0.5, 0.5, 0.5], 1.0)
                @test counts == 8

                @test_throws ArgumentError inrange(tree, rand(3), -0.1)
                @test_throws ArgumentError inrange(tree, rand(5), 1.0)

                empty_tree = TreeType(rand(3,0), metric)
                idxs = inrange(empty_tree, [0.5, 0.5, 0.5], 1.0)
                @test idxs == []
                counts = inrangecount(empty_tree, [0.5, 0.5, 0.5], 1.0)
                @test counts == 0

                one_point_tree = TreeType([0.5, 0.5, 0.5], metric)
                idxs = inrange(one_point_tree, data, 1.0)
                @test idxs == repeat([[1]], size(data, 2))
                counts = inrangecount(one_point_tree, data, 1.0)
                @test counts == repeat([1], size(data, 2))
            end
            data = [0.0 0.0 0.0 0.0 1.0 1.0 1.0 1.0;
                    0.0 0.0 1.0 1.0 0.0 0.0 1.0 1.0;
                    0.0 1.0 0.0 1.0 0.0 1.0 0.0 1.0] # 8 node cube
            test(data)
            test(view(data, :, :))
        end
    end
end

@testset "skip and batched queries" begin
    data = rand(3, 500)
    data[:, 10:14] .= data[:, 9] # duplicate points
    queries = rand(3, 20)
    query_vecs = [SVector{3}(queries[:, i]) for i in 1:20]
    skip = i -> i % 3 == 0
    # Leaves larger than 64 points take a separate code path
    for TreeType in trees_with_brute, leafsize in (1, 10, 64, 65, 200), reorder in (false, true)
        tree = TreeType(data; leafsize, reorder)
        brute = BruteTree(data)
        for radius in (0.0, 0.1, 0.3, 0.7, 2.0)
            expected = [sorted(inrange(brute, queries[:, i], radius)) for i in 1:20]
            @test sorted(inrange(tree, queries, radius)) == expected
            @test sorted(inrange(tree, query_vecs, radius)) == expected
            @test sort!.(inrange(tree, queries, radius)) == expected
            @test inrangecount(tree, queries, radius) == length.(expected)
            # `skip` is supported for all kinds of query points
            expected_skip = [filter(!skip, x) for x in expected]
            @test sorted(inrange(FilteredTree(!skip, tree), queries, radius)) == expected_skip
            @test sorted(inrange(FilteredTree(!skip, tree), query_vecs, radius)) == expected_skip
            @test [sorted(inrange(FilteredTree(!skip, tree), q, radius)) for q in query_vecs] == expected_skip
            @test inrangecount(FilteredTree(!skip, tree), queries, radius) == length.(expected_skip)
            @test all(isempty, inrange(FilteredTree(!(Returns(true)), tree), queries, radius))
            # Results are appended in the element type of the given vector
            idxs = sorted(inrange!(Int32[], FilteredTree(!skip, tree), query_vecs[1], radius))
            @test idxs isa Vector{Int32} && idxs == expected_skip[1]
        end
    end
    # The results of a batched query do not overlap
    tree = KDTree(data)
    idxs = inrange(tree, queries, 0.5)
    idxs[1] .= -1
    @test all(>(0), idxs[2])
    @test inrange(tree, zeros(3, 0), 0.5) == Vector{Int}[]
end

@testset "view" begin
    points = rand(SVector{3, Float64}, 100)
    kdtree = KDTree(points)
    idxs = inrange(kdtree, view(points, 1:10), 0.1)
    @test idxs isa AbstractVector{<:AbstractVector{Int}}
end

@testset "mutating" begin
    for T in (KDTree, BallTree, BruteTree)
        data = T(rand(3, 100))
        idxs = Vector{Int32}(undef, 0)
        inrange!(idxs, data, [0.5, 0.5, 0.5], 1.0)
        idxs2 = inrange(data, [0.5, 0.5, 0.5], 3)
        @test idxs == idxs2
    end
end

@testset "inferrability matrix" begin
    function foo(data, point)
        b = KDTree(data)
        return inrange(b, point, 0.1)
    end

    function foo2(data, point)
        b = KDTree(data)
        return inrangecount(b, point, 0.1)
    end

    @inferred foo([1.0 3.4; 4.5 3.4], [4.5; 3.4])
    @inferred foo2([1.0 3.4; 4.5 3.4], [4.5; 3.4])
end

end # module
