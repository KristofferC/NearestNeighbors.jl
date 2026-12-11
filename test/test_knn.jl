module TestKnn
# Does not test leafsize
# Does not test different metrics
isdefined(Main, :TestSetup) || @eval Main include(joinpath(@__DIR__, "TestSetup.jl"))
using ..Main.TestSetup: metrics, trees_with_brute
using NearestNeighbors
using StaticArrays
using Test
using Distances: evaluate, WeightedEuclidean

@testset "knn" begin
    @testset "metric" for metric in [metrics; WeightedEuclidean(ones(2))]
        @testset "tree type" for TreeType in trees_with_brute
            function test(data)
                tree = TreeType(data, metric; leafsize = 2)

                idxs, dists = knn(tree, [0.8, 0.8], 1)
                @test idxs[1] == 8 # Should be closest to top right corner
                @test evaluate(metric, [0.2, 0.2], zeros(2)) ≈ dists[1]

                idxs, dists = nn(tree, [0.8, 0.8])
                @test idxs == 8
                @test evaluate(metric, [0.2, 0.2], zeros(2)) ≈ dists

                idxs, dists = knn(tree, [0.1, 0.8], 3)
                @test idxs == [3, 2, 5]

                X = [0.8 0.1; 0.8 0.8]
                idxs1, dists1 = knn(tree, X, 1)
                idxs2, dists2 = knn(tree, view(X, :, 1:2), 1)
                @test idxs1 == idxs2
                @test dists1 == dists2
                @test idxs1[1][1] == 8
                @test idxs1[2][1] == 3

                idxs, dists = nn(tree, X)
                @test idxs[1] == 8
                @test idxs[2] == 3

                idxs, dists = knn(tree, [SVector{2, Float64}(0.8, 0.8), SVector{2, Float64}(0.1, 0.8)], 1)
                @test idxs[1][1] == 8
                @test idxs[2][1] == 3

                idxs, dists = nn(tree, [SVector{2, Float64}(0.8, 0.8), SVector{2, Float64}(0.1, 0.8)])
                @test idxs[1] == 8
                @test idxs[2] == 3

                idxs, dists = knn(tree, [1 // 10, 8 // 10], 3)
                @test idxs == [3, 2, 5]

                @test_throws ArgumentError knn(tree, [0.1, 0.8], -1) # k < 0
                @test_throws ArgumentError knn(tree, [0.1, 0.8], 10) # k > n_points
                @test_throws ArgumentError knn(tree, [0.1], 10) # n_dim != trees dim

                empty_tree = TreeType(rand(2, 0), metric; leafsize = 2)
                idxs, dists = knn(empty_tree, [0.5, 0.5], 0)
                @test idxs == Int[]
                @test_throws ArgumentError knn(empty_tree, [0.1, 0.8], -1) # k < 0
                @test_throws ArgumentError knn(empty_tree, [0.1, 0.8], 1)  # k > n_points

                one_point_tree = TreeType([0.2, 0.8], metric)
                idxs, dists = knn(one_point_tree, data, 1)
                @test idxs == repeat([[1]], size(data, 2))
                @test_throws ArgumentError knn(one_point_tree, [0.1, 0.8], -1) # k < 0
                @test_throws ArgumentError knn(one_point_tree, [0.1, 0.8], 2)  # k > n_points
            end
            # 8 node rectangle
            data = [
                0.0 0.0 0.0 0.5 0.5 1.0 1.0 1.0;
                0.0 0.5 1.0 0.0 1.0 0.0 0.5 1.0
            ]
            test(data)
            test(view(data, :, :))
        end
    end
end

@testset "knn skip" begin
    @testset "tree type" for TreeType in trees_with_brute
        data = rand(2, 1000)
        function test(data)
            tree = TreeType(data)

            idxs, dists = knn(tree, data[:, 10], 2)
            first_idx = idxs[1]
            second_idx = idxs[2]

            idxs, dists = knn(FilteredTree(!(i -> i == first_idx), tree), data[:, 10], 2)
            @test idxs[1] == second_idx
        end
        data = rand(2, 1000)
        test(data)
        test(view(data, :, :))
    end

    data = [[0.13380863416387367, 0.7845254987714512], [0.1563342025559629, 0.7956456895676077], [0.23320094627474594, 0.9055515160266435]]
    tree = KDTree(hcat(map(p -> [p[1], p[2]], data)...))
    nearest, distance = knn(FilteredTree(!(x -> x == 2), tree), [0.15, 0.8], 3)
    @test nearest == [1, 3]
    @test distance ≈ [0.02239688629947563, 0.13440059522389006]
end

@testset "weighted" begin
    m = WeightedEuclidean([1.0e-5, 1])
    data = [
        0 0 1
        0 1 0.0
    ]
    tree = KDTree(data, m, leafsize = 1)
    p = [1, 0.9]
    @test nn(tree, p)[1] == 2
end

import Tensors
@testset "Tensors.Vec (no `StaticArrays.setindex` defined)" begin
    vdata = [rand(Tensors.Vec{2}) for _ in 1:30] # should be bigger than leaf size
    sdata = SVector{2}.(vdata)
    vpoints = [rand(Tensors.Vec{2}) for _ in 1:2]
    spoints = SVector{2}.(vpoints)
    for TreeType in trees_with_brute
        vtree = TreeType(vdata)
        stree = TreeType(sdata)
        idx1, dist1 = nn(vtree, vpoints)
        idx2, dist2 = nn(stree, spoints)
        idx3, dist3 = nn(stree, vpoints)
        idx4, dist4 = nn(vtree, spoints)
        @test idx1 == idx2 == idx3 == idx4
        @test dist1 ≈ dist2 ≈ dist3 ≈ dist4
    end
end


@testset "subarray" begin
    dynamic_view(X) = [StaticArrays.SizedVector{length(v)}(v) for v in eachslice(X; dims = ndims(X))]
    data = randn(10, 1000)
    view = dynamic_view(data)
    @test KDTree(view) isa KDTree
end

@testset "view" begin
    points = rand(SVector{3, Float64}, 100)
    kdtree = KDTree(points)
    idxs, dists = knn(kdtree, view(points, 1:10), 3)
    @test idxs isa AbstractVector{<:AbstractVector{Int}}
    @test dists isa AbstractVector{<:AbstractVector{Float64}}
end

@testset "mutating" begin
    for T in (KDTree, BallTree, BruteTree)
        data = T(rand(Float32, 3, 100))
        idxs = Vector{Int32}(undef, 3)
        dists = Vector{Float32}(undef, 3)
        knn!(idxs, dists, data, [0.5, 0.5, 0.5], 3)
        idxs2, dists2 = knn(data, [0.5, 0.5, 0.5], 3)
        @test idxs == idxs2
        @test dists ≈ Float32.(dists2)
    end
end

@testset "inferrability matrix" begin
    function foo(data, point)
        b = KDTree(data)
        return knn(b, point, 1)
    end

    @inferred foo([1.0 3.4; 4.5 3.4], [4.5; 3.4])
end

@testset "Sorted partial kNN results" begin
    for Tree in (KDTree, BallTree, BruteTree), reorder in (false, true)
        tree = Tree([0.8 0.3 0.6]; reorder)
        @test knn(FilteredTree(!(==(3)), tree), [0.0], 3) == ([2, 1], [0.3, 0.8])
        @test knn(FilteredTree(!(Returns(true)), tree), [0.0], 3) == (Int[], Float64[])
        for mask in 0:7
            skip = i -> !iszero(mask & (1 << (i - 1)))
            idx, dist = knn(FilteredTree(!skip, tree), [0.0], 3)
            expected = filter(i -> !skip(i), [2, 3, 1])
            @test idx == expected
            @test dist == [0.8, 0.3, 0.6][expected]
        end
    end
end

end # module
