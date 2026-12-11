module TestTreeNan
# Tests for KDTree, BallTree, BruteTree that reject data containing NaNs
isdefined(Main, :TestSetup) || @eval Main include(joinpath(@__DIR__, "TestSetup.jl"))
using ..Main.TestSetup
using NearestNeighbors
using StaticArrays
using Test

@testset "Trees reject NaNs" begin
    data_vec = [SVector{2,Float64}(NaN, 0.0), SVector{2,Float64}(1.0, 1.0)]
    data_mat = [NaN 0.0; 1.0 1.0]

    for TreeType in (KDTree, BallTree, BruteTree)
        @test_throws ArgumentError TreeType(data_vec)
        @test_throws ArgumentError TreeType(data_mat)
    end
end

@testset "Trees handle points at infinity" begin
    # Points at infinity are allowed: they are never returned as neighbors of
    # finite queries but must not corrupt the results for the finite points
    # (issue #78: Inf points used to poison BallTree bounding spheres with NaNs)
    coords = [29882.5 25974.3 Inf Inf 17821.8 Inf Inf Inf Inf Inf 16322.0;
              9279.86 9286.35 Inf Inf 10320.4 Inf Inf Inf Inf Inf 11459.0;
              0.0     0.0     Inf Inf 0.0     Inf Inf Inf Inf Inf 0.0]
    point = [17889.55, 2094.45, 0.0]
    for TreeType in (KDTree, BallTree, BruteTree)
        idxs, dists = knn(TreeType(coords), point, 1)
        @test idxs == [5]
        @test dists ≈ [8226.228994198984]
    end

    # Random stress with full-Inf and partial-Inf points of mixed signs
    for trial in 1:20
        dim = rand(1:3)
        n = rand(5:60)
        data = randn(dim, n) .* 10
        for _ in 1:rand(0:div(n, 3))
            j = rand(1:n)
            if rand() < 0.5
                data[:, j] .= rand((-Inf, Inf))
            else
                data[rand(1:dim), j] = rand((-Inf, Inf))
            end
        end
        btree = BruteTree(data)
        q = randn(dim) .* 10
        bidx, bdist = knn(btree, q, 2, true)
        for TreeType in (KDTree, BallTree)
            tree = TreeType(data; leafsize = rand(1:10))
            idx, dist = knn(tree, q, 2, true)
            @test idx == bidx
            @test dist ≈ bdist
            @test inrange(tree, q, 15.0, true) == inrange(btree, q, 15.0, true)
        end
    end
end

@testset "knn rejects NaNs" begin
    for TreeType in (KDTree, BallTree, BruteTree)
        data = [SVector{2,Float64}(0.0, 0.0), SVector{2,Float64}(1.0, 1.0)]
        tree = TreeType(data)

        # Single query point (vector) containing NaN
        @test_throws ArgumentError knn(tree, [NaN, 0.0], 1)

        # Vector-of-vectors query containing NaN
        query_vec = [SVector{2,Float64}(NaN, 0.0)]
        @test_throws ArgumentError knn(tree, query_vec, 1)

        # Matrix query containing NaN
        query_mat = [NaN 0.0; 0.0 1.0]
        @test_throws ArgumentError knn(tree, query_mat, 1)
    end
end

@testset "inrange rejects NaNs" begin
    for TreeType in (KDTree, BallTree, BruteTree)
        data = [SVector{2,Float64}(0.0, 0.0), SVector{2,Float64}(1.0, 1.0)]
        tree = TreeType(data)

        # Single query point (vector) containing NaN
        @test_throws ArgumentError inrange(tree, [NaN, 0.0], 1.0)

        # Vector-of-vectors query containing NaN
        query_vec = [SVector{2,Float64}(NaN, 0.0)]
        @test_throws ArgumentError inrange(tree, query_vec, 1.0)

        # Matrix query containing NaN
        query_mat = [NaN 0.0; 0.0 1.0]
        @test_throws ArgumentError inrange(tree, query_mat, 1.0)
    end
end

@testset "inrangecount rejects NaNs" begin
    for TreeType in (KDTree, BallTree, BruteTree)
        data = [SVector{2,Float64}(0.0, 0.0), SVector{2,Float64}(1.0, 1.0)]
        tree = TreeType(data)

        # Single query point (vector) containing NaN
        @test_throws ArgumentError inrangecount(tree, [NaN, 0.0], 1.0)

        # Vector-of-vectors query containing NaN
        query_vec = [SVector{2,Float64}(NaN, 0.0)]
        @test_throws ArgumentError inrangecount(tree, query_vec, 1.0)

        # Matrix query containing NaN
        query_mat = [NaN 0.0; 0.0 1.0]
        @test_throws ArgumentError inrangecount(tree, query_mat, 1.0)
    end
end

@testset "Return only finite-distance neighbors" begin
    for Tree in (KDTree, BallTree, BruteTree), reorder in (false, true)
        tree = Tree([0.0 Inf]; reorder)
        @test knn(tree, [0.0], 1) == ([1], [0.0])
        @test knn(tree, [0.0], 2) == ([1], [0.0])
        @test knn(tree, [0.0], 2, false, i -> i == 2) == ([1], [0.0])
        @test knn(Tree([Inf Inf]; reorder), [0.0], 1) == (Int[], Float64[])
        @test_throws ArgumentError nn(Tree([Inf Inf]; reorder), [0.0])

        tree = Tree([0.8 0.3 Inf]; reorder, leafsize=1)
        for skip in (Returns(false), i -> false), sortres in (false, true)
            idx, dist = knn(tree, [0.0], 3, sortres, skip)
            @test sort(idx) == [1, 2]
            @test sort(dist) == [0.3, 0.8]
            @test dist == [0.8, 0.3, Inf][idx]
            sortres && @test idx == [2, 1]
            idxbuf, distbuf = zeros(Int, 3), zeros(3)
            result = knn!(idxbuf, distbuf, tree, [0.0], 3, sortres, skip)
            @test result[1] === idxbuf
            @test result[2] === distbuf
            @test result == (idx, dist)
            # Fixed-size buffers cannot hold a partial result; both keep their length
            for (ib, db) in ((zeros(Int, 3), view(zeros(3), :)), (view(zeros(Int, 3), :), zeros(3)))
                @test_throws ArgumentError knn!(ib, db, tree, [0.0], 3, sortres, skip)
                @test length(ib) == length(db) == 3
            end
            for (ib, db) in ((zeros(Int, 2), view(zeros(2), :)), (view(zeros(Int, 2), :), zeros(2)))
                @test sort(knn!(ib, db, tree, [0.0], 2, sortres, skip)[2]) == [0.3, 0.8]
            end
        end
        for queries in (reshape([0.0], 1, :), [[0.0]])
            @test knn(tree, queries, 3, true) == ([[2, 1]], [[0.3, 0.8]])
        end
        periodic = PeriodicTree(tree, [0.0], [Inf])
        @test knn(periodic, [0.0], 3, true) == ([2, 1], [0.3, 0.8])
        idx, dist = allknn(tree, 2, true)
        @test idx == [[2], [1], Int[]]
        @test dist == [[0.5], [0.5], Float64[]]
        @test_throws ArgumentError allnn(tree)
        @test knn(tree, [0.0], 0) == (Int[], Float64[])
    end
end

end # module
