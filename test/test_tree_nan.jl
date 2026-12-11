module TestTreeNan
# Tests for KDTree, BallTree, BruteTree that reject data containing NaNs
isdefined(Main, :TestSetup) || @eval Main include(joinpath(@__DIR__, "TestSetup.jl"))
using ..Main.TestSetup: sorted
using ..Main.TestSetup
using NearestNeighbors
using StaticArrays
using Test
using Distances: evaluate

@testset "Trees reject NaNs" begin
    data_vec = [SVector{2, Float64}(NaN, 0.0), SVector{2, Float64}(1.0, 1.0)]
    data_mat = [NaN 0.0; 1.0 1.0]

    for TreeType in (KDTree, BallTree, BruteTree)
        @test_throws ArgumentError TreeType(data_vec)
        @test_throws ArgumentError TreeType(data_mat)
    end
end

@testset "Trees handle points at infinity" begin
    # Points at infinity are allowed: finite-distance neighbors take precedence,
    # and infinite points must not corrupt the results for the finite points
    # (issue #78: Inf points used to poison BallTree bounding spheres with NaNs)
    coords = [
        29882.5 25974.3 Inf Inf 17821.8 Inf Inf Inf Inf Inf 16322.0;
        9279.86 9286.35 Inf Inf 10320.4 Inf Inf Inf Inf Inf 11459.0;
        0.0     0.0     Inf Inf 0.0     Inf Inf Inf Inf Inf 0.0
    ]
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
        bidx, bdist = knn(btree, q, 2)
        for TreeType in (KDTree, BallTree)
            tree = TreeType(data; leafsize = rand(1:10))
            idx, dist = knn(tree, q, 2)
            @test idx == bidx
            @test dist ≈ bdist
            @test sorted(inrange(tree, q, 15.0)) == sorted(inrange(btree, q, 15.0))
        end
    end
end

@testset "knn rejects NaNs" begin
    for TreeType in (KDTree, BallTree, BruteTree)
        data = [SVector{2, Float64}(0.0, 0.0), SVector{2, Float64}(1.0, 1.0)]
        tree = TreeType(data)

        # Single query point (vector) containing NaN
        @test_throws ArgumentError knn(tree, [NaN, 0.0], 1)

        # Vector-of-vectors query containing NaN
        query_vec = [SVector{2, Float64}(NaN, 0.0)]
        @test_throws ArgumentError knn(tree, query_vec, 1)

        # Matrix query containing NaN
        query_mat = [NaN 0.0; 0.0 1.0]
        @test_throws ArgumentError knn(tree, query_mat, 1)
    end
end

@testset "inrange rejects NaNs" begin
    for TreeType in (KDTree, BallTree, BruteTree)
        data = [SVector{2, Float64}(0.0, 0.0), SVector{2, Float64}(1.0, 1.0)]
        tree = TreeType(data)

        # Single query point (vector) containing NaN
        @test_throws ArgumentError inrange(tree, [NaN, 0.0], 1.0)

        # Vector-of-vectors query containing NaN
        query_vec = [SVector{2, Float64}(NaN, 0.0)]
        @test_throws ArgumentError inrange(tree, query_vec, 1.0)

        # Matrix query containing NaN
        query_mat = [NaN 0.0; 0.0 1.0]
        @test_throws ArgumentError inrange(tree, query_mat, 1.0)
    end
end

@testset "inrangecount rejects NaNs" begin
    for TreeType in (KDTree, BallTree, BruteTree)
        data = [SVector{2, Float64}(0.0, 0.0), SVector{2, Float64}(1.0, 1.0)]
        tree = TreeType(data)

        # Single query point (vector) containing NaN
        @test_throws ArgumentError inrangecount(tree, [NaN, 0.0], 1.0)

        # Vector-of-vectors query containing NaN
        query_vec = [SVector{2, Float64}(NaN, 0.0)]
        @test_throws ArgumentError inrangecount(tree, query_vec, 1.0)

        # Matrix query containing NaN
        query_mat = [NaN 0.0; 0.0 1.0]
        @test_throws ArgumentError inrangecount(tree, query_mat, 1.0)
    end
end

@testset "Return infinite-distance neighbors" begin
    for Tree in (KDTree, BallTree, BruteTree), reorder in (false, true)
        tree = Tree([0.0 Inf]; reorder)
        @test knn(tree, [0.0], 1) == ([1], [0.0])
        @test knn(tree, [0.0], 2) == ([1, 2], [0.0, Inf])
        @test knn(FilteredTree(!(i -> i == 2), tree), [0.0], 2) == ([1], [0.0])
        @test nn(FilteredTree(!(==(1)), tree), [0.0]) == (2, Inf)
        inf_tree = Tree([Inf Inf]; reorder, leafsize = 1)
        @test nn(inf_tree, [0.0])[1] in (1, 2)
        @test nn(inf_tree, [0.0])[2] == Inf
        idx, dist = knn(inf_tree, [0.0], 2)
        @test sort(idx) == [1, 2]
        @test dist == [Inf, Inf]
        # Inf - Inf produces NaN, so these queries still have no neighbor.
        @test knn(inf_tree, [Inf], 2) == (Int[], Float64[])
        @test_throws ArgumentError nn(inf_tree, [Inf])
        @test_throws ArgumentError allnn(inf_tree)

        tree = Tree([0.8 0.3 Inf]; reorder, leafsize = 1)
        for skip in (Returns(false), i -> false)
            idx, dist = knn(FilteredTree(!skip, tree), [0.0], 3)
            @test sort(idx) == [1, 2, 3]
            @test sort(dist) == [0.3, 0.8, Inf]
            @test dist == [0.8, 0.3, Inf][idx]
            @test idx == [2, 1, 3]
            idxbuf, distbuf = zeros(Int, 3), zeros(3)
            result = knn!(idxbuf, distbuf, FilteredTree(!skip, tree), [0.0], 3)
            @test result[1] === idxbuf
            @test result[2] === distbuf
            @test result == (idx, dist)
            # A full result fits fixed-size buffers; a partial one cannot be
            # held and must leave both buffers at their original length
            for (ib, db) in ((zeros(Int, 3), view(zeros(3), :)), (view(zeros(Int, 3), :), zeros(3)))
                @test knn!(ib, db, FilteredTree(!skip, tree), [0.0], 3) == (idx, dist)
                @test_throws ArgumentError knn!(ib, db, FilteredTree(!(==(3)), tree), [0.0], 3)
                @test length(ib) == length(db) == 3
            end
        end
        for queries in (reshape([0.0], 1, :), [[0.0]])
            @test knn(tree, queries, 3) == ([[2, 1, 3]], [[0.3, 0.8, Inf]])
            @test nn(FilteredTree(!(i -> i != 3), tree), queries) == ([3], [Inf])
        end
        periodic = PeriodicTree(tree, [0.0], [Inf])
        @test knn(periodic, [0.0], 3) == ([2, 1, 3], [0.3, 0.8, Inf])
        @test nn(FilteredTree(!(i -> i != 3), periodic), [0.0]) == (3, Inf)
        idx, dist = allknn(tree, 2)
        @test idx[1:2] == [[2, 3], [1, 3]]
        @test sort(idx[3]) == [1, 2]
        @test dist == [[0.5, Inf], [0.5, Inf], [Inf, Inf]]
        idx, dist = allnn(tree)
        @test idx[1:2] == [2, 1]
        @test idx[3] in (1, 2)
        @test dist == [0.5, 0.5, Inf]
        @test knn(tree, [0.0], 0) == (Int[], Float64[])
    end
end

@testset "Infinite distances, unfilled heaps, and pruning" begin
    # Exercise both child choices, heaps with multiple Inf ties, and NaN bounds.
    # Compare distances and eligibility, since tied indices may differ by tree.
    cases = (
        ([Inf -Inf Inf 0.0 2.0 -Inf 1.0], ([0.0], [Inf], [-Inf])),
        ([Inf Inf Inf Inf Inf Inf Inf], ([0.0], [Inf])),
        ([1.0e308 -1.0e308 1.0e308 -1.0e308 1.0e308 -1.0e308 0.0], ([0.0], [1.0e308])),
        (
            [Inf 0.0 -Inf Inf 1.0 2.0 3.0; 0.0 Inf 1.0 Inf 2.0 3.0 4.0],
            ([0.0, 0.0], [Inf, 0.0], [0.0, Inf]),
        ),
    )
    for (data, queries) in cases, metric in metrics,
            Tree in (KDTree, BallTree, BruteTree), reorder in (false, true), leafsize in (1, 2, 10)
        inner_tree = Tree(data, metric; reorder, leafsize)
        periodic = PeriodicTree(inner_tree, fill(-Inf, size(data, 1)), fill(Inf, size(data, 1)))
        for tree in (inner_tree, periodic), q in queries, skip in (Returns(false), iseven, Returns(true))
            expected_dists = [evaluate(metric, p, q) for p in eachcol(data)]
            eligible = [i for i in eachindex(expected_dists) if !skip(i) && !isnan(expected_dists[i])]
            ordered = sort(expected_dists[eligible])
            if isempty(eligible)
                @test_throws ArgumentError nn(FilteredTree(!skip, tree), q)
            else
                idx, dist = nn(FilteredTree(!skip, tree), q)
                @test idx in eligible
                @test dist == first(ordered)
                @test dist == expected_dists[idx]
            end
            for k in (1, 3, size(data, 2))
                idx, dist = knn(FilteredTree(!skip, tree), q, k)
                @test length(idx) == min(k, length(eligible))
                @test all(in(eligible), idx)
                @test allunique(idx)
                @test dist == expected_dists[idx]
                @test sort(dist) == ordered[1:min(k, end)]
                @test issorted(dist)
                idxbuf, distbuf = zeros(Int, k), zeros(k)
                @test knn!(idxbuf, distbuf, FilteredTree(!skip, tree), q, k) == (idx, dist)
            end
        end
    end
end

@testset "Periodic infinite-distance neighbors" begin
    for Tree in (KDTree, BallTree, BruteTree), reorder in (false, true), leafsize in (1, 10)
        # The only mirror box has an infinite lower bound for this query.
        tree = PeriodicTree(Tree([1.0 2.0]; reorder, leafsize), [0.0], [Inf])
        @test nn(FilteredTree(!(==(1)), tree), [-Inf]) == (2, Inf)
        @test sort(knn(tree, [-Inf], 2)[1]) == [1, 2]

        # Multiple mirrors must not duplicate Inf neighbors or displace closer ones.
        data = [0.1 0.3 0.6 0.9; Inf Inf 0.0 0.0]
        tree = PeriodicTree(Tree(data; reorder, leafsize), [0.0, 0.0], [1.0, Inf])
        idx, dist = knn(tree, [0.0, 0.0], 4)
        @test idx[1:2] == [4, 3]
        @test sort(idx[3:4]) == [1, 2]
        @test dist ≈ [0.1, 0.4, Inf, Inf]
        idx, dist = knn(FilteredTree(!(i -> i == 3), tree), [0.0, 0.0], 4)
        @test sort(idx) == [1, 2, 4]
        @test dist ≈ [0.1, Inf, Inf]
        @test nn(FilteredTree(!(i -> i != 3), tree), [0.0, Inf]) == (3, Inf)
        idx, dist = allnn(tree)
        @test all(i -> idx[i] != i, eachindex(idx))
        @test dist ≈ [Inf, Inf, 0.3, 0.3]
    end
end

end # module
