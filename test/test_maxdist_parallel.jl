module TestMaxdistParallel
using NearestNeighbors
using StaticArrays
using Test

@testset "knn with maxdist" begin
    data = rand(3, 500)
    queries = rand(3, 20)
    for reorder in (true, false), Tree in (KDTree, BallTree, BruteTree), metric in (Euclidean(), Chebyshev())
        tree = Tree(data, metric; reorder)
        for t in (tree, PeriodicTree(tree, zeros(3), ones(3)), FilteredTree(isodd, tree)), r in (0.0, 0.05, 0.2, 10.0)
            for q in eachcol(queries)
                idxs, dists = knn(t, q, 8)
                keep = dists .< r
                @test knn(t, q, 8; maxdist = r) == (idxs[keep], dists[keep])
                ib, db = zeros(Int, 8), zeros(8)
                @test knn!(ib, db, t, q, 8; maxdist = r) == (idxs[keep], dists[keep])
            end
            idxs, dists = knn(t, queries, 8)
            @test knn(t, queries, 8; maxdist = 0.2) == ([i[d .< 0.2] for (i, d) in zip(idxs, dists)],
                                                         [d[d .< 0.2] for d in dists])
        end
        idxs, dists = allknn(tree, 4)
        @test allknn(tree, 4; maxdist = 0.1) == ([i[d .< 0.1] for (i, d) in zip(idxs, dists)],
                                                  [d[d .< 0.1] for d in dists])
    end
    tree = KDTree(data)
    @test_throws ArgumentError knn(tree, queries, 3; maxdist = -1.0)
    @test_throws ArgumentError knn(tree, queries[:, 1], 3; maxdist = -1.0)
    # A partial result needs buffers that can shrink
    @test_throws ArgumentError knn!(view(zeros(Int, 3), :), zeros(3), tree, [0.5, 0.5, 0.5], 3; maxdist = 0.0)
end

@testset "parallel queries" begin
    data = rand(2, 5000)
    queries = rand(2, 3000)
    query_vecs = SVector{2}.(eachcol(queries))
    for Tree in (KDTree, BallTree, BruteTree)
        tree = Tree(data)
        for t in (tree, PeriodicTree(tree, zeros(2), ones(2)), FilteredTree(isodd, tree)), q in (queries, query_vecs)
            @test knn(t, q, 3; parallel = true) == knn(t, q, 3; parallel = false)
            @test nn(t, q; parallel = true) == nn(t, q; parallel = false)
            @test inrange(t, q, 0.02; parallel = true) == inrange(t, q, 0.02; parallel = false)
            @test inrangecount(t, q, 0.02; parallel = true) == inrangecount(t, q, 0.02; parallel = false)
        end
        @test allknn(tree, 3; parallel = true) == allknn(tree, 3; parallel = false)
        @test allnn(tree; parallel = true) == allnn(tree; parallel = false)
        # Errors are the same with and without threads
        nothing_left = FilteredTree(Returns(false), tree)
        @test_throws ArgumentError nn(nothing_left, queries; parallel = true)
        @test_throws ArgumentError nn(nothing_left, queries; parallel = false)
        # The keyword is accepted for a single point
        @test knn(tree, queries[:, 1], 3; parallel = true) == knn(tree, queries[:, 1], 3)
    end
end

@testset "constructors" begin
    data = rand(2, 100)
    q = [0.5, 0.5]
    for (Tree, Tree!) in ((KDTree, KDTree!), (BallTree, BallTree!), (BruteTree, BruteTree!))
        # Mutating constructors take a matrix
        tree = Tree(rand(2, 50))
        tree = Tree!(tree, data)
        @test knn(tree, q, 5) == knn(Tree(data), q, 5)
        @test_throws ArgumentError Tree!(tree, rand(3, 10))
        # All trees take `parallel`
        @test knn(Tree(data; parallel = false), q, 5) == knn(Tree(data), q, 5)
        @test knn(Tree(SVector{2}.(eachcol(data)); parallel = false), q, 5) == knn(Tree(data), q, 5)
    end
end

end # module
