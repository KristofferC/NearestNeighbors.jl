module TestFilteredTree
using NearestNeighbors
using StaticArrays
using Test

@testset "FilteredTree" begin
    data = rand(2, 200)
    q = [0.5, 0.5]
    for reorder in (true, false), Tree in (KDTree, BallTree, BruteTree)
        tree = Tree(data; reorder)
        kept = findall(iseven, 1:200)
        subtree = Tree(data[:, kept])
        ftree = FilteredTree(iseven, tree)

        idxs, dists = knn(ftree, q, 5)
        sub_idxs, sub_dists = knn(subtree, q, 5)
        @test idxs == kept[sub_idxs]
        @test dists == sub_dists
        @test nn(ftree, q) == (idxs[1], dists[1])
        @test sort!(inrange(ftree, q, 0.2)) == kept[sort!(inrange(subtree, q, 0.2))]
        @test inrangecount(ftree, q, 0.2) == inrangecount(subtree, q, 0.2)
        @test all(p -> iseven(p[1]) && iseven(p[2]), inrange_pairs(ftree, 0.1))
        @test length(inrange_pairs(ftree, 0.1)) == length(inrange_pairs(subtree, 0.1))
        @test_throws ArgumentError allknn(ftree, 3)
        @test_throws ArgumentError allknn(ftree, Int32(0))
        @test_throws ArgumentError allnn(ftree)

        # Filters combine
        both = FilteredTree(i -> i > 100, ftree)
        @test both.tree === tree
        @test all(i -> iseven(i) && i > 100, knn(both, q, 10)[1])

        # A periodic tree can be filtered, but not the other way around
        periodic = PeriodicTree(tree, zeros(2), ones(2))
        @test all(iseven, knn(FilteredTree(iseven, periodic), [0.01, 0.01], 5)[1])
        @test_throws ArgumentError PeriodicTree(ftree, zeros(2), ones(2))

        @test isempty(knn(FilteredTree(Returns(false), tree), q, 3)[1])
        @test_throws ArgumentError nn(FilteredTree(Returns(false), tree), q)
        @test occursin("FilteredTree", sprint(show, ftree))
    end

    # Creating the wrapper for every query does not allocate (older Julia
    # versions box the returned tuple)
    tree = KDTree(data)
    p = SVector(0.5, 0.5)
    nn_except(tree, p, i) = nn(FilteredTree(!=(i), tree), p)
    count_except(tree, p, i) = inrangecount(FilteredTree(j -> j != i, tree), p, 0.1)
    nn_except(tree, p, 3); count_except(tree, p, 3)
    @test (@allocated nn_except(tree, p, 3)) <= 32
    @test (@allocated count_except(tree, p, 3)) <= 32
end

end # module
