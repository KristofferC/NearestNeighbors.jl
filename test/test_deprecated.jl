module TestDeprecated
isdefined(Main, :TestSetup) || @eval Main include(joinpath(@__DIR__, "TestSetup.jl"))
using ..Main.TestSetup: sorted
using NearestNeighbors
using Test

@testset "positional sortres and skip" begin
    # kNN results are sorted whatever `sortres` is
    data = rand(2, 50)
    queries = rand(2, 5)
    q = queries[:, 1]
    skip = isodd
    for tree in (KDTree(data), BallTree(data), BruteTree(data))
        @test (@test_deprecated knn(tree, q, 3, true)) == knn(tree, q, 3)
        @test (@test_deprecated knn(tree, q, 3, false)) == knn(tree, q, 3)
        @test (@test_deprecated knn(tree, q, 3, true, skip)) == knn(FilteredTree(!skip, tree), q, 3)
        @test (@test_deprecated knn(tree, queries, 3, true, skip)) == knn(FilteredTree(!skip, tree), queries, 3)
        idxs, dists = zeros(Int, 3), zeros(3)
        @test (@test_deprecated knn!(idxs, dists, tree, q, 3, true, skip)) == knn(FilteredTree(!skip, tree), q, 3)
        @test (@test_deprecated nn(tree, q, skip)) == nn(FilteredTree(!skip, tree), q)
        @test (@test_deprecated nn(tree, queries, skip)) == nn(FilteredTree(!skip, tree), queries)
        @test (@test_deprecated allknn(tree, 3, true)) == allknn(tree, 3)
        @test (@test_deprecated allknn(tree, 3, true, skip)) == allknn(FilteredTree(!skip, tree), 3)
        @test (@test_deprecated allnn(tree, skip)) == allnn(FilteredTree(!skip, tree))
        @test (@test_deprecated inrange(tree, q, 0.3, true)) == sorted(inrange(tree, q, 0.3))
        @test (@test_deprecated inrange(tree, queries, 0.3, true, skip)) == sorted(inrange(FilteredTree(!skip, tree), queries, 0.3))
        @test (@test_deprecated inrange!(Int[], tree, q, 0.3, true, skip)) == sorted(inrange(FilteredTree(!skip, tree), q, 0.3))
        @test (@test_deprecated inrangecount(tree, q, 0.3, skip)) == inrangecount(FilteredTree(!skip, tree), q, 0.3)
        @test (@test_deprecated inrangecount(tree, queries, 0.3, skip)) == inrangecount(FilteredTree(!skip, tree), queries, 0.3)
        @test (@test_deprecated inrange_pairs(tree, 0.3, true)) == sorted(inrange_pairs(tree, 0.3))
        @test (@test_deprecated inrange_pairs(tree, 0.3, true, skip)) == sorted(inrange_pairs(FilteredTree(!skip, tree), 0.3))
    end
end

@testset "DataFreeTree" begin
    data = rand(2, 50)
    dftree = @test_deprecated DataFreeTree(KDTree, data)
    @test injectdata(dftree, data) isa KDTree
end

end # module
