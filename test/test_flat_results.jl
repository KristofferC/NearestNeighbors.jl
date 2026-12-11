module TestFlatResults
using NearestNeighbors
using StaticArrays
using Test

# Queries with several points store their results contiguously
@testset "flat results" begin
    data = rand(2, 2000)
    queries = rand(2, 700)
    for Tree in (KDTree, BallTree, BruteTree), reorder in (true, false), parallel in (true, false)
        tree = Tree(data; reorder)
        for t in (tree, PeriodicTree(tree, zeros(2), ones(2)), FilteredTree(isodd, tree)),
                q in (queries, SVector{2}.(eachcol(queries)))
            single(f) = [f(queries[:, i]) for i in axes(queries, 2)]

            idxs, dists = knn(t, q, 4; parallel)
            @test idxs == single(p -> knn(t, p, 4)[1])
            @test all(dists .≈ single(p -> knn(t, p, 4)[2]))
            @test idxs.data isa Vector{Int} && length(idxs.data) == 4 * 700
            @test dists.data isa Vector{Float64}

            # Results of different lengths
            idxs, dists = knn(t, q, 4; parallel, maxdist = 0.02)
            @test idxs == single(p -> knn(t, p, 4; maxdist = 0.02)[1])
            @test length.(dists) == length.(idxs)
            @test length(idxs.data) == sum(length, idxs) < 4 * 700

            in_range = inrange(t, q, 0.03; parallel)
            @test sort!.(collect.(in_range)) == single(p -> sort!(inrange(t, p, 0.03)))
            @test length(in_range.data) == sum(length, in_range)
            @test inrangecount(t, q, 0.03) == length.(in_range)
        end
        idxs, dists = allknn(tree, 3; parallel)
        @test idxs == [knn(FilteredTree(!=(i), tree), data[:, i], 3)[1] for i in axes(data, 2)]
        @test length(idxs.data) == 3 * 2000
    end
    # No query points
    tree = KDTree(data)
    @test isempty(knn(tree, zeros(2, 0), 3)[1])
    @test isempty(inrange(tree, SVector{2, Float64}[], 0.1))
    @test all(isempty, knn(tree, queries, 0)[1])
end

@testset "VectorOfVectors" begin
    v = NearestNeighbors.VectorOfVectors([1, 2, 3, 4, 5], [1, 3, 3, 6])
    @test v == [[1, 2], Int[], [3, 4, 5]]
    @test length(v) == 3
    @test_throws BoundsError v[4]
    @test summary(v) == "3-element VectorOfVectors{Int64}"
    # Elements are views of the data
    v[1][1] = 10
    @test v.data[1] == 10
    @test collect(v[3]) isa Vector{Int}
end

end # module
