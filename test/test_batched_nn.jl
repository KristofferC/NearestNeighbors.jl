module TestBatchedNN
using NearestNeighbors, StaticArrays, Test

@testset "Batched scalar nearest-neighbor search" begin
    for Tree in (KDTree, BallTree, BruteTree), T in (Float32, Float64), reorder in (false, true)
        data = T[0.1 0.3 0.6 0.9; 0.2 0.8 0.5 0.1]
        tree = Tree(data; leafsize = 1, reorder)
        periodic = PeriodicTree(tree, zeros(T, 2), ones(T, 2))
        queries = [0.12 0.7 0.91; 0.21 0.6 0.05]
        for t in (tree, periodic), skip in (Returns(false), ==(1))
            expected = [nn(FilteredTree(!skip, t), q) for q in eachcol(queries)]
            for points in (queries, view(queries, :, :), collect.(eachcol(queries)), SVector{2}.(eachcol(queries)))
                idx, dist = nn(FilteredTree(!skip, t), points)
                @test idx == first.(expected)
                @test dist ≈ T.(last.(expected))
                @test eltype(dist) === T
            end
            @test nn(FilteredTree(!skip, t), zeros(2, 0)) == (Int[], T[])
            @test nn(FilteredTree(!skip, t), SVector{2, Float64}[]) == (Int[], T[])
            @test_throws ArgumentError nn(FilteredTree(!(Returns(true)), t), queries)
            @test_throws ArgumentError nn(FilteredTree(!(Returns(true)), t), collect.(eachcol(queries)))
            @test_throws ArgumentError nn(FilteredTree(!skip, t), zeros(3, 2))
            @test_throws ArgumentError nn(FilteredTree(!skip, t), [[0.0, 0.0], [0.0]])
            @test_throws ArgumentError nn(FilteredTree(!skip, t), [NaN 0.0; 0.0 0.0])
        end
    end
end
end
