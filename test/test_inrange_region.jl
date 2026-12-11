module TestInrangeRegion
using NearestNeighbors
using StaticArrays
using Test
using Distances: Hamming

@testset "inrange with a HyperRectangle" begin
    for T in (Float64, Float32), dim in (1, 2, 3, 5), reorder in (true, false)
        data = rand(T, dim, 500)
        brute = BruteTree(data)
        trees = (
            KDTree(data; leafsize = 7, reorder), KDTree(data, Chebyshev(); reorder),
            BallTree(data; leafsize = 7, reorder), BallTree(data, Cityblock(); reorder),
            BallTree(data, Hamming(); reorder), brute,
        )
        for _ in 1:20
            a, b = rand(T, dim) .* T(1.4) .- T(0.2), rand(T, dim) .* T(1.4) .- T(0.2)
            mins, maxes = min.(a, b), max.(a, b)
            region = HyperRectangle(mins, maxes)
            expected = findall(p -> all(mins .<= p .<= maxes), collect(eachcol(data)))
            for tree in trees
                @test sort!(inrange(tree, region)) == expected
                @test inrangecount(tree, region) == length(expected)
                @test sort!(inrange!(Int32[], tree, region)) == expected
                evens = FilteredTree(iseven, tree)
                @test sort!(inrange(evens, region)) == filter(iseven, expected)
                @test inrangecount(evens, region) == count(iseven, expected)
                found = Int[]
                @test inrange(i -> push!(found, i), tree, region) === nothing
                @test sort!(found) == expected
            end
        end
        for tree in trees
            # The whole tree and nothing of it
            everything = HyperRectangle(fill(T(-1), dim), fill(T(2), dim))
            @test sort!(inrange(tree, everything)) == 1:500
            @test inrangecount(tree, everything) == 500
            @test isempty(inrange(tree, HyperRectangle(fill(T(2), dim), fill(T(3), dim))))
            # Bounds are inclusive
            p = data[:, 17]
            @test inrange(tree, HyperRectangle(p, p)) == [17]
        end
    end

    data = rand(2, 50)
    tree = KDTree(data)
    # Static vectors and other element types work as bounds
    @test sort!(inrange(tree, HyperRectangle(SVector(0, 0), SVector(1, 1)))) == 1:50
    @test_throws ArgumentError inrange(tree, HyperRectangle(zeros(3), ones(3)))
    @test_throws ArgumentError inrange(tree, HyperRectangle([NaN, 0.0], ones(2)))
    @test_throws ArgumentError inrange(tree, HyperRectangle(zeros(2), [1.0, NaN]))
    @test_throws ArgumentError inrange!([1], tree, HyperRectangle(zeros(2), ones(2)))
    periodic = PeriodicTree(tree, zeros(2), ones(2))
    @test_throws ArgumentError inrange(periodic, HyperRectangle(zeros(2), ones(2)))
    @test isempty(inrange(KDTree(zeros(2, 0)), HyperRectangle(zeros(2), ones(2))))
end

@testset "PeriodicTree from a HyperRectangle" begin
    data = rand(2, 100)
    tree = KDTree(data)
    box = HyperRectangle([0.0, 0.0], [1.0, 1.0])
    q = [0.99, 0.01]
    @test knn(PeriodicTree(tree, box), q, 5) == knn(PeriodicTree(tree, box.mins, box.maxes), q, 5)
    @test_throws ArgumentError PeriodicTree(FilteredTree(isodd, tree), box)
end

end # module
