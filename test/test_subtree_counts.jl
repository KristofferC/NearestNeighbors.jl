module TestSubtreeCounts
isdefined(Main, :TestSetup) || @eval Main include(joinpath(@__DIR__, "TestSetup.jl"))
using ..Main.TestSetup: sorted
using NearestNeighbors, StaticArrays, Test
using NearestNeighbors: TreeData, subtree_npoints, subtree_range, get_leaf_range

function count_leaves(td, index)
    if index > td.n_internal_nodes
        return length(get_leaf_range(td, index))
    end
    return count_leaves(td, 2index) + count_leaves(td, 2index + 1)
end

@testset "Subtree populations" begin
    @test subtree_npoints(TreeData(SVector{1, Float64}[], 2), 1) == 0
    for n in 1:100, leafsize in 1:16
        td = TreeData(fill(SVector(0.0), n), leafsize)
        for index in 1:td.last_full_node
            @test subtree_npoints(td, index) == count_leaves(td, index)
        end
    end
end

function collect_leaves(td, index)
    if index > td.n_internal_nodes
        return collect(get_leaf_range(td, index))
    end
    return vcat(collect_leaves(td, 2index), collect_leaves(td, 2index + 1))
end

@testset "Subtrees own a contiguous range of points" begin
    @test isempty(subtree_range(TreeData(SVector{1, Float64}[], 2), 1))
    for n in 1:100, leafsize in 1:16
        td = TreeData(fill(SVector(0.0), n), leafsize)
        @test subtree_range(td, 1) == 1:n
        for index in 1:td.last_full_node
            @test subtree_range(td, index) == collect_leaves(td, index)
        end
    end
end

@testset "Enclosed subtrees are added in full" begin
    # A radius that encloses whole subtrees but not the entire tree
    data = rand(2, 300)
    for Tree in (KDTree, BallTree), leafsize in (1, 4, 25), reorder in (false, true)
        tree = Tree(data; leafsize, reorder)
        brute = BruteTree(data)
        for radius in (0.3, 0.6, 2.0), skip in (Returns(false), iseven)
            point = [0.4, 0.6]
            expected = sorted(inrange(FilteredTree(!skip, brute), [point], radius))[1]
            @test sorted(inrange(FilteredTree(!skip, tree), [point], radius))[1] == expected
            @test inrangecount(FilteredTree(!skip, tree), point, radius) == length(expected)
            idxs = Int32[]
            @test sorted(inrange!(idxs, FilteredTree(!skip, tree), point, radius)) == expected
        end
    end
end

@testset "Enclosed counts preserve skipping and periodic deduplication" begin
    for Tree in (KDTree, BallTree), leafsize in (1, 3, 8), reorder in (false, true)
        data = reshape(collect(0.0:0.1:0.9), 1, :)
        tree = Tree(data; leafsize, reorder)
        @test inrangecount(tree, [0.5], 10.0) == 10
        @test inrangecount(FilteredTree(!iseven, tree), [0.5], 10.0) == 5
        @test inrangecount(FilteredTree(!(Returns(true)), tree), [0.5], 10.0) == 0
        periodic = PeriodicTree(tree, [0.0], [1.0])
        @test inrangecount(periodic, [0.5], 10.0) == 10
        @test inrangecount(FilteredTree(!iseven, periodic), [0.5], 10.0) == 5
        for radius in (0.05, 0.25, 0.55)
            @test inrangecount(tree, [0.52], radius) == inrangecount(BruteTree(data), [0.52], radius)
        end
    end
end
end
