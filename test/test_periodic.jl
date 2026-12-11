module TestPeriodic
isdefined(Main, :TestSetup) || @eval Main include(joinpath(@__DIR__, "TestSetup.jl"))
using ..Main.TestSetup: sorted

using Test
using NearestNeighbors, StaticArrays, Distances, CellListMap, StableRNGs

function create_trees(data, bounds_max, reorder)
    kdtree = KDTree(data; leafsize = 1, reorder)
    balltree = BallTree(data; leafsize = 1, reorder)
    brutetree_base = BruteTree(data; reorder = false)
    bounds_min = zeros(length(bounds_max))

    pkdtree = PeriodicTree(kdtree, bounds_min, bounds_max)
    pballtree = PeriodicTree(balltree, bounds_min, bounds_max)
    pbrutetree = PeriodicTree(brutetree_base, bounds_min, bounds_max)
    btree = BruteTree(data, PeriodicEuclidean(bounds_max))
    return pkdtree, pballtree, pbrutetree, btree
end

function test_periodic_euclidean_against_brute_inrange(pkdtree, pballtree, pbrutetree, btree, point, r)
    idx_btree = sort(inrange(btree, point, r))
    idx_pkdtree = sort(inrange(pkdtree, point, r))
    idx_pballtree = sort(inrange(pballtree, point, r))
    idx_pbrutetree = sort(inrange(pbrutetree, point, r))
    return @test idx_btree == idx_pkdtree == idx_pballtree == idx_pbrutetree
end

function test_periodic_euclidean_against_brute_knn(pkdtree, pballtree, pbrutetree, btree, point, k)
    idx_btree, dists_btree = knn(btree, point, k)
    idx_pkdtree, dists_pkdtree = knn(pkdtree, point, k)
    idx_pballtree, dists_pballtree = knn(pballtree, point, k)
    idx_pbrutetree, dists_pbrutetree = knn(pbrutetree, point, k)

    # The key requirement: distances should be equal (this is the main correctness test)
    @test dists_btree ≈ dists_pkdtree ≈ dists_pballtree ≈ dists_pbrutetree

    # For indices, with ties, different trees may return different valid indices
    # We verify that all distances match the expected k-th nearest distance
    max_dist_brute = maximum(dists_btree)
    max_dist_kd = maximum(dists_pkdtree)
    max_dist_ball = maximum(dists_pballtree)
    max_dist_brute_wrap = maximum(dists_pbrutetree)

    # All maximum distances should be approximately equal (ensuring same k-th nearest distance)
    @test max_dist_brute ≈ max_dist_kd ≈ max_dist_ball ≈ max_dist_brute_wrap

    return dists_pkdtree
end

function test_data_bounds_point(data, bounds_max, point)
    for reorder in (false, true)
        pkdtree, pballtree, pbrutetree, btree = create_trees(data, bounds_max, reorder)
        for k in 1:length(data)
            dists = test_periodic_euclidean_against_brute_knn(pkdtree, pballtree, pbrutetree, btree, point, k)
            r = maximum(dists) + 0.001
            test_periodic_euclidean_against_brute_inrange(pkdtree, pballtree, pbrutetree, btree, point, r)
        end
    end
    return
end

@testset "Data bounds smoke" begin
    data = SVector{2, Float64}.([(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)])
    bounds_max = (10.0, 10.0)
    point = [8.9, 1.9]
    test_data_bounds_point(data, bounds_max, point)

    data = SVector{3, Float64}.([(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12), (13, 14, 15)])
    bounds_max = (20.0, 20.0, 20.0)
    point = [18.0, 19.0, 0.0]
    test_data_bounds_point(data, bounds_max, point)
end

# Test mixed periodic/non-periodic dimensions
@testset "Mixed periodic/non-periodic dimensions" begin
    # Create simpler data that fits within bounds
    data = SVector{2, Float64}.([(1.0, 2.0), (8.0, 9.0)])
    bounds_min = [0.0, 0.0]
    bounds_max = [10.0, Inf]  # y-dimension is non-periodic

    kdtree = KDTree(data)
    ptree = PeriodicTree(kdtree, bounds_min, bounds_max)

    # Test that 3 combinations are generated (3^1 * 1^1 = 3 combinations)
    # For periodic x-dimension: [-1, 0, 1] = 3 combinations
    # For non-periodic y-dimension: [0] = 1 combination
    # Total: 3 combinations
    @test length(ptree.combos) == 3

    # Verify the combinations are correct
    combo_values = [combo[1] for combo in ptree.combos]  # x-dimension values
    @test 0 in combo_values  # Should have original box
    @test -1 in combo_values # Should have left periodic image
    @test 1 in combo_values  # Should have right periodic image

    # All y-dimension values should be 0 (non-periodic)
    y_values = [combo[2] for combo in ptree.combos]
    @test all(y -> y == 0, y_values)

    # Test actual KNN/inrange functionality for mixed dimensions
    # Use PeriodicEuclidean as ground truth (with Inf for non-periodic dimensions)
    btree = BruteTree(data, PeriodicEuclidean([10.0, Inf]))

    # Test various query points
    test_points = [
        [1.5, 2.5],   # Near first data point
        [8.5, 8.5],   # Near second data point
        [0.5, 5.0],   # Near left boundary (should wrap)
        [9.5, 5.0],   # Near right boundary (should wrap)
        [5.0, 1.0],   # Middle x, near bottom y
        [5.0, 10.0],   # Middle x, near top y
    ]

    for query_point in test_points
        # Test KNN
        for k in 1:length(data)
            idx_btree, dists_btree = knn(btree, query_point, k)
            idx_ptree, dists_ptree = knn(ptree, query_point, k)

            # Distances should match (main correctness test)
            @test dists_btree ≈ dists_ptree
        end

        # Test inrange
        for radius in (1.0, 2.0, 5.0, 10.0)
            idx_btree = sort(inrange(btree, query_point, radius))
            idx_ptree = sort(inrange(ptree, query_point, radius))
            @test idx_btree == idx_ptree
        end
    end
end

# Test comprehensive mixed periodic/non-periodic scenarios
@testset "Comprehensive mixed dimensions" begin
    # Test different combinations of periodic/non-periodic dimensions

    # Scenario 1: First dimension periodic, second non-periodic
    data1 = SVector{2, Float64}.([(1.0, 2.0), (4.0, 5.0), (7.0, 8.0)])
    bounds_min1 = [0.0, 0.0]
    bounds_max1 = [8.0, Inf]

    kdtree1 = KDTree(data1)
    ptree1 = PeriodicTree(kdtree1, bounds_min1, bounds_max1)
    btree1 = BruteTree(data1, PeriodicEuclidean([8.0, Inf]))

    # Test boundary wrapping behavior
    test_points1 = [
        [0.5, 3.0],   # Near left boundary
        [7.5, 6.0],   # Near right boundary
        [4.0, 2.0],   # Middle
        [8.5, 4.0],   # Outside right boundary (should wrap to 0.5)
        [-0.5, 7.0],   # Outside left boundary (should wrap to 7.5)
    ]

    for query_point in test_points1
        for k in (1, length(data1))
            idx_btree, dists_btree = knn(btree1, query_point, k)
            idx_ptree, dists_ptree = knn(ptree1, query_point, k)
            @test dists_btree ≈ dists_ptree
        end

        for radius in (1.0, 3.0)
            idx_btree = sort(inrange(btree1, query_point, radius))
            idx_ptree = sort(inrange(ptree1, query_point, radius))
            @test idx_btree == idx_ptree
        end
    end

    # Scenario 2: First non-periodic, second periodic
    data2 = SVector{2, Float64}.([(2.0, 1.0), (5.0, 4.0), (8.0, 7.0)])
    bounds_min2 = [0.0, 0.0]
    bounds_max2 = [Inf, 8.0]

    kdtree2 = KDTree(data2)
    ptree2 = PeriodicTree(kdtree2, bounds_min2, bounds_max2)
    btree2 = BruteTree(data2, PeriodicEuclidean([Inf, 8.0]))

    test_points2 = [
        [3.0, 0.5],   # Near bottom boundary
        [6.0, 7.5],   # Near top boundary
        [4.0, 4.0],   # Middle
        [7.0, 8.5],   # Outside top boundary (should wrap to 0.5)
        [1.0, -0.5],   # Outside bottom boundary (should wrap to 7.5)
    ]

    for query_point in test_points2
        for k in (1, length(data2))
            idx_btree, dists_btree = knn(btree2, query_point, k)
            idx_ptree, dists_ptree = knn(ptree2, query_point, k)
            @test dists_btree ≈ dists_ptree
        end

        for radius in (1.0, 3.0)
            idx_btree = sort(inrange(btree2, query_point, radius))
            idx_ptree = sort(inrange(ptree2, query_point, radius))
            @test idx_btree == idx_ptree
        end
    end

    # Scenario 3: 3D with mixed dimensions
    data3 = SVector{3, Float64}.([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 9.0)])
    bounds_min3 = [0.0, 0.0, 0.0]
    bounds_max3 = [8.0, Inf, 10.0]  # x and z periodic, y non-periodic

    kdtree3 = KDTree(data3)
    ptree3 = PeriodicTree(kdtree3, bounds_min3, bounds_max3)
    btree3 = BruteTree(data3, PeriodicEuclidean([8.0, Inf, 10.0]))

    test_points3 = [
        [1.5, 3.0, 4.0],   # Near first data point
        [7.5, 6.0, 9.5],   # Near boundaries in periodic dimensions
        [4.0, 5.0, 5.0],   # Middle
        [8.5, 7.0, 10.5],   # Outside periodic boundaries
    ]

    for query_point in test_points3
        for k in (1, length(data3))
            idx_btree, dists_btree = knn(btree3, query_point, k)
            idx_ptree, dists_ptree = knn(ptree3, query_point, k)
            @test dists_btree ≈ dists_ptree
        end

        for radius in (2.0, 6.0)
            idx_btree = sort(inrange(btree3, query_point, radius))
            idx_ptree = sort(inrange(ptree3, query_point, radius))
            @test idx_btree == idx_ptree
        end
    end
end

# Test boundary cases and edge conditions
@testset "Boundary cases and edge conditions" begin
    # Test near-boundary points that should find neighbors through periodic wrapping
    data = SVector{2, Float64}.([(0.5, 1.0), (9.5, 8.0), (5.0, 5.0)])
    bounds_max = [10.0, 10.0]

    # Query point very close to boundary - should find wrapped neighbors
    query_point = [0.1, 1.5]  # Very close to (0.5, 1.0) and should also find (9.5, 8.0) through wrapping

    for reorder in [false, true]
        pkdtree, pballtree, pbrutetree, btree = create_trees(data, bounds_max, reorder)

        # Test that periodic tree finds same neighbors as brute tree
        test_periodic_euclidean_against_brute_knn(pkdtree, pballtree, pbrutetree, btree, query_point, 3)

        # Test with radius that should capture wrapped neighbors
        test_periodic_euclidean_against_brute_inrange(pkdtree, pballtree, pbrutetree, btree, query_point, 2.0)
    end

    # Test point exactly at boundary
    query_point = [0.0, 5.0]
    for reorder in [false, true]
        pkdtree, pballtree, pbrutetree, btree = create_trees(data, bounds_max, reorder)
        test_periodic_euclidean_against_brute_knn(pkdtree, pballtree, pbrutetree, btree, query_point, 2)
        test_periodic_euclidean_against_brute_inrange(pkdtree, pballtree, pbrutetree, btree, query_point, 1.5)
    end

    # Test point exactly at opposite boundary
    query_point = [10.0, 5.0]
    for reorder in [false, true]
        pkdtree, pballtree, pbrutetree, btree = create_trees(data, bounds_max, reorder)
        test_periodic_euclidean_against_brute_knn(pkdtree, pballtree, pbrutetree, btree, query_point, 2)
        test_periodic_euclidean_against_brute_inrange(pkdtree, pballtree, pbrutetree, btree, query_point, 1.5)
    end
end

# Test with different data distributions
@testset "Different data distributions" begin
    # Dense data near boundaries
    data = SVector{2, Float64}.([(0.1, 0.1), (0.2, 0.3), (9.8, 9.9), (9.7, 9.6), (5.0, 5.0)])
    bounds_max = [10.0, 10.0]

    query_points = [
        [0.0, 0.0],    # Corner
        [10.0, 10.0],  # Opposite corner
        [0.15, 0.2],   # Near dense cluster
        [9.75, 9.75],   # Near other dense cluster
    ]

    for query_point in query_points
        for reorder in [false, true]
            pkdtree, pballtree, pbrutetree, btree = create_trees(data, bounds_max, reorder)

            # Test all k values
            for k in 1:length(data)
                test_periodic_euclidean_against_brute_knn(pkdtree, pballtree, pbrutetree, btree, query_point, k)
            end

            # Test multiple radii
            for radius in (0.5, 1.0, 2.0, 5.0)
                test_periodic_euclidean_against_brute_inrange(pkdtree, pballtree, pbrutetree, btree, query_point, radius)
            end
        end
    end
end

# Test specific periodic scenarios with known correct answers
@testset "Periodic boundary verification" begin
    data = SVector{2, Float64}.([(0.5, 5.0), (9.5, 5.0)])
    bounds_max = [10.0, 10.0]

    queries = (
        ([0.0, 5.0], (1.0,)),
        ([10.5, 5.0], (2.0,)),
    )

    for (query_point, radii) in queries
        for reorder in (false, true)
            pkdtree, pballtree, pbrutetree, btree = create_trees(data, bounds_max, reorder)
            for k in 1:length(data)
                test_periodic_euclidean_against_brute_knn(pkdtree, pballtree, pbrutetree, btree, query_point, k)
            end
            for radius in radii
                test_periodic_euclidean_against_brute_inrange(pkdtree, pballtree, pbrutetree, btree, query_point, radius)
            end
        end
    end
end

# Test extensive periodic scenarios
@testset "Extensive periodic testing" begin
    # Larger dataset with more complex periodic interactions
    data = SVector{2, Float64}.([(0.1, 0.1), (2.0, 3.0), (5.0, 5.0), (8.0, 2.0), (9.9, 9.9)])
    bounds_max = [10.0, 10.0]

    # Test many query points systematically
    test_points = [
        [0.0, 0.0],     # Corner
        [5.0, 5.0],     # Center
        [10.0, 0.0],    # Corner
        [0.0, 10.0],    # Corner
        [10.0, 10.0],   # Corner
        [0.05, 0.05],   # Very close to boundary
        [9.95, 9.95],   # Very close to opposite boundary
        [11.0, 1.0],    # Outside box (should wrap)
        [-1.0, 9.0],     # Outside box (should wrap)
    ]

    for query_point in test_points
        for reorder in (false, true)
            pkdtree, pballtree, pbrutetree, btree = create_trees(data, bounds_max, reorder)

            for k in (1, length(data))
                test_periodic_euclidean_against_brute_knn(pkdtree, pballtree, pbrutetree, btree, query_point, k)
            end

            for radius in (0.5, 2.0)
                test_periodic_euclidean_against_brute_inrange(pkdtree, pballtree, pbrutetree, btree, query_point, radius)
            end
        end
    end
end

@testset "Large radius deduplication" begin
    bounds_max = [1.0]
    wide_data = SVector{1, Float64}.([(0.1,), (0.45,), (0.8,)])
    query = [0.05]

    for reorder in (false, true)
        pkdtree, pballtree, pbrutetree, btree = create_trees(wide_data, bounds_max, reorder)
        for radius in (0.6, 0.9, 1.4)
            test_periodic_euclidean_against_brute_inrange(pkdtree, pballtree, pbrutetree, btree, query, radius)
        end
        for k in 1:length(wide_data)
            test_periodic_euclidean_against_brute_knn(pkdtree, pballtree, pbrutetree, btree, query, k)
        end
    end

    singleton = SVector{1, Float64}.([(0.2,)])
    pkdtree, pballtree, pbrutetree, btree = create_trees(singleton, bounds_max, true)
    big_radius = 1.5
    @test sort(inrange(pkdtree, [0.2], big_radius)) == sort(inrange(btree, [0.2], big_radius))
    @test sort(inrange(pbrutetree, [0.2], big_radius)) == sort(inrange(btree, [0.2], big_radius))
    @test inrangecount(pkdtree, [0.2], big_radius) == inrangecount(btree, [0.2], big_radius)
    @test inrangecount(pbrutetree, [0.2], big_radius) == inrangecount(btree, [0.2], big_radius)
end

@testset "Deduplication is skipped only when images cannot overlap" begin
    overlap = NearestNeighbors.periodic_images_overlap
    tree = PeriodicTree(KDTree([0.0 0.3; 0.0 0.9]), [0.0, 0.0], [1.0, 4.0])
    @test !overlap(tree, 0.2)
    @test !overlap(tree, 0.49)
    @test overlap(tree, 0.5)
    @test overlap(tree, 3.0)
    # Only the periodic dimensions matter
    mixed = PeriodicTree(KDTree([0.0 0.3; 0.0 0.9]), [0.0, 0.0], [Inf, 4.0])
    @test !overlap(mixed, 1.9)
    @test overlap(mixed, 2.0)
    @test !overlap(PeriodicTree(KDTree([0.0 0.3; 0.0 0.9]), [0.0, 0.0], [Inf, Inf]), 100.0)
    # Weights scale the distance between the images
    weighted = PeriodicTree(KDTree([0.0 0.3; 0.0 0.9], WeightedEuclidean([0.25, 1.0])), [0.0, 0.0], [1.0, 4.0])
    @test !overlap(weighted, 0.2)
    @test overlap(weighted, 0.3)
    # The triangle inequality does not hold for p < 1
    @test overlap(PeriodicTree(KDTree([0.0 0.3; 0.0 0.9], Minkowski(0.5)), [0.0, 0.0], [1.0, 4.0]), 0.2)
    @test !overlap(PeriodicTree(KDTree([0.0 0.3; 0.0 0.9], Minkowski(3.5)), [0.0, 0.0], [1.0, 4.0]), 0.2)
    # No such bound is known for other metrics
    @test overlap(PeriodicTree(BruteTree([0.0 0.3; 0.0 0.9], Hamming()), [0.0, 0.0], [1.0, 4.0]), 0.0)

    # A point exactly in between two images of the query is reported once
    for Tree in (KDTree, BallTree, BruteTree), reorder in (false, true), leafsize in (1, 10)
        data = [0.0 0.25 0.5 0.75]
        tree = PeriodicTree(Tree(data; reorder, leafsize), [0.0], [1.0])
        for radius in (0.24, 0.25, 0.49, 0.5, 0.51, 0.75, 1.0, 2.5), q in 0.0:0.125:1.0
            dists = [min(abs(x - q), 1 - abs(x - q)) for x in vec(data)]
            expected = findall(<=(radius), dists)
            @test sorted(inrange(tree, [q], radius)) == expected
            @test inrangecount(tree, [q], radius) == length(expected)
            @test sorted(inrange(FilteredTree(!iseven, tree), [q], radius)) == filter(!iseven, expected)
            @test inrangecount(FilteredTree(!iseven, tree), [q], radius) == count(!iseven, expected)
        end
    end
end

# Test data validation
@testset "Data validation" begin
    # Test that data outside bounds is rejected
    data_good = SVector{2, Float64}.([(1.0, 2.0), (3.0, 4.0)])
    data_bad = SVector{2, Float64}.([(1.0, 2.0), (11.0, 4.0)])  # 11.0 > 10.0

    kdtree_good = KDTree(data_good)
    kdtree_bad = KDTree(data_bad)

    bounds_min = [0.0, 0.0]
    bounds_max = [10.0, 10.0]

    # Should work with good data
    @test isa(PeriodicTree(kdtree_good, bounds_min, bounds_max), PeriodicTree)

    # Should fail with bad data
    @test_throws ArgumentError PeriodicTree(kdtree_bad, bounds_min, bounds_max)

    # Test dimension mismatch
    @test_throws ArgumentError PeriodicTree(kdtree_good, [0.0], bounds_max)
    @test_throws ArgumentError PeriodicTree(kdtree_good, bounds_min, [10.0])

    # Test invalid box dimensions
    @test_throws ArgumentError PeriodicTree(kdtree_good, [0.0, 0.0], [-1.0, 10.0])
    @test_throws ArgumentError PeriodicTree(kdtree_good, [5.0, 0.0], [3.0, 10.0])
end

@testset "CellListMap parity" begin
    rng = StableRNG(42)
    data = [SVector{3, Float64}(rand(rng, 3)) for _ in 1:96]
    bounds_min = [0.0, 0.0, 0.0]
    bounds_max = [1.0, 1.0, 1.0]
    radius = 0.3 # < half the smallest box dimension

    tree = KDTree(data)
    ptree = PeriodicTree(tree, bounds_min, bounds_max)

    coords = reduce(hcat, data)
    pairs = neighborlist(positions = coords, cutoff = radius, unitcell = bounds_max .- bounds_min)
    adjacency = [Set{Int}() for _ in 1:length(data)]
    for (i, j, _) in pairs
        push!(adjacency[i], j)
        push!(adjacency[j], i)
    end

    for idx in eachindex(data)
        expected = sort!(collect(adjacency[idx]))
        actual = sort!(filter(!=(idx), inrange(ptree, data[idx], radius)))
        @test expected == actual
    end
end

@testset "Deep periodic wrapping" begin
    data = SVector{1, Float64}.([(0.1,), (0.9,)])
    bounds_min = [0.0]
    bounds_max = [1.0]
    kdtree = KDTree(data)
    ptree = PeriodicTree(kdtree, bounds_min, bounds_max)
    btree = BruteTree(data, PeriodicEuclidean(bounds_max))

    far_points = [[3.1], [-4.9], [25.05]]
    for query in far_points
        idx_p, dist_p = knn(ptree, query, 1)
        idx_b, dist_b = knn(btree, query, 1)
        @test dist_p ≈ dist_b atol = 1.0e-12
        @test idx_p == idx_b
        @test sort(inrange(ptree, query, 0.25)) == sort(inrange(btree, query, 0.25))
    end

    # Ensure inrangecount does not double count mirrored hits when idx storage is omitted
    count_point = [0.95]
    for radius in (0.05, 0.2, 0.6)
        @test inrangecount(ptree, count_point, radius) == inrangecount(btree, count_point, radius)
    end
end

@testset "Periodic bounds have independent coordinate types" begin
    for Tree in (KDTree, BallTree, BruteTree), T in (Int, Float32, Float64)
        tree = Tree(T[0 1])
        for (lo, hi) in (
                ([0.0], [1.5]), ([0], [1.5]), (Float32[0], [1.5]),
                (Float32[0], Float32[1.5]),
            )
            periodic = PeriodicTree(tree, lo, hi)
            @test nn(periodic, [1.4])[1] == 1
            @test nn(periodic, [1.4])[2] ≈ 0.1
            @test knn(periodic, [1.4], 2)[1] == [1, 2]
            @test inrange(periodic, [1.4], 0.2) == [1]
            @test periodic.bbox.maxes[1] == 1.5
        end
    end
end

end # module
