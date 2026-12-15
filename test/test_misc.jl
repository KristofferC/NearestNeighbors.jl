module TestMisc
isdefined(Main, :TestSetup) || @eval Main include(joinpath(@__DIR__, "TestSetup.jl"))
using ..Main.TestSetup: sorted
using ..Main.TestSetup
using NearestNeighbors
using NearestNeighbors: HyperRectangle, get_min_distance_no_end, get_max_distance_no_end
using StaticArrays
using Test
using Distances: Distances, Chebyshev, Cityblock, Minkowski, Euclidean, PeriodicEuclidean, WeightedMinkowski, Hamming

@testset "views of SVector" begin
    x = [rand(SVector{3}) for i in 1:20]
    for T in (KDTree, BruteTree, BallTree)
        for reorder in (true, false)
            S = T(x; reorder)
            @test S isa T
        end
    end
end

@testset "points as tuples" begin
    tuples = [(rand(), rand(), rand()) for _ in 1:50]
    svecs = SVector.(tuples)
    qs = [(rand(), rand(), rand()) for _ in 1:5]
    q = qs[1]
    for T in (KDTree, BruteTree, BallTree), reorder in (true, false)
        tree = T(tuples; reorder)
        ref = T(svecs; reorder)
        @test tree.data == ref.data
        @test knn(tree, q, 3) == knn(ref, SVector(q), 3)
        @test knn(tree, qs, 3) == knn(ref, SVector.(qs), 3)
        @test knn!(zeros(Int, 3), zeros(3), tree, q, 3) == knn(ref, SVector(q), 3)
        @test nn(tree, q) == nn(ref, SVector(q))
        @test nn(tree, qs) == nn(ref, SVector.(qs))
        @test sorted(inrange(tree, q, 0.4)) == sorted(inrange(ref, SVector(q), 0.4))
        @test sort.(inrange(tree, qs, 0.4)) == sort.(inrange(ref, SVector.(qs), 0.4))
        @test sorted(inrange!(Int[], tree, q, 0.4)) == sorted(inrange(ref, SVector(q), 0.4))
        @test inrangecount(tree, q, 0.4) == inrangecount(ref, SVector(q), 0.4)
        @test inrangecount(tree, qs, 0.4) == inrangecount(ref, SVector.(qs), 0.4)
        found = Int[]
        inrange((i, d) -> push!(found, i), tree, q, 0.4)
        @test sort(found) == sorted(inrange(ref, SVector(q), 0.4))
        box = HyperRectangle((0.2, 0.2, 0.2), (0.7, 0.8, 0.9))
        @test sorted(inrange(tree, box)) == sorted(inrange(ref, HyperRectangle([0.2, 0.2, 0.2], [0.7, 0.8, 0.9])))
        @test_throws ArgumentError knn(tree, (0.1, 0.2), 1)
        @test_throws ArgumentError inrange(tree, [(0.1, 0.2)], 0.1)

        rebuilt = getfield(NearestNeighbors, Symbol(nameof(T), :!))(tree, reverse(tuples))
        @test rebuilt.data == T(reverse(svecs); reorder).data
    end
    # Mixed element types are promoted
    tree = KDTree([(1, 2.0), (3, 4.0)])
    @test tree isa KDTree{SVector{2, Float64}}
    @test nn(tree, (3, 4))[1] == 2
    @test isempty(KDTree(NTuple{2, Float64}[]).data)
    @test knn(tree, NTuple{2, Float64}[], 1) == knn(tree, SVector{2, Float64}[], 1)
    @test nn(FilteredTree(i -> i != 2, tree), (3, 4))[1] == 1
    ptree = PeriodicTree(KDTree([(0.1, 0.5), (0.5, 0.5)]), (0.0, 0.0), (1.0, 1.0))
    @test nn(ptree, (0.95, 0.5))[1] == 1
    @test_throws ArgumentError KDTree([(1.0, 2.0)], Hamming())
end

@testset "periodic euclidean" begin
    pred = PeriodicEuclidean([Inf, 2.5])
    l = [0.0 0.0; 0.0 2.5]
    S = BallTree(l, pred)
    @test sorted(inrange(S, [0.0, 0.0], 1.0e-2)) == [1, 2]
end

@testset "hyperrectangle" begin
    ms = (Chebyshev(), Cityblock(), Minkowski(3.5), Euclidean())
    hr = HyperRectangle([-1.0, -2.0], [1.0, 2.0])

    # Point inside
    point = [-0.5, 0.3]
    closest_point = [-0.5, 0.3]
    furthest_point = [1.0, -2.0]
    for m in ms
        @test get_min_distance_no_end(m, hr, point) ≈ NearestNeighbors.eval_pow(m, m(closest_point, point))
        @test get_max_distance_no_end(m, hr, point) ≈ NearestNeighbors.eval_pow(m, m(furthest_point, point))
    end

    # Point outside both axis
    point = [1.5, 2.3]
    closest_point = [1.0, 2.0]
    furthest_point = [-1.0, -2.0]
    for m in ms
        @test get_min_distance_no_end(m, hr, point) ≈ NearestNeighbors.eval_pow(m, m(closest_point, point))
        @test get_max_distance_no_end(m, hr, point) ≈ NearestNeighbors.eval_pow(m, m(furthest_point, point))
    end

    # Point outside one axis
    point = [0.5, 2.3]
    closest_point = [0.5, 2.0]
    furthest_point = [-1.0, -2.0]
    for m in ms
        @test get_min_distance_no_end(m, hr, point) ≈ NearestNeighbors.eval_pow(m, m(closest_point, point))
        @test get_max_distance_no_end(m, hr, point) ≈ NearestNeighbors.eval_pow(m, m(furthest_point, point))
    end

    for m in ms
        hyper_rec = NearestNeighbors.HyperRectangle{SVector{1, Float32}}(Float32[0.5553872], Float32[0.6169486])
        point = [0.5]
        min_dist = NearestNeighbors.get_min_distance_no_end(m, hyper_rec, point)
        split_dim = 1
        split_val = 0.5844354f0
        hyper_rec_far = NearestNeighbors.HyperRectangle{SVector{1, Float32}}(Float32[0.5844354], Float32[0.6169486])
        new_min = NearestNeighbors.update_new_min(m, min_dist, hyper_rec, point[split_dim], split_dim, split_val)
        new_min_true = NearestNeighbors.get_min_distance_no_end(m, hyper_rec_far, point)
        @test new_min ≈ new_min_true
    end

    for m in ms
        hyper_rec = NearestNeighbors.HyperRectangle{SVector{2, Float64}}([0.07935189250034036, 0.682552911042077], [0.1619776648454222, 0.8046815005307764])
        point = [0.06630748183735935, 0.7541470744398973]
        min_dist = NearestNeighbors.get_min_distance_no_end(m, hyper_rec, point)
        split_dim = 2
        split_val = 0.7388396209627084
        hyper_rec_far = NearestNeighbors.HyperRectangle{SVector{2, Float64}}([0.07935189250034036, 0.682552911042077], [0.1619776648454222, 0.7388396209627084])
        new_min = NearestNeighbors.update_new_min(m, min_dist, hyper_rec, point[split_dim], split_dim, split_val)
        new_min_true = NearestNeighbors.get_min_distance_no_end(m, hyper_rec_far, point)
        @test new_min ≈ new_min_true broken = m isa Chebyshev
    end
end

@testset "selection of the split position" begin
    select_keys! = NearestNeighbors.select_keys!
    for trial in 1:500
        n = rand(1:300)
        # Few distinct values make ties (and pivots equal to the minimum) common
        keys = rand(Bool) ? rand(n) : Float64.(rand(0:rand(1:5), n))
        rand() < 0.2 && (keys[rand(1:n)] = Inf)
        rand() < 0.2 && (keys[rand(1:n)] = -Inf)
        lo = rand(1:n); hi = rand(lo:n); k = rand(lo:hi)
        orig = copy(keys)
        perm = collect(1:n)
        select_keys!(keys, perm, k, lo, hi)
        @test all(<=(keys[k]), view(keys, lo:k))
        @test all(>=(keys[k]), view(keys, k:hi))
        @test keys[k] == sort(orig[lo:hi])[k - lo + 1]
        # The permutation follows the keys and nothing outside the range moves
        @test keys == orig[perm]
        @test isperm(perm)
        @test perm[1:(lo - 1)] == 1:(lo - 1) && perm[(hi + 1):end] == (hi + 1):n
    end
    @test_throws ErrorException select_keys!([1.0, 2.0], [1, 2], 3, 1, 2)
end

@testset "bounding regions enclose their points" begin
    subtree_range = NearestNeighbors.subtree_range
    for dim in (1, 2, 5), n in (1, 7, 100, 333), leafsize in (1, 3, 10), reorder in (false, true)
        data = rand(dim, n)
        n > 3 && (data[:, 2] = data[:, 3]) # duplicate point
        points = [SVector{dim}(data[:, i]) for i in 1:n]
        for metric in (Euclidean(), Chebyshev(), Cityblock(), Minkowski(3.5), Hamming())
            tree = BallTree(data, metric; leafsize, reorder)
            td = tree.tree_data
            for index in 1:td.last_full_node
                sphere = tree.hyper_spheres[index]
                @test all(
                    z -> metric(points[tree.indices[z]], sphere.center) <= sphere.r,
                    subtree_range(td, index)
                )
            end
        end
        tree = KDTree(data; leafsize, reorder)
        @test tree.hyper_rec.mins == vec(minimum(data, dims = 2))
        @test tree.hyper_rec.maxes == vec(maximum(data, dims = 2))
    end
end

@testset "points far from the origin" begin
    # The distances between the points are close to the resolution of their
    # coordinates. Bounding regions must still enclose their points (the
    # spheres of a BallTree used to lose points to rounding in their centers).
    for T in (Float32, Float64), dim in (1, 2, 3), leafsize in (1, 3, 10), reorder in (false, true)
        offset = T === Float32 ? T(4000) : T(2)^40
        resolution = eps(offset)
        data = rand(T, dim, 500) .* (200 * resolution) .+ offset
        queries = rand(T, dim, 50) .* (200 * resolution) .+ offset
        brute = BruteTree(data)
        for Tree in (KDTree, BallTree)
            tree = Tree(data; leafsize, reorder)
            # The squared distances are whole multiples of the squared
            # resolution, which these radii stay clear of
            for radius in (6.5, 25.5, 100.5) .* resolution
                @test sorted(inrange(tree, queries, radius)) == sorted(inrange(brute, queries, radius))
                @test inrangecount(tree, queries, radius) == inrangecount(brute, queries, radius)
            end
            @test knn(tree, queries, 5)[2] == knn(brute, queries, 5)[2]
            @test nn(tree, queries)[2] == nn(brute, queries)[2]
        end
    end
end

@testset "parallel construction" begin
    # parallel=true must produce a tree identical to a serial build
    # (also exercises the Threads.@spawn path even with a single thread)
    data = rand(3, 2000)
    for T in trees
        for metric in (Euclidean(), WeightedMinkowski(rand(3) .+ 0.5, 3.0))
            for reorder in (true, false)
                serial = T(data, metric; leafsize = 5, reorder, parallel = false)
                threaded = T(data, metric; leafsize = 5, reorder, parallel = true)
                @test serial.indices == threaded.indices
                q = rand(3)
                @test knn(serial, q, 5) == knn(threaded, q, 5)
                @test sorted(inrange(serial, q, 0.3)) == sorted(inrange(threaded, q, 0.3))
            end
        end
    end
end

@testset "integer data" begin
    # Large coordinate range so exact distance ties are improbable
    data = [SVector{2, Int}(rand(1:(10^9)), rand(1:(10^9))) for _ in 1:100]
    btree = BruteTree(data)
    for T in trees
        tree = T(data)
        q = SVector(5 * 10^8, 5 * 10^8)
        @test knn(tree, q, 5) == knn(btree, q, 5)
        @test sorted(inrange(tree, q, 3 * 10^8)) == sorted(inrange(btree, q, 3 * 10^8))
    end

    # Integer matrix input (issues #13, #196)
    data_mat = rand(1:(10^9), 2, 100)
    btree_mat = BruteTree(data_mat)
    for T in trees
        tree = T(data_mat)
        q = rand(2) .* 10^9
        idx, dist = knn(tree, q, 5)
        bidx, bdist = knn(btree_mat, q, 5)
        @test idx == bidx
        @test dist ≈ bdist
    end
    # BallTree with Hamming on integer data (issue #13); Hamming distances are
    # small integers so ties are common — compare distances and counts only
    data_h = rand(1:4, 10, 100)
    bh = BallTree(data_h, Hamming())
    bth = BruteTree(data_h, Hamming())
    @test knn(bh, data_h[:, 1], 3)[2] == knn(bth, data_h[:, 1], 3)[2]
    @test inrangecount(bh, data_h[:, 1], 3) == inrangecount(bth, data_h[:, 1], 3)
end

@testset "vector of Vector queries" begin
    # Queries as a vector of plain (non-static) vectors (issue #85)
    data = rand(3, 100)
    for T in trees_with_brute
        tree = T(data)
        points = [rand(3) for _ in 1:5]
        idxs, dists = knn(tree, points, 2)
        idxs_s, dists_s = knn(tree, SVector{3}.(points), 2)
        @test idxs == idxs_s
        # SIMD accumulation order differs between Vector and SVector points,
        # so distances can differ by an ulp
        @test all(dists .≈ dists_s)
        @test sorted(inrange(tree, points, 0.3)) == sorted(inrange(tree, SVector{3}.(points), 0.3))
        # Dimension mismatch is caught per point
        @test_throws ArgumentError knn(tree, [rand(3), rand(2)], 2)
    end
end

@testset "tree data with non-static point type" begin
    # BruteTree can store plain `Vector` points whose length is not encoded in
    # the type; the input checks must read the dimension from the data (issue #249)
    data = [rand(3) for _ in 1:20]
    tree = BruteTree(data)
    stree = BruteTree(SVector{3}.(data))
    q = rand(3)
    Q = rand(3, 5)

    @test nn(tree, data[5]) == (5, 0.0)
    idxs, dists = knn(tree, q, 3)
    idxs_s, dists_s = knn(stree, q, 3)
    @test idxs == idxs_s
    @test dists ≈ dists_s
    @test knn(tree, Q, 2)[1] == knn(stree, Q, 2)[1]
    @test sorted(inrange(tree, q, 0.5)) == sorted(inrange(stree, q, 0.5))
    @test sorted(inrange(tree, Q, 0.5)) == sorted(inrange(stree, Q, 0.5))
    @test inrangecount(tree, q, 0.5) == inrangecount(stree, q, 0.5)
    @test allnn(tree)[1] == allnn(stree)[1]
    @test allknn(tree, 3)[1] == allknn(stree, 3)[1]
    @test occursin("Dimensions: 3", sprint(show, tree))

    @test_throws ArgumentError nn(tree, rand(4))
    @test_throws ArgumentError knn(tree, rand(4, 2), 2)
    @test_throws ArgumentError inrange(tree, rand(2), 0.5)

    # With no points the dimension is unknown and the check is skipped
    empty_tree = BruteTree(Vector{Float64}[])
    @test occursin("Dimensions: unknown", sprint(show, empty_tree))
end

@testset "knn! output eltype" begin
    data = rand(2, 20)
    for T in trees_with_brute
        tree = T(data)
        q = rand(2)
        idxs64, dists64 = knn(tree, q, 3)
        idxs32 = zeros(Int32, 3)
        dists32 = zeros(Float32, 3)
        knn!(idxs32, dists32, tree, q, 3)
        @test idxs32 == idxs64
        @test dists32 ≈ Float32.(dists64)
    end
end

@testset "rebuilding constructors ($T!)" for (T, T!) in ((KDTree, KDTree!), (BallTree, BallTree!))
    v1 = [rand(SVector{3, Float64}) for _ in 1:500]
    v2 = [rand(SVector{3, Float64}) for _ in 1:300]
    q = rand(3)

    t1 = T(v1; leafsize = 10)
    buf = t1.data
    ibuf = t1.indices
    t2 = T!(t1, v2)
    ref = T(v2; leafsize = 10) # leafsize is inherited from the old tree
    @test knn(t2, q, 5) == knn(ref, q, 5)
    @test sorted(inrange(t2, q, 0.3)) == sorted(inrange(ref, q, 0.3))
    @test t2.data === buf # storage was actually reused
    @test t2.indices === ibuf
    @test t2.tree_data.leafsize == 10

    # The consumed tree is invalidated: using it in any way throws
    @test_throws ArgumentError knn(t1, q, 5)
    @test_throws ArgumentError inrange(t1, q, 0.3)
    @test_throws ArgumentError allknn(t1, 2)
    @test_throws ArgumentError allnn(t1)
    @test_throws ArgumentError inrange_pairs(t1, 0.3)
    @test_throws ArgumentError treeroot(t1)
    @test_throws ArgumentError T!(t1, v2)
    @test_throws ArgumentError PeriodicTree(t1, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    @test occursin("invalid", sprint(show, t1))

    # Rebuilding with more points grows the buffers
    t3 = T!(t2, v1)
    @test knn(t3, q, 5) == knn(T(v1; leafsize = 10), q, 5)

    # A PeriodicTree wrapping a consumed tree also throws on queries
    pdata = [rand(SVector{3, Float64}) for _ in 1:50]
    pk = T(pdata)
    pt = PeriodicTree(pk, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    T!(pk, v2)
    @test_throws ArgumentError knn(pt, q, 2)

    # data must not alias the old tree's storage
    @test_throws ArgumentError T!(t3, t3.data)

    # Non-reordered trees store the input array directly
    t4 = T(v1; reorder = false, leafsize = 10)
    t5 = T!(t4, v2)
    @test !t5.reordered && t5.data === v2
    @test knn(t5, q, 5) == knn(T(v2; reorder = false, leafsize = 10), q, 5)
end

@testset "rebuilding constructors (BruteTree!)" begin
    v1 = [rand(SVector{3, Float64}) for _ in 1:100]
    v2 = [rand(SVector{3, Float64}) for _ in 1:60]
    q = rand(3)

    b1 = BruteTree(v1)
    buf = b1.data
    b2 = BruteTree!(b1, v2)
    @test b2.data === buf
    @test knn(b2, q, 3) == knn(BruteTree(v2), q, 3)
    @test_throws ArgumentError knn(b1, q, 1)
    @test_throws ArgumentError BruteTree!(b1, v2)
    @test occursin("invalid", sprint(show, b1))

    # BruteTree just copies the data, so rebuilding from the tree's own
    # storage is fine
    b3 = BruteTree!(b2, b2.data)
    @test knn(b3, q, 3) == knn(BruteTree(v2), q, 3)
end

@testset "skip all points" begin
    data = rand(2, 20)
    for T in trees_with_brute
        tree = T(data)
        @test_throws ArgumentError nn(FilteredTree(!(Returns(true)), tree), rand(2))
        # knn returns fewer than k results when everything is skipped
        idxs, dists = knn(FilteredTree(!(Returns(true)), tree), rand(2), 3)
        @test isempty(idxs) && isempty(dists)
    end
end

@testset "argument checks and conversions" begin
    data = rand(2, 50)
    tree = KDTree(data)
    q = rand(2)

    # Points without the dimension in their type
    vdata = [rand(2) for _ in 1:20]
    @test_throws ArgumentError KDTree(vdata)
    @test_throws ArgumentError BallTree(vdata)
    btree = BruteTree(vdata)
    box = HyperRectangle([0.2, 0.2], [0.8, 0.8])
    @test sorted(inrange(btree, box)) == findall(p -> all(0.2 .<= p .<= 0.8), vdata)
    @test_throws ArgumentError inrange(btree, HyperRectangle([0.0], [1.0]))

    # Unsupported metrics
    @test_throws ArgumentError KDTree(data, Hamming())
    @test_throws ArgumentError BallTree(data, Distances.SqEuclidean())

    # `k` of any integer type
    @test knn(tree, q, Int32(3)) == knn(tree, q, 3)
    @test knn!(zeros(Int, 3), zeros(3), tree, q, UInt8(3)) == knn(tree, q, 3)
    @test allknn(tree, Int16(2)) == allknn(tree, 2)

    # Corners of a box with different types or lengths
    @test HyperRectangle([0, 0], [1.0, 1.0]) isa HyperRectangle{Vector{Float64}}
    @test_throws DimensionMismatch HyperRectangle([0.0], [1.0, 1.0])

    # Unsupported combinations of trees
    ptree = PeriodicTree(tree, [0.0, 0.0], [1.0, 1.0])
    @test_throws ArgumentError PeriodicTree(ptree, [0.0, 0.0], [1.0, 1.0])
    @test_throws ArgumentError inrange_pairs(ptree, 0.1)
end

@testset "public names" begin
    if VERSION >= v"1.11"
        @test Base.ispublic(NearestNeighbors, :VectorOfVectors)
    end
end

end # module
