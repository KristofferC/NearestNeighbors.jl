# Tree traversal

Visualization, debugging and custom algorithms sometimes need to walk the
nodes of a tree and look at the points and regions stored there. This is
supported for `KDTree` and `BallTree`.

Nodes are represented by [`TreeNode`](@ref) handles:

* [`treeroot`](@ref) returns the root node of a tree.
* [`treeregion`](@ref) returns the region of a node: a
  [`HyperRectangle`](@ref) for a `KDTree`, a [`HyperSphere`](@ref) for a
  `BallTree`.
* [`leafpoints`](@ref) returns a zero-copy view of the points in a leaf.
* [`leaf_point_indices`](@ref) returns the indices of those points in the
  original data.

## Walkers

[`preorder`](@ref), [`postorder`](@ref) and [`leaves`](@ref) iterate over the
nodes of a tree:

```@repl traversal
import Random; Random.seed!(2) # hide
using NearestNeighbors
tree = BallTree(rand(2, 120); leafsize = 10)
largest = argmax(node -> treeregion(node).r, leaves(tree))
treeregion(largest)
leaf_point_indices(largest)
```

## AbstractTrees.jl

The nodes also implement the
[AbstractTrees.jl](https://github.com/JuliaCollections/AbstractTrees.jl)
interface, which gives access to `children`, `parent` and its generic
iterators:

```@repl traversal
using AbstractTrees: children, parent, isroot, Leaves
root = treeroot(tree)
left, right = children(root)
isroot(root), isroot(left)
parent(left) == root
```

Iteration can start from any node, for example to collect all points below
the left child of the root:

```@repl traversal
subtree_points = [p for leaf in Leaves(left) for p in leafpoints(leaf)];
length(subtree_points)
```

The walkers above (`preorder`, `postorder`, `leaves`) do the same job as
`PreOrderDFS`, `PostOrderDFS` and `Leaves` from AbstractTrees.jl but are
considerably faster, so prefer them when walking a whole tree.

## Example: drawing a tree

Putting the pieces together, this draws the sphere of every node of the
`BallTree` from above with [Makie](https://docs.makie.org), colored by the
depth of the node. The depth is tracked by recursing through `children` from
the root:

```@example traversal
using CairoMakie

nodes = []   # (node, depth) pairs
visit(node, depth) = (push!(nodes, (node, depth)); foreach(c -> visit(c, depth + 1), children(node)))
visit(treeroot(tree), 0)
maxdepth = maximum(last, nodes)

fig = Figure(size = (560, 480))
ax = Axis(fig[1, 1]; aspect = DataAspect())
for (node, depth) in nodes
    sphere = treeregion(node)
    lines!(ax, Circle(Point2f(sphere.center), sphere.r);
           color = depth, colorrange = (0, maxdepth), colormap = :viridis)
end
Colorbar(fig[1, 2]; colormap = :viridis, limits = (0, maxdepth), label = "depth")
fig
```

Each sphere is computed from the points below its node, so a child's sphere is
not necessarily contained in that of its parent.

## A larger example

The `examples` folder of the repository has a [Pluto](https://plutojl.org)
notebook,
[`barnes_hut_pluto.jl`](https://github.com/KristofferC/NearestNeighbors.jl/blob/master/examples/barnes_hut_pluto.jl),
with an interactive Barnes–Hut simulation of two colliding galaxies. A
`KDTree` is rebuilt with [`KDTree!`](@ref) in every time step, and the
gravitational forces are computed by walking it with `postorder`, `children`,
`treeregion` and `leafpoints`. To run it, start Julia in a clone of the
repository and open the notebook with Pluto:

```julia
using Pluto
Pluto.run(notebook = "examples/barnes_hut_pluto.jl")
```
