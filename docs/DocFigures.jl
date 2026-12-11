# Plot helpers for the figures in the manual.
module DocFigures

using CairoMakie
using NearestNeighbors
using AbstractTrees: children

export region!, leafplot!, depthplot!, nodes_with_depth, COLORS

const COLORS = Makie.wong_colors()

CairoMakie.activate!(; type = "png", px_per_unit = 2)

shape(r::HyperRectangle) = Rect2f(Point2f(r.mins), Vec2f(r.maxes .- r.mins))
shape(s::HyperSphere) = Circle(Point2f(s.center), Float32(s.r))

"Draw the region of a tree node (2D only)."
function region!(ax, region; color = :black, alpha = 0.08, linewidth = 1.5)
    return poly!(ax, shape(region); color = (color, alpha), strokecolor = color, strokewidth = linewidth)
end

"All nodes of `tree` together with their depth (root is 0)."
function nodes_with_depth(tree)
    out = Tuple{Any, Int}[]
    visit(node, depth) = (push!(out, (node, depth)); foreach(c -> visit(c, depth + 1), children(node)))
    visit(treeroot(tree), 0)
    return out
end

"Draw every leaf of `tree` with its points and region, one color per leaf."
function leafplot!(ax, tree)
    for (i, leaf) in enumerate(leaves(tree))
        color = COLORS[mod1(i, length(COLORS))]
        region!(ax, treeregion(leaf); color)
        pts = leafpoints(leaf)
        scatter!(ax, [p[1] for p in pts], [p[2] for p in pts]; color, markersize = 5)
    end
    return ax
end

"Draw the regions that partition the data when `tree` is cut off at `depth`."
function depthplot!(ax, tree, depth; color = COLORS[1])
    for (node, d) in nodes_with_depth(tree)
        if d == depth || (d < depth && isempty(children(node)))
            region!(ax, treeregion(node); color)
        end
    end
    return ax
end

end # module
