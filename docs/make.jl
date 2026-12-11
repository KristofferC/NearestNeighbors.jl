# Pick up edits to the package when rebuilding under `servedocs` with Revise loaded
isdefined(Main, :Revise) && Main.Revise.revise()

using Documenter
using NearestNeighbors

# Plot helpers used by the `@example` blocks (as `Main.DocFigures`)
include("DocFigures.jl")

DocMeta.setdocmeta!(NearestNeighbors, :DocTestSetup, :(using NearestNeighbors); recursive = true)

makedocs(;
    sitename = "NearestNeighbors.jl",
    modules = [NearestNeighbors],
    format = Documenter.HTML(;
        canonical = "https://kristofferc.github.io/NearestNeighbors.jl",
        edit_link = "master",
    ),
    pages = [
        "Home" => "index.md",
        "Building trees" => "trees.md",
        "Nearest neighbor searches" => "knn.md",
        "Range searches" => "inrange.md",
        "Metrics" => "metrics.md",
        "Periodic boundaries" => "periodic.md",
        "Tree traversal" => "traversal.md",
        "Recipes" => "recipes.md",
        "API reference" => "api.md",
        "Upgrading to 1.0" => "migration.md",
    ],
    checkdocs = :exports,
)

deploydocs(;
    repo = "github.com/KristofferC/NearestNeighbors.jl.git",
    devbranch = "master",
    push_preview = true,
)
