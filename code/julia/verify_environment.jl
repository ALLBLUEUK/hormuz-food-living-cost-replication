using CUDA
using KernelAbstractions
using Pkg
using Tullio

const EXPECTED_VERSIONS = (
    julia = v"1.10.10",
    Adapt = v"4.4.0",
    CUDA = v"5.11.0",
    GPUArrays = v"11.4.1",
    GPUCompiler = v"1.8.2",
    KernelAbstractions = v"0.9.41",
    LLVM = v"9.4.6",
    Tullio = v"0.3.9",
)

dependencies = Pkg.dependencies()
dependency_version(uuid) = dependencies[Base.UUID(uuid)].version

actual = (
    julia = VERSION,
    Adapt = dependency_version("79e6a3ab-5dfb-504d-930d-738a2a938a0e"),
    CUDA = pkgversion(CUDA),
    GPUArrays = dependency_version("0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"),
    GPUCompiler = dependency_version("61eb1bfa-7361-4325-ad38-22787b887f55"),
    KernelAbstractions = pkgversion(KernelAbstractions),
    LLVM = dependency_version("929cbde3-209d-540e-8aea-75f648917ca0"),
    Tullio = pkgversion(Tullio),
)

actual == EXPECTED_VERSIONS || error(
    "Julia environment does not match the environment used for the manuscript. " *
    "Expected $(EXPECTED_VERSIONS), got $(actual)."
)

println("JULIA_MANUSCRIPT_ENV_OK ", actual)
