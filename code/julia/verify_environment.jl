using CUDA
using Tullio
using KernelAbstractions

println(
    "JULIA_ENV_OK CUDA=", pkgversion(CUDA),
    " Tullio=", pkgversion(Tullio),
    " KernelAbstractions=", pkgversion(KernelAbstractions),
)
